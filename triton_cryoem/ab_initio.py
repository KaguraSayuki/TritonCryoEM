"""Reference-free stochastic Fourier reconstruction from seeded Gaussian noise.

The shared Super-Fibonacci bank is exhaustively scored before a top-B local
beam search. This is not continuous branch-and-bound and offers no convergence
or correct-basin guarantee. q=R@(kx,ky,0); volumes have [z,y,x] axes and shifts
are (row,column). Spectra use unshifted FFTs; real output maps are centered.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import math
import time
from typing import Callable

import torch

from .distributed import DevicePool, _native_call, _synchronize_inputs
from .symmetry import (
    build_point_group,
    filter_so3_fundamental_domain,
    fold_poses_to_asymmetric_unit,
    is_exact_cubic_lattice_group,
    symmetrize_halfspace_cubic_exact,
    symmetrize_volume_fourier,
)
from ._ab_initio_geometry import (
    AbInitioConfig,
    AbInitioResult,
    _beta,
    _complete_disk,
    _default_bank_method,
    _dense,
    _hermitian,
    _phase,
    _polar_radius_bucket,
    _radial_precision,
    _sample_points,
    _translation_phase,
    _unit_ctf,
    _validate_coords,
    align_global_o3_gauge,
    align_rotations_o3,
    apply_spherical_support,
    build_uniform_so3_grid,
    evaluate_ctf,
    fourier_coordinates,
    project_fourier,
    recenter_fourier_volume,
    super_fibonacci_so3,
)
from ._ab_initio_search import (
    _search_pose_bank_fp16,
    _search_pose_bank_parallel,
    _search_pose_bank_polar,
    _search_pose_bank_single,
    search_pose_bank,
)

__all__ = ["AbInitioConfig", "AbInitioResult", "run_ab_initio_reconstruction",
           "fourier_coordinates", "super_fibonacci_so3", "project_fourier", "evaluate_ctf",
           "search_pose_bank", "preconditioned_sgd_update", "align_rotations_o3", "refit_ab_initio_volume"]


def preconditioned_sgd_update(volume, gradient, diagonal, velocity, *, learning_rate,
                              momentum=0.9, floor=0.01):
    """Scale the residual gradient with a positive metric, using EMA momentum.

    No volume-dependent prior term is added. Zero gradient and zero velocity
    leave the map unchanged. The engine uses a normal row-sum majorizer, not
    its exact diagonal; the floor only changes the optimization metric.
    """
    if not 0 <= momentum < 1 or not math.isfinite(learning_rate) or learning_rate <= 0 or not math.isfinite(floor) or floor <= 0:
        raise ValueError("require learning_rate/floor > 0 and momentum in [0,1)")
    if not (volume.shape == gradient.shape == diagonal.shape == velocity.shape):
        raise ValueError("volume, gradient, diagonal and velocity shapes must match")
    if not bool(torch.isfinite(diagonal).all()) or bool((diagonal < 0).any()):
        raise ValueError("diagonal must be finite and nonnegative")
    positive = diagonal > 0
    mean = diagonal[positive].mean() if bool(positive.any()) else diagonal.new_tensor(1.)
    scale = diagonal.clamp_min((mean*floor).clamp_min(torch.finfo(diagonal.dtype).tiny))
    v = momentum*velocity+(1-momentum)*gradient/scale
    return volume-learning_rate*v,v


def _backproject_torch(residual, C, rotations, coords, D, *, out=None):
    """Real-Hilbert half-space adjoint and interpolation row-sum normal."""
    device,H = residual.device,D//2+1
    k = coords.to(dtype=C.dtype)
    q = rotations[:,None,:,0]*k[None,:,0,None]+rotations[:,None,:,1]*k[None,:,1,None]
    flip = q[...,0] < 0
    q = torch.where(flip[...,None],-q,q)
    b,t = q.floor().long(),q-q.floor()
    source = residual*C
    source = torch.where(flip,source.conj(),source)
    beta = _beta(coords)[None].expand_as(C)
    if out is None:
        num = torch.zeros(D*D*H,dtype=residual.dtype,device=device)
        den = torch.zeros(D*D*H,dtype=C.dtype,device=device)
    else:
        # Stream directly into a persistent FP64 half-volume on Apple CPUs.
        # Zeroing a full D^3 grid for every orientation tile dominates at D=360.
        num,den = (array.view(D*D*H) for array in out)
    for ez in (0,1):
        for ey in (0,1):
            for ex in (0,1):
                x,y,z = b[...,0]+ex,(b[...,1]+ey)%D,(b[...,2]+ez)%D
                w = (t[...,0] if ex else 1-t[...,0])*(t[...,1] if ey else 1-t[...,1])*(t[...,2] if ez else 1-t[...,2])
                boundary = (x == 0) | (x == D//2)
                self_conjugate = boundary & (y == (-y)%D) & (z == (-z)%D)
                valid = (x >= 0) & (x < H)
                w = w*beta*torch.where(self_conjugate,1.,0.5)*valid
                index = ((z*D+y)*H+x.clamp(0,H-1)).flatten()
                value = w*source
                value = torch.where(self_conjugate,value.real.to(value.dtype),value)
                num.scatter_add_(0,index,value.flatten())
                den.scatter_add_(0,index,(w*C.square()).flatten())
                paired = boundary & ~self_conjugate
                partner = (((-z)%D*D+(-y)%D)*H+x.clamp(0,H-1)).flatten()
                num.scatter_add_(0,partner,(value.conj()*paired).flatten())
                den.scatter_add_(0,partner,(w*C.square()*paired).flatten())
    return _hermitian(num.reshape(D,D,H)),den.reshape(D,D,H)


def _gradient(volume, y, c, C, cp, R, S, d0, use_triton, particle_weights=None,
              frequency_weights=None):
    metal = use_triton and volume.device.type == "mps"
    if metal:
        from .metal.refine import compact_grid, compact_project, grid_sources
        pred = compact_project(volume.contiguous(),R.contiguous(),c)
    else:
        pred = project_fourier(volume,R,c)
    residual = C*pred-y*_phase(c,S,d0)
    residual[:,c.square().sum(-1) == 0] = 0
    fw = torch.ones(len(c),device=y.device,dtype=y.real.dtype) if frequency_weights is None else frequency_weights
    if fw.shape != (len(c),) or not bool(torch.isfinite(fw).all()) or bool((fw < 0).any()):
        raise ValueError("frequency_weights must be finite nonnegative [K]")
    if metal:
        weight = fw*(c.square().sum(-1) != 0)
        if particle_weights is not None:
            weight = weight[None]*particle_weights[:,None]
        grad,diag = grid_sources((residual*C*weight).contiguous(),(C.square()*weight).contiguous(),
                                 R.contiguous(),compact_grid(*c.T),volume.shape[0])
    elif use_triton:
        from .refinement_v2 import _backproject_source_whitened_v2
        D = volume.shape[0]
        params = _unit_ctf(len(y),volume.device) if cp is None else cp.clone()
        params[:,6] *= d0/D
        flat = ((c[:,1]%D)*(D//2+1)+c[:,0]).int().contiguous()
        keep = c.square().sum(-1) != 0
        source_weights = torch.zeros(D*(D//2+1),device=volume.device)
        source_weights[flat[keep].long()] = fw[keep]
        weights = torch.ones(len(y),device=volume.device) if particle_weights is None else particle_weights
        radius = math.ceil(float(c.float().square().sum(-1).sqrt().max()))
        grad,diag = _backproject_source_whitened_v2(_dense(residual,c,D),source_weights,
            R.contiguous(),params,weights.contiguous(),r_cut=radius)
    else:
        if particle_weights is None:
            root = fw.sqrt()[None]
            grad,diag = _backproject_torch(residual*root,C*root,R,c,volume.shape[0])
        else:
            # Weight both adjoint and normal while keeping the same residual.
            root = (particle_weights[:,None]*fw[None]).sqrt()
            grad,diag = _backproject_torch(residual*root,C*root,R,c,volume.shape[0])
    per_particle = (residual.abs().square()*_beta(c)*fw).sum(-1)
    objective = (per_particle if particle_weights is None else per_particle*particle_weights).sum()/len(y)
    return grad/len(y),diag/len(y),objective


def _resize_fourier(v, D):
    """Copy common integer Fourier coefficients at fixed physical field of view."""
    old = v.shape[0]
    if old == D:
        return v
    out = torch.zeros((D,D,D//2+1),dtype=v.dtype,device=v.device)
    kk = torch.arange(old,device=v.device)
    freq = torch.where(kk < old//2,kk,kk-old)
    # The old Nyquist planes were outside every active radius. Drop those unused
    # coefficients: a former Nyquist alias is not a single Fourier mode after
    # enlargement and copying it unchanged would violate the real-space model.
    retained = v.clone()
    retained[old//2,:,:] = 0
    retained[:,old//2,:] = 0
    retained[:,:,old//2] = 0
    out[freq[:,None]%D,freq[None]%D,:old//2+1] = retained
    return _hermitian(out) if out.is_complex() else out


def _metal_d2(v, group):
    # A rotated D2 frame or C4 must use the general group action.
    return (v.device.type == "mps" and v.dtype == torch.complex64 and len(group) == 4
            and torch.equal(group.cpu(), build_point_group("D2")))


def _symmetrize(v, group, radius):
    if len(group) == 1:
        return v
    if _metal_d2(v, group):
        from .metal.ops import d2_average
        return d2_average(v.contiguous())[0]
    if v.device.type == "mps":
        return _symmetrize(v.cpu(),group.cpu(),radius).to(v.device)
    if is_exact_cubic_lattice_group(group):
        n,_ = symmetrize_halfspace_cubic_exact(v.to(torch.complex128),torch.zeros_like(v.real,dtype=torch.float64),group,average=True)
        return n.to(v.dtype)
    return symmetrize_volume_fourier(v,group,average=True,r_cut=min(radius,v.shape[0]/2-2))


def _symmetrize_statistics(gradient, normal, group, radius):
    """Collapse the constrained gradient and metric BEFORE diagonal division.

    Projecting only the updated map is insufficient: a nonsymmetric diagonal
    metric does not commute with the symmetry projector and can move a map
    whose constrained gradient is zero. C1 returns the inputs unchanged.
    Cubic actions are exact; off-lattice actions retain interpolation error.
    """
    if len(group) == 1:
        return gradient,normal
    if _metal_d2(gradient, group) and normal.dtype == torch.float32:
        from .metal.ops import d2_average
        return d2_average(gradient.contiguous(), normal.contiguous())
    if gradient.device.type == "mps":
        pair = _symmetrize_statistics(gradient.cpu(),normal.cpu(),group.cpu(),radius)
        return tuple(t.to(gradient.device) for t in pair)
    if is_exact_cubic_lattice_group(group):
        grad_sym,normal_sym = symmetrize_halfspace_cubic_exact(
            gradient.to(torch.complex128),normal.to(torch.float64),group,average=True)
        return grad_sym.to(gradient.dtype),normal_sym.to(normal.dtype)
    cutoff = min(radius,gradient.shape[0]/2-2)
    return (symmetrize_volume_fourier(gradient,group,average=True,r_cut=cutoff),
            symmetrize_volume_fourier(normal,group,average=True,r_cut=cutoff).clamp_min(0))


def _symmetry_aware_update(volume, gradient, metric, velocity, group, radius, *,
                           learning_rate, momentum, floor):
    """Preserve stationary maps under interpolated off-lattice group actions.

    An off-lattice trilinear group average is not an idempotent projector.
    Reapplying it to the entire map or accumulated momentum causes smoothing
    even at zero gradient. Average only the new momentum contribution instead.
    C1 and exact cubic actions keep the original projection arithmetic.
    """
    raw_volume,raw_velocity = preconditioned_sgd_update(
        volume,gradient,metric,velocity,learning_rate=learning_rate,
        momentum=momentum,floor=floor)
    if len(group) == 1 or _metal_d2(volume, group) or is_exact_cubic_lattice_group(group):
        return (_hermitian(_symmetrize(raw_volume,group,radius)),
                _hermitian(_symmetrize(raw_velocity,group,radius)))
    previous_momentum = momentum*velocity
    contribution = raw_velocity-previous_momentum
    new_velocity = previous_momentum+_symmetrize(contribution,group,radius)
    return _hermitian(volume-learning_rate*new_velocity),_hermitian(new_velocity)


def _local_search(volume, y, c, cp, base_R, base_S, cone, offsets, d0, backend,
                  posterior_keep=1, temperature=1.0, return_posterior=False, frequency_weights=None,
                  paired_shifts=False):
    from .refinement_v2 import triton_estep_local_cone
    n,beam = base_R.shape[:2]
    use_native = volume.device.type in ("cuda","mps") and backend != "torch"
    if not use_native:
        C = torch.ones_like(y.real) if cp is None else evaluate_ctf(cp,c,d0)
    beta = _beta(c) if frequency_weights is None else _beta(c)*frequency_weights
    best_score = torch.full((n,),torch.inf,device=volume.device)
    best_R,best_S = base_R[:,0].clone(),base_S[:,0].clone()
    batch = torch.arange(n,device=volume.device)
    if return_posterior:
        retained_score = torch.empty((n,0),device=volume.device)
        retained_R = torch.empty((n,0,3,3),device=volume.device)
        retained_S = torch.empty((n,0,2),device=volume.device)
    for b in range(beam):
        if use_native:
            p = _unit_ctf(n,volume.device) if cp is None else cp
            scores = triton_estep_local_cone(volume,y,base_R[:,b].contiguous(),base_S[:,b].contiguous(),p,
                cone,offsets,c[:,0].int().contiguous(),c[:,1].int().contiguous(),beta.contiguous(),d0=d0,
                paired_shifts=paired_shifts)
        else:
            scores = torch.empty((n,len(cone),len(offsets)),device=volume.device)
            for j in range(len(cone)):
                r = base_R[:,b]@cone[j]
                sl = project_fourier(volume,r,c)
                for si in range(len(offsets)):
                    err = C*sl-y*_phase(c,base_S[:,b]+offsets[si],d0)
                    scores[:,j,si] = (err.abs().square()*beta).sum(-1)
        index = scores.flatten(1).argmin(1)
        j,si = index//len(offsets),index%len(offsets)
        score = scores[batch,j,si]
        improve = score < best_score
        best_R = torch.where(improve[:,None,None],base_R[:,b]@cone[j],best_R)
        best_S = torch.where(improve[:,None],base_S[:,b]+offsets[si],best_S)
        best_score = torch.minimum(best_score,score)
        if not return_posterior:
            continue
        selected = scores.flatten(1).topk(min(posterior_keep,scores.shape[1]*scores.shape[2]),largest=False,dim=1)
        rsel,ssel = selected.indices//len(offsets),selected.indices%len(offsets)
        retained_score = torch.cat((retained_score,selected.values),1)
        retained_R = torch.cat((retained_R,base_R[:,b,None]@cone[rsel]),1)
        retained_S = torch.cat((retained_S,base_S[:,b,None]+offsets[ssel]),1)
        top = retained_score.topk(min(posterior_keep,retained_score.shape[1]),largest=False,dim=1).indices
        retained_score = retained_score.gather(1,top)
        retained_R = retained_R.gather(1,top[...,None,None].expand(-1,-1,3,3))
        retained_S = retained_S.gather(1,top[...,None].expand(-1,-1,2))
    result = (best_R.contiguous(),best_S.contiguous(),best_score)
    if not return_posterior:
        return result
    non_dc = c.square().sum(-1)>0
    variance = y[:,non_dc].abs().square().mean(-1).clamp_min(1e-20)
    if frequency_weights is not None:
        variance = (y[:,non_dc].abs().square()*frequency_weights[non_dc]).mean(-1).clamp_min(1e-20)
    logits = -(retained_score-retained_score[:,0:1])/(2*temperature*variance[:,None])
    weights = torch.softmax(logits,dim=1)
    posterior = {"rotations":retained_R,"shifts":retained_S,"weights":weights,
        "entropy":-(weights*weights.clamp_min(1e-30).log()).sum(-1)}
    return (*result,posterior)


def _calibration_rms(samples):
    power = samples.abs().square()
    if power.device.type == "mps":
        power = power.cpu()
    return max(float(power.double().mean().sqrt()), 1e-20)


@torch.no_grad()
def run_ab_initio_reconstruction(images, coords, ctf_params=None, config=None, *,
                                 particle_loader: Callable | None=None,
                                 n_particles: int | None=None, callback: Callable | None=None,
                                 pool: DevicePool | None=None, base_shifts=None,
                                 alignment_precision=None, resume_state=None,
                                 state_callback: Callable | None=None,
                                 metal_proposals=None, proposal_scale=1.):
    """Reconstruct from spectra only, with Gaussian initialization and no pose input.

    For streaming pass images=None, n_particles, and
    particle_loader(indices_cpu_long, coords_cpu_long) -> complex [B,K]. The
    loader receives only active coordinates and may return CPU or GPU tensors.
    CTF metadata is [N,9] at config.box_size sampling. callback receives each
    JSON-serializable update record. Final poses use a frozen-map search unless
    final_global_assignment=False, which returns the available online assignments.
    Soft updates marginalize only retained local hypotheses, with observation
    energy scaling for temperature; no calibrated noise estimate is claimed.
    config.devices selects the coarse-search workers and its first device owns
    updates and local search. An explicit caller-owned pool takes precedence;
    a singleton configuration follows the ordinary single-device path.
    For weighted Metal, optional ShiftProposals replace the global translation
    stencil. proposal_scale converts detector pixels to config.box_size units.
    """
    if not isinstance(config,AbInitioConfig):
        raise TypeError("config must be an AbInitioConfig")
    cfg = config
    if pool is None and cfg.devices is not None and len(cfg.devices) > 1:
        with DevicePool(cfg.devices) as owned_pool:
            return run_ab_initio_reconstruction(images,coords,ctf_params,config,
                particle_loader=particle_loader,n_particles=n_particles,callback=callback,pool=owned_pool,
                base_shifts=base_shifts,alignment_precision=alignment_precision,
                resume_state=resume_state,state_callback=state_callback,
                metal_proposals=metal_proposals,proposal_scale=proposal_scale)
    requested_device = cfg.devices[0] if cfg.devices is not None else cfg.device
    device = pool.leader if pool is not None else torch.device(
        ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu") if requested_device == "auto" else requested_device)
    if cfg.backend == "metal" and device.type != "mps":
        raise ValueError("metal backend requires MPS")
    if device.type == "mps" and (device.index not in (None,0) or not torch.backends.mps.is_available()):
        raise ValueError("Apple GPU unavailable")
    if cfg.backend == "triton" and device.type != "cuda":
        raise ValueError("triton backend requires CUDA/ROCm")
    coords_cpu = _validate_coords(coords,cfg.box_size).cpu()
    if images is not None:
        if particle_loader is not None or n_particles is not None:
            raise ValueError("use either images or a streaming particle_loader")
        if not torch.is_tensor(images) or not images.is_complex() or images.ndim != 2 or images.shape[1] != len(coords_cpu) or not len(images):
            raise ValueError("images must be a nonempty complex tensor [N,K]")
        N = len(images)
        keys = {(int(x),int(y)):j for j,(x,y) in enumerate(coords_cpu.tolist())}
        def load(indices,active):
            cols = torch.tensor([keys[(int(x),int(y))] for x,y in active.tolist()],device=images.device)
            return images[indices.to(images.device)][:,cols]
    else:
        if particle_loader is None or not isinstance(n_particles,int) or n_particles < 1:
            raise ValueError("streaming requires particle_loader and positive n_particles")
        N,load = n_particles,particle_loader
    metal_cartesian = (device.type == "mps" and cfg.backend != "torch"
                       and cfg.coarse_search_method in ("auto","exhaustive"))
    if metal_proposals is not None and (not metal_cartesian or alignment_precision is None
                                        or len(metal_proposals.positions) != N):
        raise ValueError("metal_proposals needs weighted Cartesian Metal and one row per image")
    if alignment_precision is not None:
        alignment_precision = torch.as_tensor(alignment_precision,device=device,dtype=torch.float32)
        if ((cfg.coarse_search_method != "polar_fft" and not metal_cartesian) or alignment_precision.ndim != 1
                or len(alignment_precision) < cfg.box_size//2+1
                or not bool(torch.isfinite(alignment_precision).all())
                or bool((alignment_precision < 0).any()) or not bool((alignment_precision > 0).any())):
            raise ValueError("alignment_precision requires polar_fft or Cartesian Metal and finite nonnegative radial weights through Nyquist")
    has_base_shifts = base_shifts is not None
    base_shifts = torch.zeros((N,2),device=device) if base_shifts is None else torch.as_tensor(base_shifts,device=device,dtype=torch.float32)
    if base_shifts.shape != (N,2) or not bool(torch.isfinite(base_shifts).all()):
        raise ValueError("base_shifts must be finite [N,2] detector shifts")
    params = None if ctf_params is None else torch.as_tensor(ctf_params).detach().cpu().float()
    if params is not None:
        if params.shape != (N,9):
            raise ValueError("ctf_params must have shape [N,9]")
        evaluate_ctf(params,coords_cpu[:1],cfg.box_size)
    final_radius = cfg.box_size//2-2 if cfg.final_radius is None else float(cfg.final_radius)
    sample_coords = coords_cpu[(coords_cpu.square().sum(-1) <= final_radius**2) & (coords_cpu.square().sum(-1)>0)]
    if not len(sample_coords):
        raise ValueError("no non-DC observations lie inside final_radius")
    calibration = load(torch.arange(min(N,cfg.batch_size)),sample_coords)
    if not torch.is_tensor(calibration) or not calibration.is_complex() or calibration.shape != (min(N,cfg.batch_size),len(sample_coords)) or not bool(torch.isfinite(calibration).all()):
        raise ValueError("particle_loader must return finite complex [B,K] spectra")
    data_scale = _calibration_rms(calibration)
    del calibration
    # Local generators preserve caller RNG state. Initialization is iid Gaussian.
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    stages = cfg.stage_box_sizes or (cfg.box_size,)
    D = stages[0]
    initial_real = torch.randn((D,D,D),generator=gen,dtype=torch.float32)*(cfg.noise_std/math.sqrt(D**3))
    volume = torch.fft.rfftn(initial_real.to(device)).to(torch.complex64)
    volume[0,0,0] = 0
    if cfg.recenter_interval:
        # Fractional phase ramps are ambiguous on the real FFT Nyquist planes.
        # These frequencies are outside every allowed data cutoff anyway.
        volume[D//2,:,:],volume[:,D//2,:],volume[:,:,-1] = 0,0,0
    # Metal dispatch inspects the small group on the host. Keeping that
    # metadata here avoids a device synchronization on every projection.
    group = build_point_group(cfg.symmetry, device="cpu" if device.type == "mps" else device)
    volume = _symmetrize(volume,group,min(final_radius,D//2-2))
    velocity,diagonal = torch.zeros_like(volume),torch.zeros_like(volume.real)
    bank_device = "cpu" if pool is not None and len(pool) > 1 else device
    bank = build_uniform_so3_grid(cfg.n_global_rotations,device=bank_device,symmetry=cfg.symmetry)
    from .refinement_v2 import build_bcc_so3_cone_grid, build_shift_stencil
    cone,_ = build_bcc_so3_cone_grid(cfg.local_step_deg,cfg.local_cone_radius_deg,device=device)
    offsets = build_shift_stencil(cfg.shift_half_width,cfg.shift_step_px,device=device)
    global_offsets = build_shift_stencil(cfg.global_shift_half_width,cfg.global_shift_step_px,device=device)
    if cfg.coarse_search_method == "auto":
        method = _default_bank_method(device, cfg.backend, pool, global_offsets)
        # Preserve the original scoring order when resuming old default runs.
        if resume_state is not None and resume_state.get("config") == dict(asdict(cfg), coarse_search_method="exhaustive"):
            method = "exhaustive"
        cfg = replace(cfg, coarse_search_method=method)
    assigned_R = torch.eye(3,device=device).expand(N,3,3).clone()
    assigned_S = base_shifts.clone()
    assigned = torch.zeros(N,dtype=torch.bool,device=device)
    trajectory,bank_backends,bank_certificates = [],set(),[]
    searched_bank_counts, searched_frame_counts = [],[]
    order,cursor,start_time = torch.randperm(N,generator=gen),0,time.perf_counter()
    first_iteration = 0
    if resume_state is not None:
        if resume_state.get("config") != asdict(cfg) or resume_state.get("n_particles") != N:
            raise ValueError("resume_state configuration and particle count must match")
        if resume_state.get("data_scale") != data_scale:
            raise ValueError("resume_state data calibration must match")
        first_iteration = int(resume_state["next_iteration"])
        if not 0 <= first_iteration <= cfg.iterations:
            raise ValueError("invalid resume iteration")
        D = int(resume_state["box_size"])
        volume,velocity,diagonal = (resume_state[k].to(device).clone() for k in ("volume","velocity","diagonal"))
        assigned_R,assigned_S,assigned = (resume_state[k].to(device).clone() for k in ("assigned_R","assigned_S","assigned"))
        order,cursor = resume_state["order"].cpu().clone(),int(resume_state["cursor"])
        gen.set_state(resume_state["rng_state"].cpu())
        trajectory = list(resume_state["trajectory"])
        bank_backends = set(resume_state["bank_backends"])
        bank_certificates = list(resume_state["bank_certificates"])
        searched_bank_counts = list(resume_state["searched_bank_counts"])
        searched_frame_counts = list(resume_state["searched_frame_counts"])
        start_time -= float(resume_state["elapsed_seconds"])

    def read_batch(indices,active):
        y = load(indices.cpu(),active.cpu())
        if not torch.is_tensor(y) or not y.is_complex() or y.shape != (len(indices),len(active)) or not bool(torch.isfinite(y).all()):
            raise ValueError("particle_loader must return finite complex [B,K] spectra")
        p = None if params is None else params[indices.cpu()].to(device).contiguous()
        return (y.to(device=device,dtype=torch.complex64)/data_scale).contiguous(),p

    reuse_v2 = cfg.coarse_search_method in ("cached_v2", "wmma_v2")
    final_cache = None

    def assign(y,c,p,indices,global_pass,temperature=1.0):
        ids = indices.to(device)
        if global_pass:
            search_bank = bank
            if cfg.coarse_search_method == "polar_fft":
                from .polar_ring_fft import PolarRingGrid
                complete,current_radius = _complete_disk(c)
                if complete:
                    # n_global_rotations remains an approximate total pose
                    # budget rather than becoming a viewing-frame multiplier.
                    grid = PolarRingGrid(cfg.box_size,radius=current_radius,device=device,
                        **(dict(bandlimit=min(63,math.ceil(math.pi*current_radius))) if device.type == "cuda" else {}))
                    final_limit = min(63,math.ceil(math.pi*final_radius)) if device.type == "cuda" else math.ceil(math.pi*final_radius)
                    final_nphi = 1 << (max(2,4*final_limit+2)-1).bit_length()
                    cap = max(1,len(bank)//final_nphi)
                    count = max(1,min(cap,math.ceil(cap*(current_radius/final_radius)**2)))
                    frame_ids = torch.div(torch.arange(count,device=bank.device)*len(bank),
                                          count,rounding_mode="floor")
                    search_bank = bank[frame_ids]
            shifts = base_shifts[ids,None]+global_offsets[None] if has_base_shifts else global_offsets
            if alignment_precision is not None and metal_cartesian:
                from .metal.refine import bank_search
                if shifts.ndim == 2:
                    shifts = shifts[None].expand(len(y),-1,-1)
                C = torch.ones_like(y.real) if p is None else evaluate_ctf(p,c,cfg.box_size)
                weights = _beta(c)*_radial_precision(alignment_precision,c)
                if metal_proposals is not None:
                    candidates = metal_proposals.search(volume.contiguous(),y,c,C,search_bank,indices,
                        cfg.box_size,min(cfg.top_b,len(bank)),cfg.rotation_chunk_size,weights,
                        scale=proposal_scale,temperature=temperature,group=group)
                else:
                    candidates = bank_search(volume.contiguous(),y,c,C,search_bank,shifts,cfg.box_size,
                        min(cfg.top_b,len(bank)),cfg.rotation_chunk_size,weights)
            elif alignment_precision is not None:
                if shifts.ndim == 2:
                    shifts = shifts[None].expand(len(y),-1,-1)
                if not complete:
                    raise ValueError("radially weighted polar alignment requires a complete Cartesian disk")
                candidates = _search_pose_bank_polar(volume,y,c,p,search_bank,shifts,
                    min(cfg.top_b,len(bank)),cfg.box_size,current_radius,alignment_precision)
            else:
                candidates = search_pose_bank(volume,y,c,p,rotations=search_bank,shifts=shifts,
                    top_b=min(cfg.top_b,len(bank)),backend=cfg.backend,rotation_chunk_size=cfg.rotation_chunk_size,
                    d0=cfg.box_size,method=cfg.coarse_search_method,pool=pool,pose_cache=final_cache)
            bank_backends.add(candidates["diagnostics"]["backend"])
            searched_bank_counts.append(candidates["diagnostics"]["rotation_count"])
            searched_frame_counts.append(candidates["diagnostics"].get("viewing_frame_count"))
            if cfg.coarse_search_method == "bounded":
                bank_certificates.append(candidates["diagnostics"]["finite_bank_top_b_certified"])
            br,bs = candidates["rotations"],candidates["shifts"]
            if bool(assigned[ids].all()):
                br = torch.cat((br,assigned_R[ids,None]),1)
                bs = torch.cat((bs,assigned_S[ids,None]),1)
        else:
            br,bs = assigned_R[ids,None],assigned_S[ids,None]
        return _local_search(volume,y,c,p,br,bs,cone,offsets,cfg.box_size,cfg.backend,
                             posterior_keep=cfg.posterior_top_k,temperature=temperature,return_posterior=True,
                             paired_shifts=reuse_v2,
                             frequency_weights=None if alignment_precision is None else _radial_precision(alignment_precision,c))

    for iteration in range(first_iteration,cfg.iterations):
        next_D = stages[min(len(stages)-1,iteration*len(stages)//cfg.iterations)]
        if next_D != D:
            volume = _resize_fourier(volume,next_D)
            velocity = _resize_fourier(velocity,next_D)
            diagonal = _resize_fourier(diagonal,next_D)
            D = next_D
        progress = iteration/max(1,cfg.iterations-1)
        initial_radius = min(cfg.initial_radius,final_radius)
        radius = min(D//2-2,math.floor(initial_radius+(final_radius-initial_radius)*progress))
        if cfg.coarse_search_method == "polar_fft":
            radius = _polar_radius_bucket(radius,min(final_radius,D//2-2))
        temperature = cfg.temperature_start*(cfg.temperature_end/cfg.temperature_start)**progress
        learning_rate = cfg.learning_rate*(1+iteration/cfg.lr_decay_steps)**(-cfg.lr_decay_power)
        active = coords_cpu[coords_cpu.square().sum(-1) <= radius*radius]
        if not bool((active.square().sum(-1)>0).any()):
            raise ValueError("no non-DC observations inside current frequency cutoff")
        if cursor >= N:
            order,cursor = torch.randperm(N,generator=gen),0
        indices = order[cursor:min(N,cursor+cfg.batch_size)]
        cursor += len(indices)
        y,p = read_batch(indices,active)
        c,ids = active.to(device),indices.to(device)
        global_pass = iteration%cfg.global_search_interval == 0 or not bool(assigned[ids].all())
        R,S,scores,post = assign(y,c,p,indices,global_pass,temperature)
        assigned_R[ids],assigned_S[ids],assigned[ids] = R,S,True
        C = torch.ones_like(y.real) if p is None else evaluate_ctf(p,c,cfg.box_size)
        grad,normal,objective = torch.zeros_like(volume),torch.zeros_like(diagonal),0.0
        for j in range(post["weights"].shape[1]):
            gj,dj,oj = _gradient(volume,y,c,C,p,post["rotations"][:,j].contiguous(),
                post["shifts"][:,j].contiguous(),cfg.box_size,device.type in ("cuda","mps") and cfg.backend != "torch",
                particle_weights=post["weights"][:,j].contiguous(),
                frequency_weights=None if alignment_precision is None else _radial_precision(alignment_precision,c))
            grad.add_(gj)
            normal.add_(dj)
            objective = objective+oj
        grad,normal = _symmetrize_statistics(grad,normal,group,radius)
        # Current curvature protects newly activated frequencies before EMA coverage.
        diagonal.mul_(cfg.preconditioner_decay).add_(normal,alpha=1-cfg.preconditioner_decay)
        metric = torch.maximum(diagonal,normal)
        old = volume
        volume,velocity = _symmetry_aware_update(volume,grad,metric,velocity,group,radius,
            learning_rate=learning_rate,momentum=cfg.momentum,floor=cfg.preconditioner_floor)
        volume[0,0,0],velocity[0,0,0] = 0,0
        translation = torch.zeros(3,device=device)
        if cfg.recenter_interval and (iteration+1)%cfg.recenter_interval == 0:
            volume,translation = recenter_fourier_volume(volume,radius=radius,
                support_radius=None if cfg.support_radius is None else cfg.support_radius*D/cfg.box_size)
            velocity = velocity*_translation_phase(velocity,translation)
            detector_translation = torch.einsum("nji,j->ni",assigned_R,translation)
            assigned_S[assigned] -= detector_translation[assigned][:,[1,0]]*(cfg.box_size/D)
        if cfg.support_radius is not None:
            support = cfg.support_radius*D/cfg.box_size
            edge = cfg.support_soft_edge*D/cfg.box_size
            volume = apply_spherical_support(volume,support,edge,cfg.solvent_clamp_negative,frequency_radius=radius)
            velocity = apply_spherical_support(velocity,support,edge,frequency_radius=radius)
        if not bool(torch.isfinite(volume).all()):
            raise FloatingPointError("nonfinite stochastic map update; reduce learning_rate")
        record = {"iteration":iteration+1,"box_size":D,"radius":radius,"batch_size":len(indices),
            "objective_before_update":float(objective),"mean_assignment_score":float(scores.mean()),
            "relative_update_norm":float((volume-old).norm()/old.norm().clamp_min(1e-12)),
            "gradient_norm":float(grad.norm()),"global_search":global_pass,
            "global_viewing_frames":(searched_frame_counts[-1] or 0) if global_pass else 0,
            "global_pose_count":searched_bank_counts[-1] if global_pass else 0,
            "temperature":temperature,"learning_rate":learning_rate,"posterior_entropy":float(post["entropy"].mean()),
            "recenter_translation_xyz":translation.tolist(),
            "elapsed_seconds":time.perf_counter()-start_time}
        trajectory.append(record)
        if callback is not None:
            callback(dict(record))
        if state_callback is not None:
            # Tensor values are live optimizer state: callers retaining this
            # snapshot must clone/copy them before returning from the callback.
            state_callback(dict(config=asdict(cfg),n_particles=N,data_scale=data_scale,
                next_iteration=iteration+1,box_size=D,volume=volume,velocity=velocity,
                diagonal=diagonal,assigned_R=assigned_R,assigned_S=assigned_S,assigned=assigned,
                order=order,cursor=cursor,rng_state=gen.get_state(),trajectory=trajectory,
                bank_backends=sorted(bank_backends),bank_certificates=bank_certificates,
                searched_bank_counts=searched_bank_counts,searched_frame_counts=searched_frame_counts,
                elapsed_seconds=record["elapsed_seconds"]))
    # Cutoff is applied BEFORE assignment so poses correspond to the returned map.
    k = torch.fft.fftfreq(D,device=device)*D
    z,y_grid,x = torch.meshgrid(k,k,torch.arange(D//2+1,device=device,dtype=k.dtype),indexing="ij")
    volume = _hermitian(volume*(x*x+y_grid*y_grid+z*z <= final_radius**2))
    if cfg.final_global_assignment and cfg.final_n_global_rotations is not None:
        bank = build_uniform_so3_grid(cfg.final_n_global_rotations,device=bank_device,symmetry=cfg.symmetry)
    active = coords_cpu[coords_cpu.square().sum(-1) <= math.floor(final_radius)**2]
    total_score = 0.0
    if reuse_v2 and cfg.final_global_assignment:
        from ._pose_cache import PoseCacheV2
        final_cache = PoseCacheV2()
    for start in (range(0,N,cfg.batch_size) if cfg.final_global_assignment else ()):
        indices = torch.arange(start,min(N,start+cfg.batch_size))
        y,p = read_batch(indices,active)
        R,S,scores,_ = assign(y,active.to(device),p,indices,True,cfg.temperature_end)
        if cfg.final_local_step_deg is not None:
            fine,_ = build_bcc_so3_cone_grid(cfg.final_local_step_deg,cfg.final_local_radius_deg,device=device)
            R,S,scores = _local_search(volume,y,active.to(device),p,R[:,None],S[:,None],
                fine,offsets,cfg.box_size,cfg.backend,paired_shifts=reuse_v2,
                frequency_weights=None if alignment_precision is None else _radial_precision(alignment_precision,active.to(device)))
        ids = indices.to(device)
        assigned_R[ids],assigned_S[ids],assigned[ids] = R,S,True
        total_score += float(scores.sum())
    volume = volume*data_scale
    real = torch.fft.fftshift(torch.fft.irfftn(volume,s=(D,D,D)))
    diagnostics = {"initialization":"iid_real_gaussian_noise","initial_seed":cfg.seed,
        "reference_used":False,"input_poses_used":False,
        "alignment_radial_whitening":alignment_precision is not None,"mstep_spectra":"raw_unmodified",
        "search":cfg.coarse_search_method+"_discrete_bank_then_top_b_local_beam",
        "continuous_optimum_certified":False,"convergence_guaranteed":False,
        "symmetry":cfg.symmetry,"bank_nodes":searched_bank_counts[-1],
        "bank_budget_nodes":len(bank),"bank_backends":sorted(bank_backends),
        "bank_nodes_min":min(searched_bank_counts),"bank_nodes_max":max(searched_bank_counts),
        "polar_viewing_frame_count":searched_frame_counts[-1],
        "effective_top_b":min(cfg.top_b,len(bank)),"symmetry_bank_mode":(
            "fundamental_domain_frames_with_in_plane_expansion" if cfg.coarse_search_method == "polar_fft"
            else "fundamental_domain_filtered"),
        "polar_cartesian_screening_certified":False if cfg.coarse_search_method == "polar_fft" else None,
        "all_bounded_bank_searches_certified":all(bank_certificates) if bank_certificates else None,
        "local_backend":({"cuda":"triton","mps":"metal"}.get(device.type,"torch") if cfg.backend != "torch" else "torch"),
        "preconditioner":"ema_positive_normal_row_sum_majorizer; no objective ridge",
        "learning_rate_schedule":"eta0*(1+t/decay_steps)^(-power), 0.5<power<=1; no convergence guarantee",
        "posterior":"truncated_local_hypotheses; observation_energy_scaled_temperature",
        "data_rms_scale":data_scale,"trajectory_objective_units":"normalized_by_data_rms_squared",
        "final_global_assignment":cfg.final_global_assignment,
        "assigned_particle_count":int(assigned.sum()),
        "final_mean_assignment_score":total_score/N*data_scale**2 if cfg.final_global_assignment else None,
        "elapsed_seconds":time.perf_counter()-start_time,"config":asdict(cfg)}
    return AbInitioResult(volume.contiguous(),real.contiguous(),assigned_R,assigned_S,trajectory,diagnostics)


@torch.no_grad()
def refit_ab_initio_volume(volume_fourier, images, coords, rotations, shifts,
                           ctf_params=None, *, box_size=None, radius=None,
                           steps=3, batch_size=64, backend="auto",
                           particle_loader=None, n_particles=None,
                           preconditioner_floor=0.01, callback=None):
    """Optional fixed-pose, full-data Jacobi refit of an already learned map.

    This is a separate numerical M-step; it never changes the reference-free
    initializer or reassigns poses. Pass the reconstruction's learned rotations
    and shifts. Each fixed step accumulates the true residual adjoint and a
    positive normal row-sum majorizer over every particle, then takes a unit
    preconditioned step without momentum. The frequency support is fixed.
    No reference map, oracle metadata, early stopping, or map selection is used.

    images and streaming inputs follow run_ab_initio_reconstruction. box_size
    specifies CTF/shift sampling (defaults to the volume size). The result uses
    AbInitioResult with unchanged poses and before/after full-data residuals.
    This helper imposes Hermitian and band constraints, not point-group symmetry.
    """
    v0 = torch.as_tensor(volume_fourier)
    if v0.ndim != 3 or not v0.is_complex() or v0.shape != (v0.shape[0],v0.shape[0],v0.shape[0]//2+1):
        raise ValueError("volume_fourier must be a cubic complex rFFT grid")
    D,device = v0.shape[0],v0.device
    d0 = D if box_size is None else box_size
    if isinstance(d0,bool) or not isinstance(d0,int) or d0 < 4:
        raise ValueError("box_size must be a positive integer >=4")
    if D < 8 or D % 2 or not bool(torch.isfinite(v0).all()):
        raise ValueError("the volume must be finite, even-sized, and at least 8 cubed")
    for name,value in (("steps",steps),("batch_size",batch_size)):
        if isinstance(value,bool) or not isinstance(value,int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if backend not in ("auto","torch","triton","metal"):
        raise ValueError("backend must be auto, torch, triton, or metal")
    wide = torch.device("cpu") if device.type == "mps" else device
    use_triton = device.type in ("cuda","mps") and backend != "torch"
    if backend == "metal" and device.type != "mps":
        raise ValueError("metal refitting requires MPS")
    if backend == "triton" and device.type != "cuda":
        raise ValueError("triton refitting requires a CUDA/ROCm volume")
    if not math.isfinite(preconditioner_floor) or preconditioner_floor <= 0:
        raise ValueError("preconditioner_floor must be positive")
    cutoff = D//2-2 if radius is None else float(radius)
    if not math.isfinite(cutoff) or not 1 <= cutoff <= D//2-2:
        raise ValueError("radius must lie in [1,D/2-2]")
    all_coords = _validate_coords(coords,d0).cpu()
    selected = all_coords.square().sum(-1) <= cutoff**2
    active = all_coords[selected]
    if not bool((active.square().sum(-1)>0).any()):
        raise ValueError("no non-DC observations lie inside radius")
    if images is not None:
        if particle_loader is not None or n_particles is not None:
            raise ValueError("use either images or a streaming particle_loader")
        if not torch.is_tensor(images) or not images.is_complex() or images.ndim != 2 or images.shape[1] != len(all_coords) or not len(images):
            raise ValueError("images must be a nonempty complex [N,K] tensor")
        N = len(images)
        columns = torch.nonzero(selected,as_tuple=True)[0].to(images.device)
        def load(indices):
            return images[indices.to(images.device)][:,columns]
    else:
        if particle_loader is None or isinstance(n_particles,bool) or not isinstance(n_particles,int) or n_particles < 1:
            raise ValueError("streaming requires particle_loader and positive n_particles")
        N = n_particles
        def load(indices):
            return particle_loader(indices.cpu(),active)
    R = torch.as_tensor(rotations).detach().to(device=device,dtype=torch.float32).contiguous()
    S = torch.as_tensor(shifts).detach().to(device=device,dtype=torch.float32).contiguous()
    if R.shape != (N,3,3) or S.shape != (N,2) or not bool(torch.isfinite(R).all()) or not bool(torch.isfinite(S).all()):
        raise ValueError("learned rotations [N,3,3] and shifts [N,2] must be finite")
    identity = torch.eye(3,device=device).expand(N,3,3)
    if not torch.allclose(R.transpose(-1,-2)@R,identity,atol=1e-4,rtol=0) or bool((torch.linalg.det(R.detach().cpu())<0).any()):
        raise ValueError("learned rotations must be proper orthogonal matrices")
    params = None if ctf_params is None else torch.as_tensor(ctf_params).detach().cpu().float()
    if params is not None:
        if params.shape != (N,9):
            raise ValueError("ctf_params must have shape [N,9]")
        evaluate_ctf(params,active[:1],d0)
    calibration = load(torch.arange(min(N,batch_size)))
    if not torch.is_tensor(calibration) or not calibration.is_complex() or calibration.shape != (min(N,batch_size),len(active)) or not bool(torch.isfinite(calibration).all()):
        raise ValueError("particle_loader must return finite complex [B,K] spectra")
    non_dc = active.square().sum(-1)>0
    scale = _calibration_rms(calibration[:,non_dc.to(calibration.device)])
    del calibration
    volume = (v0.detach().to(torch.complex64)/scale).clone()
    k = torch.fft.fftfreq(D,device=device)*D
    z,y_grid,x = torch.meshgrid(k,k,torch.arange(D//2+1,device=device,dtype=k.dtype),indexing="ij")
    support = x*x+y_grid*y_grid+z*z <= cutoff**2
    support[0,0,0] = False
    volume = _hermitian(volume*support)
    c = active.to(device)
    trajectory = []
    start_time = time.perf_counter()
    # The last pass measures the third update's data residual; it makes no update.
    # Earlier after-update measurements are reused by the next gradient pass.
    for pass_index in range(steps+1):
        need_gradient = pass_index < steps
        if need_gradient:
            gradient_sum = torch.zeros_like(volume,device=wide,dtype=torch.complex128)
            normal_sum = torch.zeros_like(volume.real,device=wide,dtype=torch.float64)
        objective_sum = 0.0
        for start in range(0,N,batch_size):
            indices = torch.arange(start,min(N,start+batch_size))
            raw = load(indices)
            if not torch.is_tensor(raw) or not raw.is_complex() or raw.shape != (len(indices),len(active)) or not bool(torch.isfinite(raw).all()):
                raise ValueError("particle_loader must return finite complex [B,K] spectra")
            y = (raw.to(device=device,dtype=torch.complex64)/scale).contiguous()
            p = None if params is None else params[indices].to(device).contiguous()
            C = torch.ones_like(y.real) if p is None else evaluate_ctf(p,c,d0)
            rb,sb = R[start:start+len(indices)],S[start:start+len(indices)]
            if need_gradient:
                grad,normal,objective = _gradient(volume,y,c,C,p,rb,sb,d0,use_triton)
                gradient_sum.add_(grad.to(wide).to(torch.complex128),alpha=len(indices))
                normal_sum.add_(normal.to(wide).double(),alpha=len(indices))
                objective_sum += float(objective)*len(indices)
            else:
                residual = C*project_fourier(volume,rb,c)-y*_phase(c,sb,d0)
                objective_sum += float((residual.abs().square()*_beta(c)).sum())
        objective_value = objective_sum/N*scale**2
        if trajectory:
            trajectory[-1]["objective_after_update"] = objective_value
            trajectory[-1]["elapsed_seconds"] = time.perf_counter()-start_time
            if callback is not None:
                callback(dict(trajectory[-1]))
        if not need_gradient:
            break
        gradient,normal = gradient_sum/N,normal_sum/N
        old = volume
        updated,_ = preconditioned_sgd_update(volume.to(wide).to(torch.complex128),gradient,normal,
            torch.zeros_like(gradient),learning_rate=1.0,momentum=0.0,floor=preconditioner_floor)
        volume = _hermitian((updated*support.to(wide)).to(torch.complex64).to(device))
        if not bool(torch.isfinite(volume).all()):
            raise FloatingPointError("nonfinite fixed-pose Jacobi update")
        trajectory.append({"iteration":pass_index+1,"radius":cutoff,"particles":N,
            "objective_before_update":objective_value,"learning_rate":1.0,"momentum":0.0,
            "relative_update_norm":float((volume-old).norm()/old.norm().clamp_min(1e-20))})
    volume = (volume*scale).contiguous()
    real = torch.fft.fftshift(torch.fft.irfftn(volume,s=(D,D,D))).contiguous()
    diagnostics = {"method":"fixed_pose_full_data_residual_jacobi","steps":steps,
        "gradient_passes":steps,"final_residual_only_passes":1,"pose_reassignment":False,
        "oracle_control":False,"radius":cutoff,"data_rms_scale":scale,
        "backend":("metal" if device.type == "mps" else "triton_csr") if use_triton else "torch",
        "initial_data_objective":trajectory[0]["objective_before_update"],
        "final_data_objective":trajectory[-1]["objective_after_update"],
        "elapsed_seconds":time.perf_counter()-start_time}
    return AbInitioResult(volume,real,R,S,trajectory,diagnostics)



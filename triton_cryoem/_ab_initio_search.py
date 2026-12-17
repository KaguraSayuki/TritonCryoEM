"""Global pose-bank search backends (exhaustive, bounded, FP16 GEMM, Polar-Ring, cached_v2, wmma_v2)."""
from __future__ import annotations

import math
import sys

import torch

from .distributed import DevicePool, _native_call, _synchronize_inputs
from ._ab_initio_geometry import (
    _beta,
    _complete_disk,
    _default_bank_method,
    _dense,
    _phase,
    _polar_radius_bucket,
    _radial_precision,
    _unit_ctf,
    _validate_coords,
    evaluate_ctf,
    project_fourier as _geom_project_fourier,
)


def _project_fourier(volume_fourier, rotations, coords):
    mod = sys.modules.get("triton_cryoem.ab_initio")
    fn = getattr(mod, "project_fourier", _geom_project_fourier) if mod is not None else _geom_project_fourier
    return fn(volume_fourier, rotations, coords)


def search_pose_bank(volume, images, coords, ctf_params=None, *, rotations,
                     shifts=None, top_b=1, backend="auto", rotation_chunk_size=256,
                     d0=None, method="auto", frequency_chunk_size=32,
                     pool: DevicePool | None = None, pose_cache=None):
    """Exhaustive shared finite-bank scores; top-B rotations minimized over shifts.

    Shifts can be [Q,2] or [N,Q,2]. This certifies enumeration of the supplied
    finite bank only, not unsampled rotations or local-cone pruning. Sparse
    coordinates use the compact Torch scorer: the existing shared-bank Triton
    kernel requires a complete integer-radius disk.

    method='bounded' uses nonnegative frequency-prefix lower bounds over this
    finite bank, with the same best-shift-per-rotation semantics. It requires a
    shared [Q,2] shift grid and uses a shared coordinate-driven Torch projection
    callable on the input device. Its scalar control flow can be slower than
    exhaustive fused GPU scoring. It does not certify continuous SO(3).

    ``fp16_gemm`` gathers each rotation once, uses scaled half-precision matrix
    products with FP32 accumulation, and rescores all candidates whose numerical
    intervals can overlap the requested best rotations. ``polar_fft`` interprets
    rotations as viewing frames and adds uniform in-plane angles. It proposes
    candidates on a polar quadrature, then scores those candidates on the input
    Cartesian frequencies in FP32; this screening does not certify the Cartesian
    bank optimum. Incomplete Cartesian disks fall back to exhaustive scoring.

    ``auto`` uses ``cached_v2`` for eligible multi-shift searches on a single
    gfx1201 worker and ``exhaustive`` otherwise. Both score every candidate
    with direct residuals. Floating-point summation order may differ.
    ``cached_v2`` shares CTF, phases and V2 projections across tiles on AMD.
    ``wmma_v2`` additionally filters candidates with scaled matrix products,
    followed by direct FP32 residuals. An optional worker-local PoseCacheV2
    retains projections for fixed-volume batches. Unsupported shapes and
    devices use the exhaustive backend.

    A multi-device pool evaluates rotation chunks concurrently and reduces them
    in the original bank order, preserving the single-device tie convention.
    The pool remains owned by the caller. Bounded multi-device search retains
    all rotations within each chunk, so its valid certificate uses enumeration.
    Polar proposals currently execute on the volume's device when a pool is
    supplied, because their expanded frame/angle indices use a different bank.
    """
    if method == "auto":
        method = _default_bank_method(volume.device, backend, pool, shifts)
    options = dict(rotations=rotations, shifts=shifts, top_b=top_b, backend=backend,
        rotation_chunk_size=rotation_chunk_size, d0=d0, method=method,
        frequency_chunk_size=frequency_chunk_size)
    # Polar output indices refer to an expanded frame/angle bank. The generic
    # pool reducer assumes one output index per input rotation and cannot merge
    # that representation without changing its public indexing contract.
    if pool is not None and len(pool) > 1 and method != "polar_fft":
        return _search_pose_bank_parallel(volume, images, coords, ctf_params, pool=pool, **options)
    return _search_pose_bank_single(volume, images, coords, ctf_params, pose_cache=pose_cache, **options)


def _search_pose_bank_single(volume, images, coords, ctf_params=None, *, rotations,
                            shifts=None, top_b=1, backend="auto", rotation_chunk_size=256,
                            d0=None, method="exhaustive", frequency_chunk_size=32,
                            threaded=False, pose_cache=None):
    D = int(volume.shape[0])
    d0 = D if d0 is None else int(d0)
    device = volume.device
    if backend == "metal" and device.type != "mps":
        raise ValueError("metal backend requires MPS")
    reuse = method in ("cached_v2", "wmma_v2")
    # For these small integer grids avoid many serialized device reductions.
    validated = _validate_coords(torch.as_tensor(coords).cpu() if reuse else coords,d0)
    c = validated.to(device)
    y = images.to(device=device,dtype=torch.complex64).contiguous()
    R = rotations.to(device=device,dtype=torch.float32).contiguous()
    if y.ndim != 2 or y.shape != (len(images),len(c)) or not bool(torch.isfinite(y).all()):
        raise ValueError("images must be finite [N,K] complex spectra")
    if (R.ndim != 3 or R.shape[1:] != (3,3) or not len(R) or top_b < 1
            or (top_b > len(R) and method != "polar_fft")):
        raise ValueError("rotations must be nonempty [M,3,3] with a valid top_b")
    if backend not in ("auto","torch","triton","metal") or rotation_chunk_size < 1:
        raise ValueError("invalid backend or rotation_chunk_size")
    if method not in ("exhaustive", "bounded", "fp16_gemm", "polar_fft", "cached_v2", "wmma_v2"):
        raise ValueError("invalid search method")
    if shifts is None:
        shifts = torch.zeros((1,2),device=device)
    S = shifts.to(device=device,dtype=torch.float32)
    shared_shifts = S.ndim == 2
    if S.ndim == 2:
        S = S[None].expand(len(y),-1,-1)
    if S.ndim != 3 or S.shape[0] != len(y) or S.shape[2] != 2 or not S.shape[1] or not bool(torch.isfinite(S).all()):
        raise ValueError("shifts must be finite [Q,2] or [N,Q,2]")
    p = None if ctf_params is None else ctf_params.to(device=device,dtype=torch.float32)
    complete,radius = _complete_disk(validated if reuse else c)
    if radius > D//2-1:
        raise ValueError("coordinate radius exceeds the volume interpolation support")
    if reuse:
        kp = ((len(c)+127)//128)*128
        nq = len(y)*S.size(1)
        width = min(len(R), rotation_chunk_size)
        use_cache = (not threaded and backend != "torch" and complete and radius >= 1
                     and device.type == "cuda" and torch.version.hip and nq > 0
                     and nq*kp <= 16*1024**2 and nq*width <= 8*1024**2
                     and width*kp <= 32*1024**2
                     and getattr(torch.cuda.get_device_properties(device),"gcnArchName","").split(":")[0] == "gfx1201")
        if use_cache:
            from ._pose_wmma import search_bank
            cp = None if p is None else p.contiguous()
            if cp is not None:
                if cp.shape != (len(y),9):
                    raise ValueError("one CTF parameter row is required per image")
                if d0 != D:
                    cp = cp.clone()
                    cp[:,6] *= d0/D
            with torch.cuda.device(device):
                return search_bank(volume.contiguous(),_dense(y,c,D),cp,R,S,d0,radius,
                                   rotation_chunk_size,top_b,method,pose_cache)
        result = _search_pose_bank_single(volume,y,c,p,rotations=R,shifts=S,top_b=top_b,
            backend=backend,rotation_chunk_size=rotation_chunk_size,d0=d0,threaded=threaded)
        result["diagnostics"].update(requested_method=method,method="exhaustive",
            fallback_reason="requires a single gfx1201 worker, complete disk and bounded workspace")
        return result
    C = torch.ones_like(y.real) if p is None else evaluate_ctf(p,c,d0)
    if C.shape != y.shape:
        raise ValueError("one CTF parameter row is required per image")
    if method == "polar_fft":
        if not complete:
            result = _search_pose_bank_single(volume,y,c,p,rotations=R,shifts=S,
                top_b=top_b,backend=backend,rotation_chunk_size=rotation_chunk_size,
                d0=d0,method="exhaustive",threaded=threaded)
            result["diagnostics"].update(requested_method="polar_fft",
                fallback_reason="polar resampling requires a complete Cartesian disk")
            return result
        return _search_pose_bank_polar(volume,y,c,p,R,S,top_b,d0,radius)
    if method == "fp16_gemm":
        return _search_pose_bank_fp16(volume,y,c,C,R,S,top_b,d0,rotation_chunk_size)
    if method == "bounded":
        if not shared_shifts:
            raise ValueError("bounded search requires shared shifts [Q,2], not per-particle shift grids")
        from .ab_initio_bounds import finite_bank_branch_and_bound
        # Low-frequency prefixes often prune earlier; ordering does not change
        # the full objective or validity of the nonnegative partial-sum bound.
        order = c.square().sum(-1).argsort(stable=True)
        ordered_coords = c[order]
        def projection_loader(indices):
            return _project_fourier(volume,R[indices],ordered_coords)
        bounded = finite_bank_branch_and_bound(y[:,order],projection_loader,ordered_coords,S[0],
            box_size=d0,ctf=C[:,order],weights=_beta(ordered_coords),top_b=top_b,
            n_rotations=len(R),rotation_chunk_size=rotation_chunk_size,
            frequency_chunk_size=frequency_chunk_size)
        diagnostics = dict(bounded.diagnostics)
        diagnostics.update({"backend":"torch_bounded","method":"bounded",
            "finite_bank_exhaustive":all(count == 0 for count in diagnostics["pruned_rotations_per_particle"]),
            "continuous_optimum_certified":False,"rotation_count":len(R),"shift_count":S.shape[1]})
        return {"scores":bounded.scores,"rotations":R[bounded.rotation_indices],
            "shifts":S[0][bounded.shift_indices],"indices":bounded.rotation_indices,
            "diagnostics":diagnostics}
    if device.type == "mps" and backend in ("auto","metal"):
        from .metal.refine import bank_search
        return bank_search(volume.contiguous(),y,c,C,R,S,d0,top_b,rotation_chunk_size,_beta(c))
    use_triton = backend != "torch" and device.type == "cuda" and complete
    if backend == "triton" and not use_triton:
        raise ValueError("triton bank scoring requires CUDA/ROCm and a complete integer-radius disk")
    if use_triton:
        from .kernels import triton_estep_pose_search
        dense_y = _dense(y,c,D)
        cp = None if p is None else p.clone()
        if cp is not None:
            cp[:,6] *= d0/D
    beta = _beta(c)
    dc_energy = y[:,c.square().sum(-1) == 0].abs().square().sum(-1)
    # Remove the full DC residual, including the possible reference-map DC.
    dc_model = volume[0,0,0].real
    dc_ctf = C[:,c.square().sum(-1) == 0]
    dc_residual = ((dc_ctf*dc_model-y[:,c.square().sum(-1) == 0]).abs().square().sum(-1)
                   if dc_ctf.shape[1] else dc_energy)
    best_scores = torch.empty((len(y),0),device=device)
    best_indices = torch.empty((len(y),0),dtype=torch.long,device=device)
    best_shifts = torch.empty((len(y),0,2),device=device)
    for start in range(0,len(R),rotation_chunk_size):
        r = R[start:start+rotation_chunk_size]
        score_min = torch.full((len(y),len(r)),torch.inf,device=device)
        shift_min = torch.zeros((len(y),len(r),2),device=device)
        if not use_triton:
            slices = _project_fourier(volume,r,c)
        if use_triton:
            # Pack translations as particles: each shared-bank kernel invocation
            # interpolates the rotation slices once for the entire shift block.
            # Bound expansion independently of particle count and shift count.
            shift_chunk = max(1,512//len(y))
            rows = torch.arange(len(y),device=device)
            for shift_start in range(0,S.shape[1],shift_chunk):
                block = S[:,shift_start:shift_start+shift_chunk]
                count = block.shape[1]
                packed_y = dense_y[:,None].expand(-1,count,-1,-1).reshape(-1,D,D//2+1).contiguous()
                packed_cp = None if cp is None else cp[:,None].expand(-1,count,-1).reshape(-1,9).contiguous()
                kernel_args = (volume.contiguous(),packed_y,r,packed_cp)
                kernel_kwargs = dict(fourier_radius_cutoff=radius,
                    shifts=(block.reshape(-1,2)*(D/d0)).contiguous())
                scores = (_native_call(triton_estep_pose_search,*kernel_args,**kernel_kwargs)
                          if threaded else triton_estep_pose_search(*kernel_args,**kernel_kwargs))
                score_block,index = scores.reshape(len(y),count,len(r)).min(dim=1)
                score_block = score_block-dc_residual[:,None]
                selected_shifts = block[rows[:,None],index]
                improve = score_block < score_min
                score_min = torch.minimum(score_min,score_block)
                shift_min = torch.where(improve[...,None],selected_shifts,shift_min)
        else:
            for si in range(S.shape[1]):
                ss = S[:,si].contiguous()
                y_aligned = y*_phase(c,ss,d0)
                weighted_y = beta[None]*C*y_aligned
                # No materialized [N,M,K] residual tensor.
                scores = ((y.abs().square()*beta).sum(-1)[:,None]
                    + (C.square()*beta)@slices.abs().square().T
                    - 2*(weighted_y.real@slices.real.T+weighted_y.imag@slices.imag.T))
                improve = scores < score_min
                score_min = torch.minimum(score_min,scores)
                shift_min = torch.where(improve[...,None],ss[:,None],shift_min)
        indices = torch.arange(start,start+len(r),device=device).expand(len(y),-1)
        all_scores = torch.cat((best_scores,score_min),1)
        all_indices = torch.cat((best_indices,indices),1)
        all_shifts = torch.cat((best_shifts,shift_min),1)
        chosen = all_scores.topk(min(top_b,all_scores.shape[1]),largest=False,dim=1).indices
        best_scores = all_scores.gather(1,chosen)
        best_indices = all_indices.gather(1,chosen)
        best_shifts = all_shifts.gather(1,chosen[...,None].expand(-1,-1,2))
    return {"scores":best_scores,"rotations":R[best_indices],"shifts":best_shifts,
        "indices":best_indices,"diagnostics":{"backend":"triton" if use_triton else "torch",
        "finite_bank_exhaustive":True,"continuous_optimum_certified":False,
        "rotation_count":len(R),"shift_count":S.shape[1]}}


def _search_pose_bank_fp16(volume, images, coords, ctf, rotations, shifts, top_b,
                          d0, rotation_chunk_size):
    """Return original residual units after interval-selected FP32 bank rescoring."""
    from .polar_ring_fft import score_shared_rotations_fp16_gemm

    n, q, device = len(images), shifts.shape[1], volume.device
    beta = _beta(coords)
    observation_energy = (images.abs().square()*beta).sum(-1)
    rows = torch.arange(n,device=device)[:,None]
    best_scores = images.real.new_empty((n,0))
    best_indices = torch.empty((n,0),device=device,dtype=torch.long)
    best_shifts = shifts.new_empty((n,0,2))
    chunks, rescored_count, max_error_bound, max_template_energy = 0, 0, 0.0, 0.0
    for start in range(0,len(rotations),rotation_chunk_size):
        block = rotations[start:start+rotation_chunk_size]
        # The best B rotations may contribute up to B*Q hypotheses. Certifying
        # that larger hypothesis set also covers best-shift-per-rotation Top-B.
        centered,info = score_shared_rotations_fp16_gemm(volume,images,coords,
            rotations=block,shifts=shifts,ctf=ctf,weights=beta,box_size=d0,
            top_b=min(top_b*q,len(block)*q),rescore=True,return_diagnostics=True)
        maxima,shift_indices = centered.max(dim=1)
        residuals = observation_energy[:,None]-2*maxima
        selected_shifts = shifts[rows,shift_indices]
        indices = torch.arange(start,start+len(block),device=device).expand(n,-1)
        combined = torch.cat((best_scores,residuals),1)
        all_indices = torch.cat((best_indices,indices),1)
        all_shifts = torch.cat((best_shifts,selected_shifts),1)
        chosen = combined.argsort(dim=1,stable=True)[:,:min(top_b,combined.shape[1])]
        best_scores = combined.gather(1,chosen)
        best_indices = all_indices.gather(1,chosen)
        best_shifts = all_shifts.gather(1,chosen[...,None].expand(-1,-1,2))
        rescored_count += info["rescored_count"]
        max_error_bound = max(max_error_bound,float(info["error_bounds"].max()))
        max_template_energy = max(max_template_energy,info["max_unscaled_template_energy"])
        chunks += 1
    diagnostics = dict(method="fp16_gemm",backend="fp16_gemm",
        matrix_backend=info["backend"],unique_rotation_gathers=chunks,
        gathered_rotation_count=len(rotations),cross_gemm_count=chunks,
        energy_gemm_count=chunks,rescored_count=rescored_count,
        maximum_score_error_bound=max_error_bound,
        max_unscaled_template_energy=max_template_energy,
        top_b_certified_for_prepared_fp32_bank=info["top_b_certified_for_prepared_fp32_bank"],
        finite_bank_exhaustive=True,continuous_optimum_certified=False,
        rotation_count=len(rotations),shift_count=q,rotation_chunks=chunks,
        projected_rotations=len(rotations),score_convention="weighted_squared_residual")
    return {"scores":best_scores,"rotations":rotations[best_indices],
        "shifts":best_shifts,"indices":best_indices,"diagnostics":diagnostics}


def _search_pose_bank_polar(volume, images, coords, ctf_params, rotations, shifts,
                           top_b, d0, radius, radial_precision=None):
    """Polar proposal followed by Cartesian FP32 scoring of an expanded bank."""
    from .polar_ring_fft import PolarRingGrid, PolarRingScorer

    device, D, n = volume.device, volume.shape[0], len(images)
    gpu = volume.is_cuda and top_b <= 16
    grid = PolarRingGrid(d0,radius=radius,device=device,dtype=torch.float32,
        **(dict(bandlimit=min(63,math.ceil(math.pi*radius)),n_rings=math.ceil(radius)) if gpu else {}))
    scorer = PolarRingScorer(volume,rotations,grid,oversample=2,
        matrix_dtype=torch.float16 if gpu else torch.float32)
    dense = _dense(images,coords,D)
    # Compact independent spectra omit negative ky on the kx=0 boundary.
    # Complete that line before inverse FFT / real-space padding.
    boundary = (coords[:,0] == 0) & (coords[:,1] != 0)
    dense[:,(-coords[boundary,1])%D,0] = images[:,boundary].conj()
    rotation_count = len(rotations)*grid.n_phi
    def decode(indices):
        frames = rotations[indices//grid.n_phi]
        angle = grid.angles[indices%grid.n_phi]
        co,si = angle.cos()[...,None],angle.sin()[...,None]
        return torch.stack((frames[...,0]*co+frames[...,1]*si,
                            -frames[...,0]*si+frames[...,1]*co,frames[...,2]),-1)
    if top_b > rotation_count:
        raise ValueError("top_b exceeds the expanded polar rotation bank")
    # Keep several polar candidates for each final Cartesian incumbent. This
    # is a proposal policy, not an interpolation or quadrature error bound.
    candidate_count = min(rotation_count,max(top_b,4*top_b),16) if gpu else min(rotation_count,max(top_b,4*top_b))
    if gpu:
        summary = scorer.score_online_lse(dense,ctf_params=ctf_params,shifts=shifts,
            topk=candidate_count,shift_chunk_size=min(9,shifts.shape[1]),view_chunk_size=256,
            weights=None if radial_precision is None else _radial_precision(radial_precision,grid.coords))
        selected = summary.top_indices.remainder(rotation_count)
        # Joint pose/shift Top-K may contain too few distinct rotations. A
        # deterministic small reserve preserves top-B cardinality without ever
        # allocating the full N x Q x V x angle score tensor.
        reserve = torch.arange(candidate_count,device=device).expand(n,-1)
        expanded = torch.cat((selected,reserve),1)
        earlier = torch.tril(torch.ones((2*candidate_count,2*candidate_count),
                                       device=device,dtype=torch.bool),diagonal=-1)
        duplicate = ((expanded[:,:,None] == expanded[:,None,:]) & earlier).any(-1)
        order = duplicate.to(torch.int32).argsort(dim=1,stable=True)[:,:candidate_count]
        selected = expanded.gather(1,order)
        info = dict(template_truncation_norm=scorer.template_truncation_norm,
                    fused_template_builder=scorer.use_fused_builder,
                    scoring="online_lse_fp16",retained_polar_mass_median=float(summary.captured_mass.median()))
    else:
        polar,info = scorer.score(dense,ctf_params=ctf_params,shifts=shifts,return_diagnostics=True,
            weights=None if radial_precision is None else _radial_precision(radial_precision,grid.coords))
        proposal = polar.flatten(2).max(dim=1).values
        selected = proposal.argsort(dim=1,descending=True,stable=True)[:,:candidate_count]
    selected_rotations = decode(selected)
    slices = _project_fourier(volume,selected_rotations.reshape(-1,3,3),coords)
    slices = slices.reshape(n,candidate_count,-1)
    beta = _beta(coords)
    if radial_precision is not None:
        beta = beta*_radial_precision(radial_precision,coords)
    ctf = (torch.ones_like(images.real) if ctf_params is None
           else evaluate_ctf(ctf_params,coords,d0))
    phase = _phase(coords,shifts.reshape(-1,2),d0).reshape(n,shifts.shape[1],-1)
    weighted_y = images[:,None]*phase*(beta[None,None]*ctf[:,None])
    cross = (torch.einsum("nqk,njk->nqj",weighted_y.real,slices.real)
             + torch.einsum("nqk,njk->nqj",weighted_y.imag,slices.imag))
    model_energy = (ctf.square()[:,None]*beta*slices.abs().square()).sum(-1)
    observation_energy = (images.abs().square()*beta).sum(-1)
    residual = observation_energy[:,None,None]+model_energy[:,None]-2*cross
    minima,shift_indices = residual.min(dim=1)
    chosen = minima.argsort(dim=1,stable=True)[:,:top_b]
    indices = selected.gather(1,chosen)
    chosen_shifts = shift_indices.gather(1,chosen)
    rows = torch.arange(n,device=device)[:,None]
    # Search diagnostics are scalar/JSON metadata; the public ring operator
    # separately exposes its full per-view error arrays for numerical audits.
    diagnostics = {key:value for key,value in info.items() if not torch.is_tensor(value)}
    diagnostics.update(method="polar_fft",backend="polar_fft",
        max_template_truncation_norm=float(info["template_truncation_norm"].max()),
        finite_bank_exhaustive=False,finite_bank_top_b_certified=False,
        continuous_optimum_certified=False,rotation_count=rotation_count,
        viewing_frame_count=len(rotations),shift_count=shifts.shape[1],
        cartesian_rescored_rotations_per_particle=candidate_count,
        score_convention="weighted_squared_residual",
        proposal_objective="polar_quadrature",final_objective="Cartesian_FP32",
        polar_cartesian_screening_certified=False)
    return {"scores":minima.gather(1,chosen),"rotations":selected_rotations[rows,chosen],
        "shifts":shifts[rows,chosen_shifts],"indices":indices,"diagnostics":diagnostics}


def _search_pose_bank_parallel(volume, images, coords, ctf_params, *, pool, rotations,
                              shifts, top_b, backend, rotation_chunk_size, d0, method,
                              frequency_chunk_size):
    if rotations.ndim != 3 or rotations.shape[1:] != (3,3) or not 1 <= top_b <= len(rotations):
        raise ValueError("rotations must be [M,3,3] with 1 <= top_b <= M")
    if rotation_chunk_size < 1:
        raise ValueError("invalid backend or rotation_chunk_size")
    # Complete producer work before copies from another device's worker stream.
    _synchronize_inputs(volume, images, coords, ctf_params, rotations, shifts)
    inputs = (volume, images, coords, ctf_params, shifts)
    prepared = pool.map(lambda rank, dev: tuple(
        value.to(dev).contiguous() if isinstance(value, torch.Tensor) else value for value in inputs))
    device, n = volume.device, len(images)
    best_scores = torch.empty((n,0),device=device)
    best_indices = torch.empty((n,0),device=device,dtype=torch.long)
    best_shifts = torch.empty((n,0,2),device=device)
    diagnostics, backends = {}, set()
    residual_terms = 0
    fp16_counts = {key:0 for key in ("unique_rotation_gathers","cross_gemm_count",
                                    "energy_gemm_count","rescored_count")}
    matrix_backends = set()
    max_error_bound,max_template_energy = 0.0,0.0
    for start in range(0,len(rotations),rotation_chunk_size):
        stop = min(start+rotation_chunk_size,len(rotations))
        width = stop-start
        def work(rank, dev):
            lo = start+rank*width//len(pool)
            hi = start+(rank+1)*width//len(pool)
            if lo == hi:
                return None
            v,y,c,p,s = prepared[rank]
            part = _search_pose_bank_single(v,y,c,p,rotations=rotations[lo:hi].to(dev),
                shifts=s,top_b=hi-lo,backend=backend,rotation_chunk_size=hi-lo,d0=d0,
                method=method,frequency_chunk_size=frequency_chunk_size,threaded=True)
            # Restore the original bank order before the unchanged leader top-k.
            order = part["indices"].argsort(dim=1)
            return (part["scores"].gather(1,order),
                    part["shifts"].gather(1,order[...,None].expand(-1,-1,2)),part["diagnostics"])
        parts = [part for part in pool.map(work) if part is not None]
        scores = torch.cat([part[0].to(device) for part in parts],1)
        selected_shifts = torch.cat([part[1].to(device) for part in parts],1)
        for _,_,info in parts:
            backends.add(info["backend"])
            diagnostics = info
            residual_terms += info.get("evaluated_residual_terms",0)
            if method == "fp16_gemm":
                for key in fp16_counts:
                    fp16_counts[key] += info[key]
                matrix_backends.add(info["matrix_backend"])
                max_error_bound = max(max_error_bound,info["maximum_score_error_bound"])
                max_template_energy = max(max_template_energy,info["max_unscaled_template_energy"])
        indices = torch.arange(start,stop,device=device).expand(n,-1)
        all_scores = torch.cat((best_scores,scores),1)
        all_indices = torch.cat((best_indices,indices),1)
        all_shifts = torch.cat((best_shifts,selected_shifts),1)
        count = min(top_b,all_scores.shape[1])
        chosen = (all_scores.argsort(dim=1,stable=True)[:,:count] if method in ("bounded", "fp16_gemm")
                  else all_scores.topk(count,largest=False,dim=1).indices)
        best_scores = all_scores.gather(1,chosen)
        best_indices = all_indices.gather(1,chosen)
        best_shifts = all_shifts.gather(1,chosen[...,None].expand(-1,-1,2))
    diagnostics = dict(diagnostics,rotation_count=len(rotations),finite_bank_exhaustive=True,
        backend=next(iter(backends)) if len(backends) == 1 else "mixed",
        devices=[str(d) for d in pool.devices])
    if method == "fp16_gemm":
        diagnostics.update(fp16_counts,gathered_rotation_count=len(rotations),
            projected_rotations=len(rotations),maximum_score_error_bound=max_error_bound,
            max_unscaled_template_energy=max_template_energy,
            matrix_backend=next(iter(matrix_backends)) if len(matrix_backends) == 1 else "mixed")
    if method == "bounded":
        diagnostics.update(finite_bank_top_b_certified=True,
            kth_incumbent_scores=best_scores[:,-1].cpu().tolist(),
            excluded_score_lower_bounds=best_scores[:,-1].cpu().tolist(),
            fully_scored_rotations_per_particle=[len(rotations)]*n,
            pruned_rotations_per_particle=[0]*n,projected_rotations=len(rotations),
            evaluated_residual_terms=residual_terms,exhaustive_residual_terms=residual_terms)
    selected = rotations[best_indices.to(rotations.device)].to(device=device,dtype=torch.float32)
    return {"scores":best_scores,"rotations":selected,"shifts":best_shifts,
            "indices":best_indices,"diagnostics":diagnostics}



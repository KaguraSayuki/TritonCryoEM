"""Configuration, Fourier geometry, CTF evaluation, volume centering, and O(3) alignment helpers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math

import torch

from .symmetry import build_point_group, filter_so3_fundamental_domain, fold_poses_to_asymmetric_unit


def _hermitian(volume):
    D = volume.shape[0]
    j = (-torch.arange(D, device=volume.device)) % D
    for col in (0, D // 2):
        p = volume[:, :, col]
        volume[:, :, col] = 0.5 * (p + p[j[:, None], j[None]].conj())
    return volume


@dataclass(frozen=True)
class AbInitioConfig:
    """``iterations`` counts minibatch updates, not epochs.

    CTF sampling, coordinates and shifts refer to final ``box_size`` even with
    smaller intermediate ``stage_box_sizes``. Physical field of view stays fixed.
    ``noise_std`` is the initial Fourier RMS relative to sampled particle RMS;
    the real-space IID Gaussian standard deviation is noise_std/sqrt(D**3).
    Symmetry is an explicit user constraint; no reference or poses are accepted.
    """
    box_size: int
    iterations: int = 30
    batch_size: int = 64
    n_global_rotations: int = 1024
    top_b: int = 4
    symmetry: str = "C1"
    seed: int = 0
    device: str = "auto"
    backend: str = "auto"
    coarse_search_method: str = "auto"
    initial_radius: float = 3.0
    final_radius: float | None = None
    learning_rate: float = 0.2
    lr_decay_power: float = 0.6
    lr_decay_steps: float = 1000.0
    momentum: float = 0.9
    noise_std: float = 0.01
    preconditioner_floor: float = 0.01
    preconditioner_decay: float = 0.9
    local_cone_radius_deg: float = 20.0
    local_step_deg: float = 15.0
    shift_half_width: int = 1
    shift_step_px: float = 1.0
    global_shift_half_width: int = 1
    global_shift_step_px: float = 1.0
    global_search_interval: int = 1
    rotation_chunk_size: int = 256
    stage_box_sizes: tuple[int, ...] | None = None
    final_n_global_rotations: int | None = None
    final_local_step_deg: float | None = None
    final_local_radius_deg: float = 6.0
    posterior_top_k: int = 4
    temperature_start: float = 2.0
    temperature_end: float = 0.25
    devices: tuple[str, ...] | None = None
    recenter_interval: int = 0
    final_global_assignment: bool = True
    support_radius: float | None = None
    support_soft_edge: float = 6.0
    solvent_clamp_negative: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.support_soft_edge) or self.support_soft_edge < 0:
            raise ValueError("support_soft_edge must be finite and nonnegative")
        if self.support_radius is not None and (not math.isfinite(self.support_radius) or self.support_radius <= 0 or self.support_radius+self.support_soft_edge >= self.box_size/2):
            raise ValueError("support_radius plus soft edge must lie inside box_size/2")
        if self.solvent_clamp_negative is not None and (not math.isfinite(self.solvent_clamp_negative) or not 0 <= self.solvent_clamp_negative <= 1):
            raise ValueError("solvent_clamp_negative must be in [0,1]")
        if isinstance(self.recenter_interval, bool) or not isinstance(self.recenter_interval, int) or self.recenter_interval < 0:
            raise ValueError("recenter_interval must be a nonnegative integer")
        if not isinstance(self.final_global_assignment, bool):
            raise ValueError("final_global_assignment must be boolean")
        if self.devices is not None:
            if not self.devices or isinstance(self.devices, str):
                raise ValueError("devices must be a nonempty sequence of device names")
            if any(torch.device(d).type not in ("cpu", "cuda", "mps") for d in self.devices):
                raise ValueError("devices supports CPU, MPS and CUDA/ROCm devices")
            if any(torch.device(d).type == "mps" for d in self.devices) and (len(self.devices) != 1 or torch.device(self.devices[0]).index not in (None,0)):
                raise ValueError("MPS requires a single Apple GPU")
        for name in ("box_size", "iterations", "batch_size", "n_global_rotations",
                     "top_b", "global_search_interval", "rotation_chunk_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.box_size < 8 or self.box_size % 2:
            raise ValueError("box_size must be even and at least 8")
        if self.top_b > self.n_global_rotations:
            raise ValueError("top_b must not exceed n_global_rotations")
        if self.backend not in ("auto", "torch", "triton", "metal"):
            raise ValueError("backend must be auto, torch, triton, or metal")
        if self.coarse_search_method not in ("auto", "exhaustive", "bounded", "fp16_gemm", "polar_fft", "cached_v2", "wmma_v2"):
            raise ValueError("invalid coarse_search_method")
        for name in ("learning_rate", "noise_std", "preconditioner_floor", "initial_radius"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.lr_decay_power) or not 0.5 < self.lr_decay_power <= 1:
            raise ValueError("lr_decay_power must be in (0.5,1]")
        if not math.isfinite(self.lr_decay_steps) or self.lr_decay_steps <= 0:
            raise ValueError("lr_decay_steps must be positive")
        for name in ("momentum", "preconditioner_decay"):
            if not math.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        for name in ("shift_half_width", "global_shift_half_width"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("local_cone_radius_deg", "local_step_deg", "shift_step_px", "global_shift_step_px"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.local_cone_radius_deg > 180:
            raise ValueError("local_cone_radius_deg must not exceed 180")
        radius = self.box_size // 2 - 2 if self.final_radius is None else self.final_radius
        if not math.isfinite(radius) or radius < 1 or radius > self.box_size // 2 - 2:
            raise ValueError("final_radius must be in [1, box_size/2-2]")
        if min(self.initial_radius, self.box_size//2-2) > radius:
            raise ValueError("initial_radius must not exceed final_radius")
        stages = self.stage_box_sizes or (self.box_size,)
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 8 or d % 2 for d in stages):
            raise ValueError("stage_box_sizes must contain even integers >= 8")
        if tuple(sorted(set(stages))) != tuple(stages) or stages[-1] != self.box_size:
            raise ValueError("stage_box_sizes must increase strictly and end at box_size")
        if len(stages) > self.iterations:
            raise ValueError("iterations must allow at least one update per volume stage")
        if self.final_n_global_rotations is not None and (not isinstance(self.final_n_global_rotations, int) or self.final_n_global_rotations < self.top_b):
            raise ValueError("final_n_global_rotations must be at least top_b")
        if not isinstance(self.posterior_top_k, int) or self.posterior_top_k < 1:
            raise ValueError("posterior_top_k must be a positive integer")
        for name in ("temperature_start", "temperature_end", "final_local_radius_deg"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.final_local_step_deg is not None and (not math.isfinite(self.final_local_step_deg) or self.final_local_step_deg <= 0):
            raise ValueError("final_local_step_deg must be positive")
        build_point_group(self.symmetry)


@dataclass
class AbInitioResult:
    volume_fourier: torch.Tensor
    volume_real: torch.Tensor
    rotations: torch.Tensor
    shifts: torch.Tensor
    trajectory: list[dict]
    diagnostics: dict = field(default_factory=dict)


def fourier_coordinates(box_size: int, radius: float | None = None, *, device="cpu") -> torch.Tensor:
    """Integer [K,2] independent rFFT frequencies including DC, in (kx,ky)."""
    if box_size < 4 or box_size % 2:
        raise ValueError("box_size must be even and at least 4")
    r = box_size // 2 - 2 if radius is None else float(radius)
    if not math.isfinite(r) or not 0 <= r < box_size / 2:
        raise ValueError("radius must be finite in [0, box_size/2)")
    k = torch.arange(-math.floor(r), math.floor(r) + 1, device=device)
    yy, xx = torch.meshgrid(k, torch.arange(math.floor(r) + 1, device=device), indexing="ij")
    keep = (xx.square()+yy.square() <= r*r) & ((xx > 0) | (yy >= 0))
    return torch.stack((xx[keep], yy[keep]), -1).long().contiguous()


def super_fibonacci_so3(n: int, *, device="cpu", dtype=torch.float32, symmetry="C1") -> torch.Tensor:
    """Approximately Haar-uniform Super-Fibonacci quaternion samples on SO(3).

    No nesting or exact-covering claim. Symmetry folds all n nodes to left-coset
    representatives; it does not reduce their cardinality by the group order.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be float32 or float64")
    if torch.device(device).type == "mps":
        if dtype == torch.float64:
            raise ValueError("MPS does not support FP64 rotations")
        return super_fibonacci_so3(n, dtype=dtype, symmetry=symmetry).to(device)
    s = torch.arange(n, dtype=torch.float64, device=device) + 0.5
    r, t = (s/n).sqrt(), (1-s/n).sqrt()
    alpha, beta = 2*math.pi*s/math.sqrt(2), 2*math.pi*s/1.5337511687552042881
    x,y,z,w = r*alpha.sin(), r*alpha.cos(), t*beta.sin(), t*beta.cos()
    R = torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)), -1).reshape(n,3,3)
    group = build_point_group(symmetry, device=device, dtype=torch.float64)
    if len(group) > 1:
        R = fold_poses_to_asymmetric_unit(R, group)
    return R.to(dtype).contiguous()


def _validate_coords(coords, box_size):
    c = torch.as_tensor(coords)
    if c.device.type == "mps":
        return _validate_coords(c.cpu(),box_size).to(c.device)
    if c.ndim != 2 or c.shape[1] != 2 or not len(c):
        raise ValueError("coords must have nonempty shape [K,2]")
    if not bool(torch.isfinite(c).all()) or not bool((c == c.round()).all()):
        raise ValueError("coords must be finite integer Fourier indices")
    c = c.long()
    if not bool(((c[:,0] >= 0) & (c[:,0] < box_size/2) & (c[:,1].abs() < box_size/2)).all()):
        raise ValueError("coords must lie inside the rFFT grid and exclude Nyquist")
    if not bool(((c[:,0] > 0) | (c[:,1] >= 0)).all()):
        raise ValueError("use independent frequencies: kx>0 or ky>=0")
    # (kx, ky) -> kx * D + ky is injective for |ky| < D/2.
    unique = (torch.unique(c[:,0]*box_size+c[:,1]) if c.device.type == "cpu"
              else torch.unique(c,dim=0))
    if len(unique) != len(c):
        raise ValueError("coords contains duplicate frequencies")
    return c


def evaluate_ctf(ctf_params: torch.Tensor, coords: torch.Tensor, box_size: int) -> torch.Tensor:
    """Kernel CTF: [dfU/A,dfV/A,angle/rad,lambda/A,Cs/A,amp,apix/A,B/A2,phase/rad]."""
    p = torch.as_tensor(ctf_params)
    if p.ndim != 2 or p.shape[1] != 9:
        raise ValueError("ctf_params must have shape [N,9]")
    if not p.is_floating_point():
        p = p.float()
    if not bool(torch.isfinite(p).all()) or not bool((p[:,3] > 0).all()) or not bool((p[:,6] > 0).all()):
        raise ValueError("CTF parameters must be finite with positive wavelength and pixel size")
    if not bool(((p[:,5] >= 0) & (p[:,5] <= 1)).all()) or not bool((p[:,7] >= 0).all()):
        raise ValueError("CTF amplitude contrast must be in [0,1] and B factor nonnegative")
    k = coords.to(device=p.device, dtype=p.dtype)
    x,y = k[:,0][None],k[:,1][None]
    du,dv,angle,lam,cs,amp,apix,bfac,phase = (p[:,j:j+1] for j in range(9))
    scale2 = (box_size*apix).reciprocal().square()
    dm,dd = (du+dv)/2,(du-dv)/2
    u = (x*x+y*y)*scale2
    astig = ((dm+dd*(2*angle).cos())*x*x + 2*dd*(2*angle).sin()*x*y + (dm-dd*(2*angle).cos())*y*y)*scale2
    chi = math.pi*lam*astig-0.5*math.pi*cs*lam.pow(3)*u.square()+phase
    return -torch.exp(-0.25*bfac*u)*((1-amp.square()).clamp_min(0).sqrt()*chi.sin()+amp*chi.cos())


def _sample_points(volume, points):
    D,H = volume.shape[0],volume.shape[-1]
    flip = points[...,0] < 0
    q = torch.where(flip[...,None],-points,points)
    base = q.floor().long()
    frac = q-base
    out = torch.zeros(points.shape[:-1],device=volume.device,dtype=volume.dtype)
    for ez in (0,1):
        for ey in (0,1):
            for ex in (0,1):
                x,y,z = base[...,0]+ex,(base[...,1]+ey)%D,(base[...,2]+ez)%D
                w = (frac[...,0] if ex else 1-frac[...,0])*(frac[...,1] if ey else 1-frac[...,1])*(frac[...,2] if ez else 1-frac[...,2])
                valid = (x >= 0) & (x < H)
                out = out+volume[z,y,x.clamp(0,H-1)]*(w*valid)
    return torch.where(flip,out.conj(),out)


def project_fourier(volume_fourier, rotations, coords):
    """Trilinear central slices [M,K], matching the Triton half-space projector."""
    v = volume_fourier
    if v.ndim != 3 or not v.is_complex() or v.shape != (v.shape[0],v.shape[0],v.shape[0]//2+1):
        raise ValueError("volume_fourier must be a complex cubic rFFT grid [D,D,D//2+1]")
    if rotations.ndim != 3 or rotations.shape[-2:] != (3,3):
        raise ValueError("rotations must have shape [M,3,3]")
    k = coords.to(device=v.device,dtype=v.real.dtype)
    r = rotations.to(device=v.device,dtype=v.real.dtype)
    q = r[:,None,:,0]*k[None,:,0,None]+r[:,None,:,1]*k[None,:,1,None]
    out = _sample_points(v,q)
    dc = k.square().sum(-1) == 0
    if bool(dc.any()):
        out[:,dc] = out[:,dc].real.to(out.dtype)
    return out


def _phase(coords, shifts, d0):
    if shifts.device.type == "mps":
        from .metal.refine import compact_grid, phase_table
        return torch.view_as_complex(phase_table(compact_grid(*coords.T),shifts,d0))
    phase = (2*math.pi/d0)*(shifts[:,0:1].double()*coords[None,:,1].double()+shifts[:,1:2].double()*coords[None,:,0].double())
    return torch.polar(torch.ones_like(phase),phase).to(torch.complex64)


@torch.no_grad()
def recenter_fourier_volume(volume, *, threshold=0.1, radius=None, min_resultant=0.2,
                            support_radius=None):
    """Translate a periodic squared-density centroid to the centered box origin.

    Return (spectrum, translation_xyz). A phase ramp preserves Fourier support.
    ``radius`` restricts centroid estimation to trained frequencies, not the
    translated spectrum. Weak circular resultants leave the gauge unchanged.
    Use Nyquist-free spectra for exact fractional translations of a real map.
    The returned translation must also be applied to optimizer momentum, and
    its detector projection subtracted from stored particle shifts.
    """
    d = volume.shape[0]
    if volume.shape != (d, d, d//2+1) or not volume.is_complex():
        raise ValueError("expected a cubic complex rFFT half-volume")
    if not 0 <= threshold < 1:
        raise ValueError("threshold must be in [0,1)")
    if not 0 <= min_resultant <= 1:
        raise ValueError("min_resultant must be in [0,1]")
    density_spectrum = volume
    if radius is not None:
        if not math.isfinite(radius) or not 0 < radius < d/2:
            raise ValueError("radius must be in (0,D/2)")
        k = torch.fft.fftfreq(d,device=volume.device,dtype=volume.real.dtype)*d
        z,y,x = torch.meshgrid(k,k,torch.arange(d//2+1,device=k.device,dtype=k.dtype),indexing="ij")
        density_spectrum = volume*(x*x+y*y+z*z <= radius*radius)
    rho = torch.fft.fftshift(torch.fft.irfftn(density_spectrum, s=(d,)*3))
    weight = rho.square()
    if support_radius is not None:
        axis = torch.arange(d,device=volume.device,dtype=rho.dtype)-d//2
        ball = axis[:,None,None].square()+axis[None,:,None].square()+axis[None,None,:].square() <= support_radius**2
        weight = weight*ball
    weight = (weight-threshold*weight.max()).clamp_min(0)
    angle = torch.arange(d, device=volume.device, dtype=rho.dtype)*(2*math.pi/d)
    axis = torch.polar(torch.ones_like(angle), angle)
    total = weight.sum().clamp_min(torch.finfo(rho.dtype).tiny)
    shifts,resultants = [],[]
    for dim in range(3):
        marginal = weight.sum(tuple(i for i in range(3) if i != dim))
        moment = (marginal*axis).sum()/total
        center = torch.angle(moment)*d/(2*math.pi)
        delta = torch.remainder(d//2-center+d/2, d)-d/2
        resultants.append(moment.abs())
        shifts.append(delta)
    translation = torch.stack(shifts).flip(0)
    # A circular mean of diffuse noise or antipodal lobes is not a molecular
    # location. Do not move the gauge until all three marginals are localized.
    translation = torch.where(torch.stack(resultants).min() > min_resultant,translation,0.)
    return volume*_translation_phase(volume, translation), translation


def _translation_phase(volume, translation_xyz):
    d = volume.shape[0]
    k = torch.fft.fftfreq(d, device=volume.device, dtype=volume.real.dtype)
    z,y,x = torch.meshgrid(k,k,torch.fft.rfftfreq(d,device=volume.device,dtype=k.dtype),indexing="ij")
    phase = -2*math.pi*(x*translation_xyz[0]+y*translation_xyz[1]+z*translation_xyz[2])
    return torch.polar(torch.ones_like(phase), phase)


@torch.no_grad()
def apply_spherical_support(volume, support_radius, soft_edge=6., negative_scale=None,
                            *, frequency_radius=None, zero_dc=True):
    """Subtract the outer-solvent median BEFORE clamping and spherical windowing.

    This operation is invariant to an arbitrary DC/solvent offset. Fourier
    truncation follows windowing; it can reintroduce real-space ringing, so
    exact compact support and exact band limitation are not claimed together.
    """
    d = volume.shape[0]
    if support_radius <= 0 or soft_edge < 0 or support_radius+soft_edge >= d/2:
        raise ValueError("support and soft edge must lie inside D/2")
    if negative_scale is not None and not 0 <= negative_scale <= 1:
        raise ValueError("negative_scale must be in [0,1]")
    axis = torch.arange(d,device=volume.device,dtype=volume.real.dtype)-d//2
    rr = (axis[:,None,None].square()+axis[None,:,None].square()+axis[None,None,:].square()).sqrt()
    rho = torch.fft.fftshift(torch.fft.irfftn(volume,s=(d,)*3))
    rho = rho-rho[rr>support_radius+soft_edge].median()
    if negative_scale is not None:
        rho = torch.where(rho>=0,rho,negative_scale*rho)
    window = ((.5+.5*torch.cos(math.pi*((rr-support_radius)/soft_edge).clamp(0,1)))
              if soft_edge else (rr<=support_radius).to(rho.dtype))
    window = torch.where(rr>=support_radius+soft_edge,0.,window)
    result = torch.fft.rfftn(torch.fft.ifftshift(rho*window))
    if frequency_radius is not None:
        k = torch.fft.fftfreq(d,device=volume.device,dtype=rho.dtype)*d
        z,y,x = torch.meshgrid(k,k,torch.arange(d//2+1,device=k.device,dtype=k.dtype),indexing="ij")
        result = result*(x*x+y*y+z*z <= frequency_radius**2)
    result = _hermitian(result)
    if zero_dc:
        result[0,0,0] = 0
    return result


def _radial_precision(precision, coordinates):
    radius = coordinates.to(dtype=precision.dtype).square().sum(-1).sqrt()
    lo = radius.floor().long().clamp_max(len(precision)-1)
    hi = (lo+1).clamp_max(len(precision)-1)
    return precision[lo]+(precision[hi]-precision[lo])*(radius-lo)


def _polar_radius_bucket(radius, final_radius):
    """Activate at most one new radial/angular geometry per eight shells."""
    if radius >= final_radius:
        return float(final_radius)
    return min(float(final_radius), 8*math.floor((float(radius)+4)/8)) if radius >= 8 else min(4., float(final_radius), float(radius))


def _unit_ctf(n, device):
    p = torch.zeros((n,9),dtype=torch.float32,device=device)
    p[:,3],p[:,6],p[:,8] = 1.,1.,-math.pi/2
    return p


def _beta(coords):
    # Remove DC consistently: it contains no pose information.
    return torch.where(coords.square().sum(-1) == 0,0.,2.).float()


def _dense(images, coords, D):
    out = torch.zeros((len(images),D,D//2+1),dtype=torch.complex64,device=images.device)
    out[:,coords[:,1]%D,coords[:,0]] = images
    return out


def _complete_disk(coords):
    radius = int(torch.sqrt(coords.float().square().sum(-1)).max().item()+1e-5)
    expected = fourier_coordinates(max(8,2*radius+4),radius,device=coords.device)
    complete = len(expected) == len(coords) and bool((coords.square().sum(-1) <= radius*radius).all())
    return complete,radius


def _default_bank_method(device, backend, pool, shifts):
    # Only reuse projections when several shifts share them. The existing
    # cached_v2 dispatcher still checks disk completeness and workspace limits.
    if (device.type == "cuda" and torch.version.hip and backend != "torch"
            and (pool is None or len(pool) == 1)
            and shifts is not None and shifts.ndim >= 2 and shifts.shape[-2] > 1
            and getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":")[0] == "gfx1201"):
        return "cached_v2"
    return "exhaustive"



@torch.no_grad()
def align_rotations_o3(estimated, reference, *, symmetry="C1", max_iterations=30):
    """Evaluation-only global O(3) alignment with optional object symmetry.

    Reflected aligned poses are Q@R@J, det(Q)=-1, J=diag(1,1,-1).
    J fixes every detector-plane k and restores proper poses. C1 solves both
    parities by exact constrained Procrustes. Symmetry uses alternating,
    multi-start Procrustes and is not globally certified. Never used in training.
    """
    e = torch.as_tensor(estimated)
    if e.device.type == "mps":
        # Procrustes is an FP64 evaluation metric, outside the training loop.
        return align_rotations_o3(e.cpu(), torch.as_tensor(reference).cpu(),
                                  symmetry=symmetry, max_iterations=max_iterations)
    r = torch.as_tensor(reference,device=e.device)
    if e.shape != r.shape or e.ndim != 3 or e.shape[1:] != (3,3) or not len(e):
        raise ValueError("estimated/reference require matching nonempty [N,3,3]")
    if not bool(torch.isfinite(e).all()) or not bool(torch.isfinite(r).all()):
        raise ValueError("rotations must be finite")
    dtype = e.dtype
    e,r = e.double(),r.double()
    I = torch.eye(3,device=e.device,dtype=torch.float64)
    if not torch.allclose(e.transpose(-1,-2)@e,I.expand_as(e),atol=1e-5,rtol=0) or not torch.allclose(r.transpose(-1,-2)@r,I.expand_as(r),atol=1e-5,rtol=0) or bool((torch.linalg.det(e.detach().cpu())<0).any()) or bool((torch.linalg.det(r.detach().cpu())<0).any()):
        raise ValueError("inputs must be proper rotation matrices")
    group = build_point_group(symmetry,device=e.device,dtype=torch.float64)
    best = None
    targets = group[None]@r[:,None]
    for reflected in (False,True):
        J = I.clone()
        if reflected:
            J[2,2] = -1
        a = e@J
        parity = -1. if reflected else 1.
        starts = [I]
        if len(group)>1:
            starts += [r[i]@a[i].T for i in torch.linspace(0,len(e)-1,min(8,len(e))).long().tolist()]
        for Q in starts:
            previous = None
            for _ in range(max_iterations):
                candidate = Q[None]@a
                index = (candidate[:,None]-targets).square().sum((-1,-2)).argmin(1)
                target = targets[torch.arange(len(e),device=e.device),index]
                covariance = (target@a.transpose(-1,-2)).sum(0)
                U,_,Vh = torch.linalg.svd(covariance.detach().cpu())
                correction = torch.eye(3,dtype=torch.float64)
                correction[2,2] = parity*torch.linalg.det(U@Vh)
                Q = (U@correction@Vh).to(e.device)
                if previous is not None and torch.equal(index,previous):
                    break
                previous = index
            candidate = Q[None]@a
            index = (candidate[:,None]-targets).square().sum((-1,-2)).argmin(1)
            aligned = group[index].transpose(-1,-2)@candidate
            mse = float((aligned-r).square().sum((-1,-2)).mean())
            if best is None or mse < best[0]:
                delta = aligned@r.transpose(-1,-2)
                cosine = ((delta.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)
                angles = torch.rad2deg(torch.acos(cosine))
                best = (mse,{"aligned_rotations":aligned.to(dtype),"transform":Q.to(dtype),
                    "reflected":reflected,"right_factor":J.to(dtype),"symmetry_indices":index,
                    "angular_errors_deg":angles,"mean_angular_error_deg":float(angles.mean()),
                    "median_angular_error_deg":float(angles.median()),"alignment_globally_certified":len(group)==1})
    return best[1]


__all__ = ["AbInitioConfig","AbInitioResult","run_ab_initio_reconstruction",
    "fourier_coordinates","super_fibonacci_so3","project_fourier","evaluate_ctf",
    "search_pose_bank","preconditioned_sgd_update","align_rotations_o3","refit_ab_initio_volume"]

# Descriptive public names used by integration and evaluation clients.
def build_uniform_so3_grid(n, *, device="cpu", dtype=torch.float32, symmetry="C1"):
    """Filter an n-node full SO(3) bank into a symmetry fundamental domain.

    n is the full-group budget; returned count is approximately n/|G|, not an
    exact cardinality guarantee. Unlike folding n nodes, filtering eliminates
    work outside the quotient domain. Too small a bank can yield no nodes.
    """
    rotations = super_fibonacci_so3(n,device=device,dtype=dtype)
    group = build_point_group(symmetry,device=device,dtype=dtype)
    if len(group)>1:
        rotations,_ = filter_so3_fundamental_domain(rotations,group)
    if not len(rotations):
        raise ValueError("SO(3) bank has no nodes in the symmetry domain; increase n_global_rotations")
    return rotations.contiguous()


align_global_o3_gauge = align_rotations_o3
__all__ += ["build_uniform_so3_grid", "align_global_o3_gauge"]

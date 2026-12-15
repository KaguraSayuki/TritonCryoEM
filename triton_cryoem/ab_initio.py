"""Reference-free stochastic Fourier reconstruction from seeded Gaussian noise.

The shared Super-Fibonacci bank is exhaustively scored before a top-B local
beam search. This is not continuous branch-and-bound and offers no convergence
or correct-basin guarantee. q=R@(kx,ky,0); volumes have [z,y,x] axes and shifts
are (row,column). Spectra use unshifted FFTs; real output maps are centered.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
import time
from typing import Callable

import torch

from .distributed import DevicePool, _native_call, _synchronize_inputs
from .symmetry import (build_point_group, fold_poses_to_asymmetric_unit, filter_so3_fundamental_domain,
    is_exact_cubic_lattice_group, symmetrize_halfspace_cubic_exact,
    symmetrize_volume_fourier)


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
            if any(torch.device(d).type not in ("cpu", "cuda") for d in self.devices):
                raise ValueError("devices supports CPU and CUDA/ROCm devices")
        for name in ("box_size", "iterations", "batch_size", "n_global_rotations",
                     "top_b", "global_search_interval", "rotation_chunk_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.box_size < 8 or self.box_size % 2:
            raise ValueError("box_size must be even and at least 8")
        if self.top_b > self.n_global_rotations:
            raise ValueError("top_b must not exceed n_global_rotations")
        if self.backend not in ("auto", "torch", "triton"):
            raise ValueError("backend must be auto, torch, or triton")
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
    if backend not in ("auto","torch","triton") or rotation_chunk_size < 1:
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
            return project_fourier(volume,R[indices],ordered_coords)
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
            slices = project_fourier(volume,r,c)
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
    slices = project_fourier(volume,selected_rotations.reshape(-1,3,3),coords)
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


def _hermitian(volume):
    D = volume.shape[0]
    j = (-torch.arange(D,device=volume.device))%D
    for col in (0,D//2):
        p = volume[:,:,col]
        volume[:,:,col] = 0.5*(p+p[j[:,None],j[None]].conj())
    return volume


def _backproject_torch(residual, C, rotations, coords, D):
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
    num = torch.zeros(D*D*H,dtype=residual.dtype,device=device)
    den = torch.zeros(D*D*H,dtype=C.dtype,device=device)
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
    pred = project_fourier(volume,R,c)
    residual = C*pred-y*_phase(c,S,d0)
    residual[:,c.square().sum(-1) == 0] = 0
    fw = torch.ones(len(c),device=y.device,dtype=y.real.dtype) if frequency_weights is None else frequency_weights
    if fw.shape != (len(c),) or not bool(torch.isfinite(fw).all()) or bool((fw < 0).any()):
        raise ValueError("frequency_weights must be finite nonnegative [K]")
    if use_triton:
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


def _symmetrize(v, group, radius):
    if len(group) == 1:
        return v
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
    if len(group) == 1 or is_exact_cubic_lattice_group(group):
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
    use_triton = volume.device.type == "cuda" and backend != "torch"
    C = torch.ones_like(y.real) if cp is None else evaluate_ctf(cp,c,d0)
    beta = _beta(c) if frequency_weights is None else _beta(c)*frequency_weights
    best_score = torch.full((n,),torch.inf,device=volume.device)
    best_R,best_S = base_R[:,0].clone(),base_S[:,0].clone()
    batch = torch.arange(n,device=volume.device)
    retained_score = torch.empty((n,0),device=volume.device)
    retained_R = torch.empty((n,0,3,3),device=volume.device)
    retained_S = torch.empty((n,0,2),device=volume.device)
    for b in range(beam):
        if use_triton:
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
        selected = scores.flatten(1).topk(min(posterior_keep,scores.shape[1]*scores.shape[2]),largest=False,dim=1)
        rsel,ssel = selected.indices//len(offsets),selected.indices%len(offsets)
        retained_score = torch.cat((retained_score,selected.values),1)
        retained_R = torch.cat((retained_R,base_R[:,b,None]@cone[rsel]),1)
        retained_S = torch.cat((retained_S,base_S[:,b,None]+offsets[ssel]),1)
        top = retained_score.topk(min(posterior_keep,retained_score.shape[1]),largest=False,dim=1).indices
        retained_score = retained_score.gather(1,top)
        retained_R = retained_R.gather(1,top[...,None,None].expand(-1,-1,3,3))
        retained_S = retained_S.gather(1,top[...,None].expand(-1,-1,2))
    non_dc = c.square().sum(-1)>0
    variance = y[:,non_dc].abs().square().mean(-1).clamp_min(1e-20)
    if frequency_weights is not None:
        variance = (y[:,non_dc].abs().square()*frequency_weights[non_dc]).mean(-1).clamp_min(1e-20)
    logits = -(retained_score-retained_score[:,0:1])/(2*temperature*variance[:,None])
    weights = torch.softmax(logits,dim=1)
    posterior = {"rotations":retained_R,"shifts":retained_S,"weights":weights,
        "entropy":-(weights*weights.clamp_min(1e-30).log()).sum(-1)}
    result = (best_R.contiguous(),best_S.contiguous(),best_score)
    return (*result,posterior) if return_posterior else result


@torch.no_grad()
def run_ab_initio_reconstruction(images, coords, ctf_params=None, config=None, *,
                                 particle_loader: Callable | None=None,
                                 n_particles: int | None=None, callback: Callable | None=None,
                                 pool: DevicePool | None=None, base_shifts=None,
                                 alignment_precision=None, resume_state=None,
                                 state_callback: Callable | None=None):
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
    """
    if not isinstance(config,AbInitioConfig):
        raise TypeError("config must be an AbInitioConfig")
    cfg = config
    if pool is None and cfg.devices is not None and len(cfg.devices) > 1:
        with DevicePool(cfg.devices) as owned_pool:
            return run_ab_initio_reconstruction(images,coords,ctf_params,config,
                particle_loader=particle_loader,n_particles=n_particles,callback=callback,pool=owned_pool,
                base_shifts=base_shifts,alignment_precision=alignment_precision,
                resume_state=resume_state,state_callback=state_callback)
    requested_device = cfg.devices[0] if cfg.devices is not None else cfg.device
    device = pool.leader if pool is not None else torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else requested_device)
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
    if alignment_precision is not None:
        alignment_precision = torch.as_tensor(alignment_precision,device=device,dtype=torch.float32)
        if (cfg.coarse_search_method != "polar_fft" or alignment_precision.ndim != 1
                or len(alignment_precision) < cfg.box_size//2+1
                or not bool(torch.isfinite(alignment_precision).all())
                or bool((alignment_precision < 0).any()) or not bool((alignment_precision > 0).any())):
            raise ValueError("alignment_precision requires polar_fft and finite nonnegative radial weights through Nyquist")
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
    data_scale = max(float(calibration.abs().square().double().mean().sqrt()),1e-20)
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
    group = build_point_group(cfg.symmetry,device=device)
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
            if alignment_precision is not None:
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
                post["shifts"][:,j].contiguous(),cfg.box_size,device.type == "cuda" and cfg.backend != "torch",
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
        "local_backend":"triton" if device.type == "cuda" and cfg.backend != "torch" else "torch",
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
    if backend not in ("auto","torch","triton"):
        raise ValueError("backend must be auto, torch, or triton")
    use_triton = device.type == "cuda" and backend != "torch"
    if backend == "triton" and not use_triton:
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
    scale = max(float(calibration[:,non_dc.to(calibration.device)].abs().square().double().mean().sqrt()),1e-20)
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
            gradient_sum = torch.zeros_like(volume,dtype=torch.complex128)
            normal_sum = torch.zeros_like(volume.real,dtype=torch.float64)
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
                gradient_sum.add_(grad.to(torch.complex128),alpha=len(indices))
                normal_sum.add_(normal.to(torch.float64),alpha=len(indices))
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
        updated,_ = preconditioned_sgd_update(volume.to(torch.complex128),gradient,normal,
            torch.zeros_like(gradient),learning_rate=1.0,momentum=0.0,floor=preconditioner_floor)
        volume = _hermitian((updated*support).to(torch.complex64))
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
        "backend":"triton_csr" if use_triton else "torch",
        "initial_data_objective":trajectory[0]["objective_before_update"],
        "final_data_objective":trajectory[-1]["objective_after_update"],
        "elapsed_seconds":time.perf_counter()-start_time}
    return AbInitioResult(volume,real,R,S,trajectory,diagnostics)


@torch.no_grad()
def align_rotations_o3(estimated, reference, *, symmetry="C1", max_iterations=30):
    """Evaluation-only global O(3) alignment with optional object symmetry.

    Reflected aligned poses are Q@R@J, det(Q)=-1, J=diag(1,1,-1).
    J fixes every detector-plane k and restores proper poses. C1 solves both
    parities by exact constrained Procrustes. Symmetry uses alternating,
    multi-start Procrustes and is not globally certified. Never used in training.
    """
    e = torch.as_tensor(estimated)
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

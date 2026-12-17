"""Polar-ring quadrature grid, half-spectrum interpolation, and Gumbel pose summary types."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch

from ._refinement_common import fp64_device
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


class PolarRingGrid:
    """Gauss--Legendre radial area quadrature and uniform full-circle angles.

    ``bandlimit=L`` is an explicit template angular projection, not an inferred
    physical resolution. Default L=ceil(pi*radius) is a heuristic; inspect the
    scorer's discarded-template norm. Nphi is even and >=4L+2, so squaring the
    projected template has no angular wraparound. The input CTF/particle/shift
    product may require a finer grid; this condition alone does not certify it.
    ``box_size`` sets physical frequency/shift units, independently of the size
    of a staged reference volume. No extra Hermitian factor of two is needed.
    """

    def __init__(self, box_size, bandlimit=None, n_phi=None, n_rings=None,
                 radius=None, *, device="cpu", dtype=torch.float32):
        if isinstance(box_size, bool) or int(box_size) != box_size or box_size < 4:
            raise ValueError("box_size must be an integer >=4")
        self.box_size = int(box_size)
        self.radius = float(box_size / 2 - 2 if radius is None else radius)
        if not math.isfinite(self.radius) or not 0 < self.radius < box_size / 2:
            raise ValueError("radius must be finite in (0,box_size/2)")
        bandlimit = math.ceil(math.pi*self.radius) if bandlimit is None else bandlimit
        if isinstance(bandlimit, bool) or int(bandlimit) != bandlimit or bandlimit < 0:
            raise ValueError("bandlimit must be a nonnegative integer")
        self.bandlimit = int(bandlimit)
        minimum = max(2, 4*self.bandlimit+2)
        n_phi = 1 << (minimum-1).bit_length() if n_phi is None else n_phi
        if isinstance(n_phi, bool) or int(n_phi) != n_phi or n_phi < minimum or n_phi % 2:
            raise ValueError("n_phi must be even and >=4*bandlimit+2")
        self.n_phi = int(n_phi)
        n_rings = max(1, math.ceil(2*self.radius)) if n_rings is None else n_rings
        if isinstance(n_rings, bool) or int(n_rings) != n_rings or n_rings < 1:
            raise ValueError("n_rings must be a positive integer")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be float32 or float64")
        self.n_rings = int(n_rings)
        nodes, weights = np.polynomial.legendre.leggauss(self.n_rings)
        self.radii = torch.as_tensor((nodes+1)*self.radius/2, device=device, dtype=dtype)
        self.radial_weights = torch.as_tensor(weights*self.radius/2, device=device, dtype=dtype)*self.radii
        self.angles = torch.arange(self.n_phi, device=device, dtype=dtype)*(2*math.pi/self.n_phi)
        self.coords = torch.stack((self.radii[:,None]*self.angles.cos(),
                                   self.radii[:,None]*self.angles.sin()), -1)
        self.quadrature_weights = self.radial_weights[:,None].expand(-1,self.n_phi)*(2*math.pi/self.n_phi)

    def fibonacci_frames(self, n_views):
        """Proper local frames with Fibonacci S² normals (no global section claim)."""
        if isinstance(n_views, bool) or int(n_views) != n_views or n_views < 1:
            raise ValueError("n_views must be a positive integer")
        i = torch.arange(n_views, device=self.coords.device, dtype=self.coords.dtype)+0.5
        z = 1-2*i/n_views
        theta = i*(math.pi*(3-math.sqrt(5)))
        v = torch.stack(((1-z*z).sqrt()*theta.cos(),(1-z*z).sqrt()*theta.sin(),z),-1)
        helper = torch.zeros_like(v)
        helper[:,2] = 1
        helper[v[:,2].abs()>0.9] = helper.new_tensor([0,1,0])
        x = torch.linalg.cross(helper,v)
        x = x/torch.linalg.vector_norm(x,dim=-1,keepdim=True)
        y = torch.linalg.cross(v,x)
        return torch.stack((x,y,v),-1)

    def rotations(self, base_rotations):
        """Return [V,Nphi,3,3] poses R_v Rz(alpha); positive alpha is explicit."""
        a = self.angles
        rz = torch.zeros((len(a),3,3),device=a.device,dtype=a.dtype)
        rz[:,0,0],rz[:,0,1] = a.cos(),-a.sin()
        rz[:,1,0],rz[:,1,1],rz[:,2,2] = a.sin(),a.cos(),1
        return base_rotations[:,None]@rz[None]


def _oversampled_half(spectrum, ndim, oversample):
    """Real-space centered zero-padding, preserving Fourier values at old nodes."""
    _validate_half(spectrum,ndim,oversample)
    return _pad_half(spectrum,ndim,oversample)


def _validate_half(spectrum, ndim, oversample):
    if isinstance(oversample,bool) or int(oversample) != oversample or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    d = spectrum.shape[-2]
    if spectrum.shape[-ndim:] != (d,)*(ndim-1)+(d//2+1,) or not spectrum.is_complex():
        raise ValueError("expected a square/cubic complex rFFT half-spectrum")
    if not bool(torch.isfinite(spectrum).all()):
        raise ValueError("spectra must be finite")


def _pad_half(spectrum, ndim, oversample):
    d = spectrum.shape[-2]
    if oversample == 1:
        return spectrum
    axes = tuple(range(-ndim,0))
    real = torch.fft.fftshift(torch.fft.irfftn(spectrum,s=(d,)*ndim,dim=axes),dim=axes)
    new_d = d*int(oversample)
    # Align the sample with signed coordinate zero, including odd box sizes.
    left = new_d//2-d//2
    real = F.pad(real, (left,new_d-d-left)*ndim)
    return torch.fft.rfftn(torch.fft.ifftshift(real,dim=axes),dim=axes)


def _interpolation_weights(t, cubic):
    if not cubic:
        return (1-t,t)
    return (-0.5*t+t*t-0.5*t*t*t, 1-2.5*t*t+1.5*t*t*t,
            0.5*t+2*t*t-1.5*t*t*t, -0.5*t*t+0.5*t*t*t)


def _gather_half(spectrum, points, ndim, interpolation="cubic", chunk_size=65536):
    """Periodic Catmull--Rom/linear gather; each stencil node honors Friedel.

    CPU is the same arithmetic interpolation contract as GPU, not an exact
    nonuniform DFT. It can be independently checked against direct DFT samples.
    """
    if interpolation not in ("linear","cubic"):
        raise ValueError("interpolation must be linear or cubic")
    fused = _gather_half_triton(spectrum,points,ndim,interpolation,chunk_size)
    if fused is not None:
        return fused
    d = spectrum.shape[-2]
    prefix = spectrum.shape[:-ndim]
    flat = spectrum.reshape(-1,math.prod(spectrum.shape[-ndim:]))
    points_shape = points.shape[:-1]
    pts = points.reshape(-1,ndim)
    result = []
    cubic = interpolation == "cubic"
    offsets = (-1,0,1,2) if cubic else (0,1)
    strides = [1,d//2+1] + ([d*(d//2+1)] if ndim == 3 else [])
    for start in range(0,len(pts),chunk_size):
        p = pts[start:start+chunk_size]
        base = p.floor().long()
        frac = p-base
        weights = [_interpolation_weights(frac[:,axis],cubic) for axis in range(ndim)]
        out = torch.zeros((flat.shape[0],len(p)),device=spectrum.device,dtype=spectrum.dtype)
        for corner in itertools.product(range(len(offsets)),repeat=ndim):
            idx = [base[:,axis]+offsets[corner[axis]] for axis in range(ndim)]
            flip = idx[0].remainder(d) > d//2
            idx = [torch.where(flip,-v,v).remainder(d) for v in idx]
            index = sum(v*stride for v,stride in zip(idx,strides))
            value = flat[:,index]
            value = torch.where(flip[None],value.conj(),value)
            weight = math.prod(weights[axis][corner[axis]] for axis in range(ndim))
            out = out+value*weight
        result.append(out)
    return torch.cat(result,-1).reshape(prefix+points_shape)


def _resample_particles(spectra, grid, oversample=2, interpolation="cubic"):
    if spectra.ndim != 3:
        raise ValueError("particles must have shape [N,D,D//2+1]")
    if grid.radius >= spectra.shape[1]/2:
        raise ValueError("ring radius must be below particle Nyquist")
    fine = _oversampled_half(spectra,2,oversample)
    return _gather_half(fine,grid.coords*oversample,2,interpolation)


def _shift_fft_batch(d, oversample):
    # Bound padded workspace to at most 256 boxes of 256**2 pixels.
    return min(256,max(1,(256*256**2)//(d*int(oversample))**2))


def _resample_shifted_particles(spectra, shifts, grid, oversample=2, interpolation="cubic"):
    """Sample [N,Q,Nr,A] after Cartesian correction in (row,col) detector pixels.

    Pixels use grid.box_size; differing source sizes retain that normalization.
    Signed row Nyquist and positive half-spectrum column Nyquist follow torch FFT.
    """
    if spectra.ndim != 3:
        raise ValueError("particles must have shape [N,D,D//2+1]")
    if spectra.device != grid.coords.device:
        raise ValueError("particles must be on grid device")
    if grid.radius >= spectra.shape[1]/2:
        raise ValueError("ring radius must be below particle Nyquist")
    _validate_half(spectra,2,oversample)
    wide = fp64_device(spectra.device)
    if isinstance(shifts, torch.Tensor) and shifts.device.type == "mps":
        shifts = shifts.cpu()
    shifts = torch.as_tensor(shifts, device=wide, dtype=torch.float64)
    if (shifts.ndim not in (2,3) or shifts.shape[-1] != 2
            or not shifts.shape[-2] or not bool(torch.isfinite(shifts).all())):
        raise ValueError("shifts must be finite nonempty [Q,2] or [N,Q,2]")
    n, d, _ = spectra.shape
    if shifts.ndim == 3 and shifts.shape[0] != n:
        raise ValueError("per-particle shifts require N rows")
    q = shifts.shape[-2]
    result = spectra.new_empty((n*q,grid.n_rings,grid.n_phi))
    batch = _shift_fft_batch(d,oversample)
    points = grid.coords*oversample
    scale = 2*math.pi*d/grid.box_size
    rows = torch.fft.fftfreq(d,device=wide,dtype=torch.float64)*scale
    cols = torch.fft.rfftfreq(d,device=wide,dtype=torch.float64)*scale
    if oversample > 1 and d % 2 == 0:
        reverse = (-torch.arange(d, device=spectra.device)) % d
    for lo in range(0,n*q,batch):
        hi = min(lo+batch,n*q)
        indices = torch.arange(lo,hi,device=wide)
        ni, qi = indices//q, indices%q
        s = shifts[qi] if shifts.ndim == 2 else shifts[ni,qi]
        row_arg = s[:,0,None]*rows
        col_arg = s[:,1,None]*cols
        row_phase = torch.polar(torch.ones_like(row_arg),row_arg).to(spectra.dtype)
        col_phase = torch.polar(torch.ones_like(col_arg),col_arg).to(spectra.dtype)
        shifted = (spectra[ni.to(spectra.device)] * row_phase.to(spectra.device)[:, :, None]
                   * col_phase.to(spectra.device)[:, None, :])
        if oversample > 1 and d % 2 == 0:
            # A fractional ramp can break conjugate symmetry on the two
            # self-paired rFFT columns. Project them before the real inverse,
            # preserving the real part of a full complex inverse on any backend.
            edges = shifted[..., ::d//2]
            edges.copy_(0.5 * (edges + edges.index_select(-2, reverse).conj()))
        fine = _pad_half(shifted,2,oversample)
        result[lo:hi] = _gather_half(fine,points,2,interpolation)
    return result.reshape(n,q,grid.n_rings,grid.n_phi)


def _resample_volume(volume, frames, grid, oversample=2, interpolation="cubic"):
    if volume.ndim != 3 or grid.radius >= volume.shape[0]/2:
        raise ValueError("expected cubic half-volume with ring radius below Nyquist")
    fine = _oversampled_half(volume,3,oversample)
    k = grid.coords.reshape(-1,2)
    points = frames[:,None,:,0]*k[None,:,0,None]+frames[:,None,:,1]*k[None,:,1,None]
    return _gather_half(fine,points*oversample,3,interpolation).reshape(len(frames),grid.n_rings,grid.n_phi)


def _complex_harmonic_mm(a, b, matrix_dtype):
    """a [H,N,R], b [H,R,V]; one scaled real GEMM for reduced precision.

    Realification computes [Re(A B), Im(A B)] in one vendor batched GEMM.
    It also shares the scaling/casting work across the four real products.
    """
    if matrix_dtype in (torch.float16, torch.bfloat16):
        from ._polar_kernels import _packed_complex_half_mm, _scaled_mm
        if a.device.type == "cuda" and triton is not None and a.dtype == b.dtype == torch.complex64:
            return _packed_complex_half_mm(a,b,matrix_dtype)
        aa = torch.cat((a.real, a.imag), dim=-1)
        bb = torch.cat((torch.cat((b.real, b.imag), dim=-1),
                        torch.cat((-b.imag, b.real), dim=-1)), dim=-2)
        product = _scaled_mm(aa, bb, matrix_dtype=matrix_dtype)
        real, imag = product.split(b.shape[-1], dim=-1)
        return torch.complex(real, imag)
    dtype = torch.complex128 if matrix_dtype == torch.float64 else torch.complex64
    return torch.bmm(a.to(dtype),b.to(dtype))


@dataclass(frozen=True)
class _PreparedPolarObservations:
    """Owned snapshot of active input harmonics; never a pose-score cache."""
    grid_ref: object
    grid_signature: tuple
    matrix_dtype: torch.dtype
    input_dtype: torch.dtype
    device: torch.device
    particles: int
    shifts: int
    shift_chunk_size: int
    energy_harmonics: object
    cross_harmonics: tuple

    @property
    def retained_bytes(self):
        banks = [self.energy_harmonics]+[row[2] for row in self.cross_harmonics]
        tensors = [x for bank in banks if bank is not None for x in bank.values()
                   if isinstance(x,torch.Tensor)]
        return sum({x.untyped_storage().data_ptr():x.untyped_storage().nbytes()
                    for x in tensors}.values())


def gumbel_ht_weights(log_prob, threshold):
    """FP64 priority-sampling weights for a normalized Gumbel threshold.

    ``threshold`` is the (K+1)-th largest ``log_prob + Gumbel`` value,
    not the threshold of unnormalized log likelihoods. The small-z form
    avoids the otherwise unavoidable 0/0 for extremely unlikely poses.
    These weights are unbiased; their self-normalized version is not.
    """
    lp = torch.as_tensor(log_prob).double()
    kappa = torch.as_tensor(threshold, device=lp.device, dtype=torch.float64)
    if kappa.ndim == lp.ndim-1:
        kappa = kappa.unsqueeze(-1)
    x = lp-kappa
    z = torch.exp(x.clamp(max=50.))
    small = x < math.log(1e-6)
    # Evaluate both branches safely because torch.where is not lazy.
    ratio = -torch.expm1(-z)/z.clamp_min(torch.finfo(torch.float64).tiny)
    log_ratio = torch.log(ratio.clamp_min(torch.finfo(torch.float64).tiny))
    log_weight = torch.where(small, kappa+torch.log1p(.5*z+z*z/12.), lp-x-log_ratio)
    # For z >> 1 inclusion is certain; avoid cancellation of large x.
    log_weight = torch.where(x > 20.,lp,log_weight)
    return torch.exp(log_weight)


@dataclass(frozen=True)
class GumbelPoseSummary:
    """Without-replacement posterior sample with a deterministic partition.

    Scores are unperturbed log weights. ``threshold`` is normalized by LSE;
    ``perturbed_scores`` retains the raw likelihood scale. HT estimates are
    unbiased under ideal continuous Gumbels, up to floating-point arithmetic
    and the finite Philox uniform grid used by the implementation.
    """
    top_scores: torch.Tensor
    top_indices: torch.Tensor
    lse: torch.Tensor
    perturbed_scores: torch.Tensor
    threshold: torch.Tensor
    ht_weights: torch.Tensor
    normalized_weights: torch.Tensor

    @property
    def topk_weights(self):
        return self.normalized_weights

    @property
    def global_lse(self):
        return self.lse

    @property
    def captured_mass(self):
        return torch.exp(self.top_scores.logsumexp(-1)-self.lse).clamp(0,1)

    def to(self, device):
        return GumbelPoseSummary(*(getattr(self,name).to(device) for name in
            ("top_scores","top_indices","lse","perturbed_scores","threshold",
             "ht_weights","normalized_weights")))


def _philox_gumbel(seed, offsets):
    """Portable replay of Triton's Philox4x32-10, keyed by 64-bit offsets."""
    offsets = offsets.to(torch.int64)
    mask = 0xffffffff
    c0,c1 = offsets & mask,(offsets >> 32) & mask
    c2,c3 = torch.zeros_like(c0),torch.zeros_like(c0)
    k0,k1 = seed & mask,(seed >> 32) & mask
    for _ in range(10):
        p0,p2 = c0*0xD2511F53,c2*0xCD9E8D57
        c0,c1,c2,c3 = (((p2 >> 32) & mask)^c1^k0,p2 & mask,
                       ((p0 >> 32) & mask)^c3^k1,p0 & mask)
        k0,k1 = (k0+0x9E3779B9)&mask,(k1+0xBB67AE85)&mask
    # A 52-bit midpoint uniform is strictly inside (0,1) even in FP64.
    # Clipping FP32 tl.rand to 1-1e-7 would create many tied maxima on
    # large pose grids and systematically favor the smallest pose IDs.
    bits = c0*1048576+(c1 >> 12)
    # Work with the nearest endpoint distance. FP32 retains relative precision
    # even at the 52-bit upper tail; forming float32 u itself would round to 1.
    tail = (torch.minimum(bits, (2**52-1)-bits).float()+.5)*2.**-52
    exponential = torch.where(bits < 2**51, -torch.log(tail), -torch.log1p(-tail))
    return -torch.log(exponential)




if triton is not None:
    @triton.jit
    def _polar_interp_weight(t, CORNER: tl.constexpr, CUBIC: tl.constexpr):
        if CUBIC:
            if CORNER == 0:
                return -0.5*t + t*t - 0.5*t*t*t
            elif CORNER == 1:
                return 1.0 - 2.5*t*t + 1.5*t*t*t
            elif CORNER == 2:
                return 0.5*t + 2.0*t*t - 1.5*t*t*t
            else:
                return -0.5*t*t + 0.5*t*t*t
        else:
            if CORNER == 0:
                return 1.0-t
            else:
                return t

    @triton.jit
    def _polar_modulo(index, D: tl.constexpr):
        return ((index % D) + D) % D

    @triton.jit
    def _polar_half_gather_kernel(S, P, O, D: tl.constexpr, H: tl.constexpr,
                                  K: tl.constexpr, NDIM: tl.constexpr,
                                  CUBIC: tl.constexpr, BLOCK: tl.constexpr):
        j = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
        batch = tl.program_id(1)
        mask = j < K
        x = tl.load(P+j*NDIM, mask, other=0)
        y = tl.load(P+j*NDIM+1, mask, other=0)
        ix, iy = tl.floor(x).to(tl.int32), tl.floor(y).to(tl.int32)
        tx, ty = x-ix, y-iy
        if NDIM == 3:
            z = tl.load(P+j*NDIM+2, mask, other=0)
            iz = tl.floor(z).to(tl.int32)
            tz = z-iz
            volume_stride: tl.constexpr = D*D*H
        else:
            volume_stride: tl.constexpr = D*H
        if CUBIC:
            WIDTH: tl.constexpr = 4
            OFFSET: tl.constexpr = -1
        else:
            WIDTH: tl.constexpr = 2
            OFFSET: tl.constexpr = 0
        re = tl.full((BLOCK,), 0.0, tl.float32)
        im = tl.full((BLOCK,), 0.0, tl.float32)
        for ex in tl.static_range(WIDTH):
            xx = ix+ex+OFFSET
            flip = _polar_modulo(xx, D) > D//2
            xx = _polar_modulo(tl.where(flip, -xx, xx), D)
            wx = _polar_interp_weight(tx, ex, CUBIC)
            for ey in tl.static_range(WIDTH):
                yy = iy+ey+OFFSET
                yy = _polar_modulo(tl.where(flip, -yy, yy), D)
                wy = _polar_interp_weight(ty, ey, CUBIC)
                if NDIM == 3:
                    for ez in tl.static_range(WIDTH):
                        zz = iz+ez+OFFSET
                        zz = _polar_modulo(tl.where(flip, -zz, zz), D)
                        wz = _polar_interp_weight(tz, ez, CUBIC)
                        offset = batch*volume_stride + xx + H*yy + D*H*zz
                        vr = tl.load(S+2*offset, mask, other=0)
                        vi = tl.load(S+2*offset+1, mask, other=0)
                        vi = tl.where(flip, -vi, vi)
                        w = wx*wy*wz
                        re = re+vr*w
                        im = im+vi*w
                else:
                    offset = batch*volume_stride + xx + H*yy
                    vr = tl.load(S+2*offset, mask, other=0)
                    vi = tl.load(S+2*offset+1, mask, other=0)
                    vi = tl.where(flip, -vi, vi)
                    w = wx*wy
                    re = re+vr*w
                    im = im+vi*w
        out = batch*K+j
        tl.store(O+2*out, re, mask)
        tl.store(O+2*out+1, im, mask)


def _gather_half_triton(spectrum, points, ndim, interpolation="cubic", chunk_size=65536):
    """Fused periodic half-spectrum gather; return None for unsupported inputs.

    Matches the Torch stencil-node Friedel convention, including corners
    crossing kx=0 or the Nyquist seam.  Leading spectrum batches share points.
    Complex64/float32 on CUDA, ROCm or XPU uses one launch for all 16/64 cubic
    corners.  FP64 and CPU continue through the reference implementation.
    ``chunk_size`` is accepted for the common dispatch interface; the fused
    launch does not materialize intermediate stencil arrays and needs no
    point chunks.  FMA fusion is disabled to match the reference arithmetic.
    """
    if (triton is None or spectrum.device.type not in ("cuda", "xpu") or points.device != spectrum.device
            or spectrum.dtype != torch.complex64 or points.dtype != torch.float32
            or ndim not in (2, 3)):
        return None
    if interpolation not in ("linear", "cubic"):
        raise ValueError("interpolation must be linear or cubic")
    d = spectrum.shape[-2]
    if spectrum.shape[-ndim:] != (d,)*(ndim-1)+(d//2+1,) or points.shape[-1] != ndim:
        raise ValueError("invalid half-spectrum or point shape")
    prefix = spectrum.shape[:-ndim]
    point_shape = points.shape[:-1]
    s = spectrum.contiguous()
    p = points.reshape(-1, ndim).contiguous()
    batches = math.prod(prefix)
    out = torch.empty((batches, len(p)), dtype=torch.complex64, device=s.device)
    if len(p) and batches:
        _polar_half_gather_kernel[(triton.cdiv(len(p), 128), batches)](
            torch.view_as_real(s), p, torch.view_as_real(out),
            d, d//2+1, len(p), ndim, interpolation == "cubic", 128,
            num_warps=4, enable_fp_fusion=False)
    return out.reshape(prefix+point_shape)


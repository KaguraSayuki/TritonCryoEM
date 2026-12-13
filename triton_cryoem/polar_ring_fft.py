"""Centered Fourier scorers with explicit discrete-model error contracts.

Rotations map detector coordinates by ``q = R @ (kx, ky, 0)``; shifts are
``(row, column)`` pixels. Spectra are unshifted rFFTs of origin-centered real
arrays. A ring score is an area-quadrature likelihood, not an identity with an
integer Cartesian sum. Angular exactness applies to the explicitly projected
bandlimited template. Interpolation, quadrature, and input-product sampling
errors are separate from FTK truncation and matrix arithmetic errors.
"""
from __future__ import annotations

import itertools
import math
import weakref
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as libdevice
except ImportError:  # CPU-only installations remain usable.
    triton = None


__all__ = ["PolarRingGrid", "PolarRingScorer", "PolarTranslationFTK",
           "score_so3_polar_ring_fft", "score_so3_polar_online_lse", "score_shared_rotations_fp16_gemm",
           "subspace_gaussian_prune", "anytime_confidence_sequence_prune"]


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
    if isinstance(oversample,bool) or int(oversample) != oversample or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    d = spectrum.shape[-2]
    if spectrum.shape[-ndim:] != (d,)*(ndim-1)+(d//2+1,) or not spectrum.is_complex():
        raise ValueError("expected a square/cubic complex rFFT half-spectrum")
    if not bool(torch.isfinite(spectrum).all()):
        raise ValueError("spectra must be finite")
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


class PolarRingScorer:
    """Cache one S² slice bank and correlate both astigmatic likelihood terms.

    One complex FFT folds positive/negative modes into the real/imaginary
    component selected by each template harmonic's Friedel parity. Energy is formed after the explicit
    |j|<=L projection, in FP32 or FP64. Correlation uses G(phi+alpha), consistent
    with R_v Rz(alpha). Energy is evaluated once and reused for all shifts/FTK
    modes. Cost is O(N Q V Nr Nphi), O(L^4) per particle/shift for V~L², Nr~L.
    """

    def __init__(self, volume, base_rotations=None, grid=None, *, n_views=32,
                 oversample=2, interpolation="cubic", matrix_dtype=None,
                 active_radius: float | None = None,
                 active_bandlimit: int | None = None,
                 use_fused_builder: bool = True, oversampled_volume=None):
        if grid is None:
            grid = PolarRingGrid(volume.shape[0],device=volume.device,dtype=volume.real.dtype)
        if grid.coords.device != volume.device or grid.coords.dtype != volume.real.dtype:
            raise ValueError("grid must share the volume device and real dtype")
        from .polar_template_builder import active_polar_grid
        self._source_n_rings = grid.n_rings
        grid = active_polar_grid(grid,active_radius,active_bandlimit)
        self.nr_active = grid.n_rings
        matrix_dtype = volume.real.dtype if matrix_dtype is None else matrix_dtype
        if matrix_dtype not in (torch.float32,torch.float64,torch.float16,torch.bfloat16):
            raise ValueError("matrix_dtype must be float16, bfloat16, float32, or float64")
        self.grid,self.oversample,self.interpolation,self.matrix_dtype = grid,oversample,interpolation,matrix_dtype
        frames = grid.fibonacci_frames(n_views) if base_rotations is None else torch.as_tensor(base_rotations,device=volume.device,dtype=volume.real.dtype)
        if frames.ndim != 3 or frames.shape[1:] != (3,3) or not len(frames) or not bool(torch.isfinite(frames).all()):
            raise ValueError("base_rotations must be finite nonempty [V,3,3]")
        eye = torch.eye(3,device=frames.device,dtype=frames.dtype)
        if not torch.allclose(frames@frames.transpose(-1,-2),eye.expand_as(frames),atol=2e-5,rtol=2e-5) or not bool((torch.linalg.det(frames)>0).all()):
            raise ValueError("base_rotations must be proper orthogonal frames")
        self.base_rotations = frames
        self.use_fused_builder = bool(use_fused_builder and volume.is_cuda
            and triton is not None and volume.dtype == torch.complex64
            and matrix_dtype in (torch.float16,torch.bfloat16,torch.float32))
        if self.use_fused_builder:
            from .polar_template_builder import build_polar_template_bank
            bank = build_polar_template_bank(volume,frames,grid,oversample=oversample,
                interpolation=interpolation,matrix_dtype=matrix_dtype,
                oversampled_volume=oversampled_volume)
            self._cross_bank,self._energy_bank = bank.cross_bank,bank.energy_bank
            self.template_truncation_norm = bank.template_truncation_norm
            if matrix_dtype != torch.float16:
                self._g,self._h_even = bank.g,bank.h_even
            self._prepare_synthesis_basis()
            return
        # Stage the reference once, then bound the cubic interpolation workspace
        # independently of V. A full V=4096 coordinate array exceeds a GB.
        if oversampled_volume is None:
            fine = _oversampled_half(volume,3,oversample)
        else:
            fine = oversampled_volume
            nd = volume.shape[0]*oversample
            if (fine.shape != (nd,nd,nd//2+1) or fine.dtype != volume.dtype
                    or fine.device != volume.device or not bool(torch.isfinite(fine).all())):
                raise ValueError("oversampled_volume must match the volume and oversample")
        k = grid.coords.reshape(-1,2)
        gs, hs, errors = [], [], []
        hcross = grid.bandlimit+1
        henergy = min(2*grid.bandlimit,grid.n_phi//2)+1
        harmonic = torch.fft.fftfreq(grid.n_phi,device=volume.device)*grid.n_phi
        parity = torch.arange(hcross,device=volume.device).remainder(2).bool()
        for lo in range(0,len(frames),64):
            f = frames[lo:lo+64]
            points = f[:,None,:,0]*k[None,:,0,None]+f[:,None,:,1]*k[None,:,1,None]
            raw = _gather_half(fine,points*oversample,3,interpolation).reshape(len(f),grid.n_rings,grid.n_phi)
            # A real reference obeys G(phi+pi)=conj(G(phi)). Repair only the
            # interpolation/trigonometric roundoff in that exact identity.
            half = .5*(raw[...,:grid.n_phi//2]+raw[...,grid.n_phi//2:].conj())
            symmetric = torch.cat((half,half.conj()),-1)
            spectrum = torch.fft.fft(symmetric,dim=-1)
            spectrum[...,harmonic.abs()>grid.bandlimit] = 0
            rings = torch.fft.ifft(spectrum,dim=-1)
            gr = torch.fft.rfft(rings.real,dim=-1)[...,:hcross]
            gi = torch.fft.rfft(rings.imag,dim=-1)[...,:hcross]
            # Real ring components have only even harmonics, imaginary ring
            # components only odd ones. Store one complex bank, not four copies.
            gs.append(torch.where(parity,gi,gr).permute(2,1,0).contiguous())
            # Squared magnitude is pi-periodic, so odd energy harmonics vanish.
            hs.append(torch.fft.rfft(rings.abs().square(),dim=-1)[...,:henergy:2].permute(2,1,0).contiguous())
            errors.append(((raw-rings).abs().square()*grid.quadrature_weights).sum((-1,-2)).sqrt())
        self._g = torch.cat(gs,-1)
        self._h_even = torch.cat(hs,-1)
        self.template_truncation_norm = torch.cat(errors)
        # Packing no longer needs the chunk copies or oversampled reference.
        # Release them before allocating scaled banks on 8 GiB devices.
        del gs, hs, errors, fine
        self._prepare_harmonic_caches()

    def __getattr__(self, name):
        # Compact FP16 models retain only the operands actually used by GEMM.
        # Preserve private diagnostic access without caching a second bank.
        bank_name = {"_g":"_cross_bank", "_h_even":"_energy_bank"}.get(name)
        bank = self.__dict__.get(bank_name) if bank_name is not None else None
        if bank is not None and bank.get("compact",False):
            packed = bank["packed"]
            components = packed.float().reshape(packed.shape[0],bank["rings"],bank["views"],2)
            if packed.dtype in (torch.float16,torch.bfloat16):
                components.mul_(bank["scale"][:,None,:,None])
            return torch.view_as_complex(components)
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    @property
    def template_rings(self):
        """Reconstruct diagnostic rings from the retained, possibly FP16 bank."""
        source = self._g
        h = torch.arange(source.shape[0],device=source.device)
        g = source.permute(2,1,0)
        real = torch.fft.irfft(torch.where(h.remainder(2)==0,g,0),n=self.grid.n_phi)
        imag = torch.fft.irfft(torch.where(h.remainder(2)==1,g,0),n=self.grid.n_phi)
        return torch.complex(real,imag)

    @property
    def _h(self):
        """Diagnostic logical energy spectrum, including identically zero odds."""
        source = self._h_even
        h = source.new_zeros((min(2*self.grid.bandlimit,self.grid.n_phi//2)+1,)
                            +source.shape[1:])
        h[::2] = source
        return h

    def _prepare_harmonic_caches(self):
        """Pack static RHS banks once; also used after casting a prepared model."""
        reuse_compact = (self.matrix_dtype == torch.float16
            and "_g" not in self.__dict__ and "_h_even" not in self.__dict__
            and self.__dict__.get("_cross_bank",{}).get("compact",False)
            and self._cross_bank["packed"].dtype == torch.float16
            and self._energy_bank["packed"].dtype == torch.float16)
        if not reuse_compact:
            source_g,source_h = self._g,self._h_even
            self._cross_bank = _prepare_static_harmonics(source_g,self.matrix_dtype)
            self._energy_bank = _prepare_static_harmonics(source_h,self.matrix_dtype)
            if self.matrix_dtype == torch.float16 and self._cross_bank.get("compact",False):
                self.__dict__.pop("_g",None)
                self.__dict__.pop("_h_even",None)
            else:
                # Repacking a compact model at another precision restores source
                # access; FP32 compact operands alias these complex64 storages.
                self._g,self._h_even = source_g,source_h
        self._prepare_synthesis_basis()

    def _prepare_synthesis_basis(self):
        """Initialize angular synthesis without repacking an already built bank."""
        length = 1+2*self.grid.bandlimit
        phase = (torch.arange(self.grid.bandlimit+1,device=self.grid.coords.device,dtype=torch.float64)[:,None]
                 *torch.arange(self.grid.n_phi,device=self.grid.coords.device,dtype=torch.float64)[None]
                 *(2*math.pi/self.grid.n_phi))
        self._synthesis_basis = torch.cat((torch.ones_like(phase[:1]),
            2*phase[1:].cos(),-2*phase[1:].sin()),0).float().contiguous()
        assert self._synthesis_basis.shape[0] == length

    @property
    def harmonic_bank_bytes(self):
        """Bytes in the prepacked radial contraction operands and scales."""
        return sum(x.numel()*x.element_size() for bank in
                   (self._cross_bank,self._energy_bank) for x in bank.values()
                   if isinstance(x,torch.Tensor))

    @property
    def scorer_resident_bytes(self):
        """Unique tensor storage retained by this prepared scorer."""
        tensors = [x for x in vars(self).values() if isinstance(x,torch.Tensor)]
        tensors += [x for x in vars(self.grid).values() if isinstance(x,torch.Tensor)]
        tensors += [x for bank in (self._cross_bank,self._energy_bank)
                    for x in bank.values() if isinstance(x,torch.Tensor)]
        storage = {x.untyped_storage().data_ptr():x.untyped_storage().nbytes() for x in tensors}
        return sum(storage.values())

    def _cross_harmonics(self, rings):
        """Fold one complex FFT into the active template parity harmonics."""
        g = self.grid
        h = torch.arange(g.bandlimit+1,device=rings.device)
        f = torch.fft.fft(rings,dim=-1)
        pos, neg = f[...,h],f[...,(-h).remainder(g.n_phi)].conj()
        # Folding the positive/negative modes yields FFT(Re y), FFT(Im y).
        a = torch.where(h.remainder(2)==0,.5*(pos+neg),-.5j*(pos-neg))
        a = (a*g.radial_weights[:,None]).reshape(-1,g.n_rings,len(h)).permute(2,0,1).conj()
        return a

    def _cross_coefficients(self, rings, vlo=0, vhi=None):
        """One complex FFT and one realified radial batched matrix product."""
        a = self._prepare_cross_harmonics(rings)
        coeff = _static_harmonic_mm(a,self._cross_bank,self.matrix_dtype,vlo,vhi)
        h = self.grid.bandlimit+1
        return coeff.permute(1,2,0).reshape(rings.shape[:-2]+(coeff.shape[-1],h))

    def _prepare_cross_harmonics(self, rings):
        g = self.grid
        if (rings.is_cuda and rings.dtype == torch.complex64 and triton is not None
                and self.matrix_dtype in (torch.float16,torch.bfloat16,torch.float32)):
            fft = torch.fft.fft(rings,dim=-1).reshape(-1,g.n_rings,g.n_phi)
            n,r,a = fft.shape
            h = g.bandlimit+1
            packed = torch.empty((h,n,2*r),device=rings.device,dtype=self.matrix_dtype)
            scales = torch.empty((h,n),device=rings.device,dtype=torch.float32)
            _polar_fold_pack_kernel[(h*n,)](torch.view_as_real(fft),g.radial_weights,
                packed,scales,n,r,a,torch.finfo(self.matrix_dtype).tiny,
                1. if self.matrix_dtype==torch.bfloat16 else 16384.,triton.next_power_of_2(r))
            return {"packed":packed,"scale":scales,"shape":(h,n,r)}
        return _prepare_dynamic_harmonics(self._cross_harmonics(rings),self.matrix_dtype)

    def _energy(self, rings, vlo=0, vhi=None):
        g = self.grid
        h = self._energy_bank["packed"].shape[0]
        a = torch.fft.rfft(rings,dim=-1)[...,:2*h:2]
        a = (a*g.radial_weights[:,None]).reshape(-1,g.n_rings,h).permute(2,0,1).conj()
        return self._energy_from_harmonics(a,vlo,vhi)

    def _energy_from_harmonics(self, a, vlo=0, vhi=None):
        g = self.grid
        coeff = _static_harmonic_mm(a,self._energy_bank,self.matrix_dtype,vlo,vhi).permute(1,2,0)
        half = torch.fft.irfft(coeff,n=g.n_phi//2,dim=-1)*(math.pi/g.n_phi)
        return torch.cat((half,half),dim=-1)

    def _prepare_energy_harmonics(self, rings):
        g = self.grid
        if (rings.is_cuda and rings.dtype == torch.float32 and triton is not None
                and self.matrix_dtype in (torch.float16,torch.bfloat16,torch.float32)):
            fft = torch.fft.rfft(rings,dim=-1)
            n,r,a = fft.shape
            h = self._energy_bank["packed"].shape[0]
            packed = torch.empty((h,n,2*r),device=rings.device,dtype=self.matrix_dtype)
            scales = torch.empty((h,n),device=rings.device,dtype=torch.float32)
            _polar_energy_pack_kernel[(h*n,)](torch.view_as_real(fft),g.radial_weights,
                packed,scales,n,r,a,torch.finfo(self.matrix_dtype).tiny,
                1. if self.matrix_dtype==torch.bfloat16 else 16384.,triton.next_power_of_2(r))
            return {"packed":packed,"scale":scales,"shape":(h,n,r)}
        h = self._energy_bank["packed"].shape[0]
        eh = torch.fft.rfft(rings,dim=-1)[...,:2*h:2]
        eh = (eh*g.radial_weights[:,None]).permute(2,0,1).conj()
        return _prepare_dynamic_harmonics(eh,self.matrix_dtype)

    @property
    def rotations(self):
        return self.grid.rotations(self.base_rotations)

    def resample_particles(self, particles):
        """Explicit reusable particle preparation; cache across volume updates."""
        return _resample_particles(particles,self.grid,self.oversample,self.interpolation)

    def _slice_active_rings(self, values):
        """Accept either active rings or a reusable original-grid ring array."""
        source_rings = self.__dict__.get("_source_n_rings",self.grid.n_rings)
        if (values.ndim >= 2 and self.grid.n_rings < source_rings
                and values.shape[-2] == source_rings):
            return values[..., :self.grid.n_rings, :]
        return values

    def _correlate(self, real_rings, template_harmonics):
        g = self.grid
        prefix = real_rings.shape[:-2]
        a = torch.fft.rfft(real_rings,dim=-1)[...,:template_harmonics.shape[0]].reshape(-1,g.n_rings,template_harmonics.shape[0])
        a = (a*g.radial_weights[None,:,None]).permute(2,0,1).conj().contiguous()
        coeff = _complex_harmonic_mm(a,template_harmonics,self.matrix_dtype).permute(1,2,0)
        result = torch.fft.irfft(coeff,n=g.n_phi,dim=-1)*(2*math.pi/g.n_phi)
        return result.reshape(prefix+(template_harmonics.shape[-1],g.n_phi))

    def score(self, particles, ctf_params=None, *, shifts=None, weights=None, ctf=None,
              translation_ftk=None, particle_rings=None, shift_chunk_size=16,
              return_diagnostics=False):
        """Return centered [N,V,A] or [N,Q,V,A] area-quadrature scores.

        ``ctf`` and ``weights`` are broadcastable to [N,Nr,A] on these rings;
        CTF parameters [N,9] use the package convention. CTF is always detector
        fixed. ``particle_rings`` permits reuse across reference updates. FTK
        must use the identical coordinates, quadrature weights and shared shifts.
        Its reported score bound includes factor casts but excludes FFT,
        contraction/reconstruction rounding, interpolation and quadrature.
        """
        from .ab_initio import evaluate_ctf
        g = self.grid
        if shift_chunk_size < 1:
            raise ValueError("shift_chunk_size must be positive")
        y = self.resample_particles(particles) if particle_rings is None else particle_rings
        y = self._slice_active_rings(y)
        if y.ndim != 3 or y.shape[1:] != (g.n_rings,g.n_phi) or not y.is_complex() or y.device != g.coords.device or not bool(torch.isfinite(y).all()):
            raise ValueError("particle_rings must be finite complex [N,Nr,Nphi] on grid device")
        if ctf is not None and ctf_params is not None:
            raise ValueError("provide either ctf or ctf_params")
        c = (torch.ones_like(y.real) if ctf_params is None else
             evaluate_ctf(torch.as_tensor(ctf_params,device=y.device,dtype=y.real.dtype),g.coords.reshape(-1,2),g.box_size).reshape(-1,g.n_rings,g.n_phi)) if ctf is None else torch.as_tensor(ctf,device=y.device)
        w = torch.ones_like(y.real) if weights is None else torch.as_tensor(weights,device=y.device,dtype=y.real.dtype)
        c,w = self._slice_active_rings(c),self._slice_active_rings(w)
        c,w = torch.broadcast_to(c,y.shape),torch.broadcast_to(w,y.shape)
        if not bool(torch.isfinite(c).all()) or not bool(torch.isfinite(w).all()) or not bool((w>=0).all()):
            raise ValueError("CTF must be finite and weights finite nonnegative")
        a = w*c.conj()*y
        b = w*c.abs().square()
        energy = self._energy(b)
        explicit_shifts = shifts is not None or translation_ftk is not None
        if shifts is None:
            shifts = translation_ftk.shifts if translation_ftk is not None else y.real.new_zeros((1,2))
        shifts = torch.as_tensor(shifts,device=y.device,dtype=y.real.dtype)
        if shifts.ndim not in (2,3) or shifts.shape[-1] != 2 or not shifts.shape[-2] or not bool(torch.isfinite(shifts).all()):
            raise ValueError("shifts must be finite nonempty [Q,2] or [N,Q,2]")
        if shifts.ndim == 3 and shifts.shape[0] != len(y):
            raise ValueError("per-particle shifts require N rows")
        def cross(phased):
            return torch.fft.irfft(self._cross_coefficients(phased),n=g.n_phi,dim=-1)*(2*math.pi/g.n_phi)
        mode = "direct"
        ftk_bound = None
        if translation_ftk is not None:
            ftk = translation_ftk
            if (shifts.ndim != 2 or ftk.coords.shape != (g.n_rings*g.n_phi,2)
                    or not torch.equal(ftk.coords.to(g.coords.device),g.coords.reshape(-1,2).double())
                    or ftk.box_size != g.box_size
                    or not torch.equal(ftk.shifts.to(shifts.device),shifts.double())):
                raise ValueError("FTK coordinates, box_size and shared shifts must match scorer")
            if ftk.use_low_rank:
                mode = "ftk"
                parts = []
                for start in range(0,ftk.rank,shift_chunk_size):
                    basis = ftk.basis[start:start+shift_chunk_size].to(y).reshape(-1,g.n_rings,g.n_phi)
                    parts.append(cross(a[:,None]*basis[None]))
                if parts:
                    modes = torch.cat(parts,1)
                    result = torch.einsum("npva,pq->nqva",modes,ftk.coefficients.to(modes))
                else:
                    result = y.real.new_zeros((len(y),len(shifts),len(self.base_rotations),g.n_phi))
                # Uniform over views and angles, from weighted residual column norms.
                if not torch.equal(ftk.weights.to(g.coords.device),g.quadrature_weights.flatten().double()):
                    raise ValueError("FTK must use the grid quadrature weights")
                norm_a = (a.abs().square()*g.quadrature_weights).sum((-1,-2)).sqrt()
                peak_g = self.template_rings.abs().amax()
                cast_basis = ftk.basis.to(y).to(torch.complex128)
                cast_coeff = ftk.coefficients.to(result).double()
                weighted_basis = g.quadrature_weights.flatten().double().sqrt()[None]
                basis_error = torch.linalg.vector_norm((ftk.basis-cast_basis)*weighted_basis)
                basis_norm = torch.linalg.vector_norm(cast_basis*weighted_basis)
                cast_error = (basis_error*torch.linalg.vector_norm(ftk.coefficients,dim=0)
                    +basis_norm*torch.linalg.vector_norm(ftk.coefficients-cast_coeff,dim=0))
                ftk_bound = norm_a.double()[:,None]*peak_g.double()*(ftk.certified_residual+cast_error[None])
        if mode == "direct":
            parts = []
            for start in range(0,shifts.shape[-2],shift_chunk_size):
                s = shifts[...,start:start+shift_chunk_size,:]
                if s.ndim == 2:
                    s = s[None]
                arg = (2*math.pi/g.box_size)*(s[...,0,None,None]*g.coords[...,1]+s[...,1,None,None]*g.coords[...,0])
                phase = torch.polar(torch.ones_like(arg),arg)
                parts.append(cross(a[:,None]*phase))
            result = torch.cat(parts,1)
        result = result-0.5*energy[:,None]
        if not explicit_shifts:
            result = result[:,0]
        diagnostics = {"objective":"polar_area_quadrature", "angular_bandlimit":g.bandlimit,
            "n_phi":g.n_phi, "energy_angular_alias_free":True,
            "cartesian_equivalent":False,"input_product_alias_certified":False,
            "oversample":self.oversample,"interpolation":self.interpolation,
            "template_truncation_norm":self.template_truncation_norm,
            "particle_resampling_batches":int(particle_rings is None),
            "view_slice_banks":1,"energy_contractions":1,"translation_mode":mode,
            "translation_contractions":translation_ftk.rank if mode == "ftk" else shifts.shape[-2],
            "ftk_score_error_bound":ftk_bound,
            "ftk_bound_excludes":["FFT_roundoff","contraction_roundoff","reconstruction_roundoff",
                                  "interpolation","quadrature","angular_projection"],
            "matrix_dtype":str(self.matrix_dtype)}
        return (result,diagnostics) if return_diagnostics else result

    def _observation_grid_signature(self):
        g = self.grid
        def version(tensor):
            try:
                return tensor._version
            except RuntimeError:
                # Inference tensors have no version counter. Their required
                # immutability remains part of the prepared-cache contract.
                return None
        return (g.box_size,g.radius,g.n_rings,g.n_phi,g.bandlimit,
                g.coords.data_ptr(),version(g.coords),g.radial_weights.data_ptr(),
                version(g.radial_weights),g.coords.dtype,g.coords.device)

    @torch.no_grad()
    def prepare_observations(self, particles, ctf_params=None, *, shifts=None,
                             weights=None, ctf=None, particle_rings=None,
                             shift_chunk_size=None):
        """Snapshot volume-independent, active particle/CTF/shift harmonics.

        The returned object owns packed input coefficients and scales, without
        retaining raw particles, CTF, shifts, weights or pose scores. It may be
        reused across reference updates with the SAME unmodified grid object
        and matrix_dtype. Changing any observation or its weights/shifts/CTF
        requires an explicit new preparation; later source-tensor mutations
        do not change this snapshot. Preparation is inference-only.
        """
        from .ab_initio import evaluate_ctf
        if shift_chunk_size is not None and (isinstance(shift_chunk_size,bool)
                or not isinstance(shift_chunk_size,int) or shift_chunk_size<1):
            raise ValueError("shift_chunk_size must be a positive integer")
        g = self.grid
        y = self.resample_particles(particles) if particle_rings is None else particle_rings
        y = self._slice_active_rings(y)
        gpu_validation = y.is_cuda and triton is not None
        if (y.ndim != 3 or y.shape[1:] != (g.n_rings,g.n_phi) or not y.is_complex()
                or y.device != g.coords.device
                or (not gpu_validation and not bool(torch.isfinite(y).all()))):
            raise ValueError("particle_rings must be finite complex [N,Nr,Nphi] on grid device")
        if ctf is not None and ctf_params is not None:
            raise ValueError("provide either ctf or ctf_params")
        c = (torch.ones_like(y.real) if ctf_params is None else
             evaluate_ctf(torch.as_tensor(ctf_params,device=y.device,dtype=y.real.dtype),
                          g.coords.reshape(-1,2),g.box_size).reshape(-1,g.n_rings,g.n_phi)) if ctf is None else torch.as_tensor(ctf,device=y.device)
        w = torch.ones_like(y.real) if weights is None else torch.as_tensor(weights,device=y.device,dtype=y.real.dtype)
        c,w = self._slice_active_rings(c),self._slice_active_rings(w)
        c,w = torch.broadcast_to(c,y.shape),torch.broadcast_to(w,y.shape)
        if not gpu_validation and (not bool(torch.isfinite(c).all()) or not bool(torch.isfinite(w).all()) or not bool((w>=0).all())):
            raise ValueError("CTF must be finite and weights finite nonnegative")
        ss = y.real.new_zeros((1,2)) if shifts is None else torch.as_tensor(shifts,device=y.device,dtype=y.real.dtype)
        if (ss.ndim not in (2,3) or ss.shape[-1] != 2 or not ss.shape[-2]
                or (not gpu_validation and not bool(torch.isfinite(ss).all()))):
            raise ValueError("shifts must be finite nonempty [Q,2] or [N,Q,2]")
        if ss.ndim == 3 and ss.shape[0] != len(y):
            raise ValueError("per-particle shifts require N rows")
        if gpu_validation and not _validate_online_gpu(y,c,w,ss):
            raise ValueError("particle_rings, CTF and shifts must be finite; weights finite nonnegative")
        n, q, nangles = len(y), ss.shape[-2], g.n_phi
        if shift_chunk_size is None:
            shift_chunk_size = min(q,max(1,(768*1024**2)//max(1,n*g.n_rings*nangles*32)))
        if (y.is_cuda and triton is not None and y.dtype == torch.complex64
                and c.dtype in (torch.float32,torch.complex64) and w.dtype==torch.float32):
            a,b = _weighted_polar_inputs_gpu(y,c,w)
        else:
            a, b = w*c.conj()*y, w*c.abs().square()
        # Particle FFTs and dynamic radial packing are invariant across view
        # tiles. Cache only active coefficients, never the full phased rings.
        dynamic_cross = []
        energy_harmonics = None
        if n:
            energy_harmonics = self._prepare_energy_harmonics(b)
            for qlo in range(0,q,shift_chunk_size):
                qhi = min(qlo+shift_chunk_size,q)
                s = ss[...,qlo:qhi,:]
                if s.ndim == 2:
                    s = s[None]
                if a.is_cuda and triton is not None and a.dtype==torch.complex64:
                    phased = _phase_polar_inputs_gpu(a,s,g)
                else:
                    arg = (2*math.pi/g.box_size)*(s[...,0,None,None]*g.coords[...,1]
                                                 +s[...,1,None,None]*g.coords[...,0])
                    phased = a[:,None]*torch.polar(torch.ones_like(arg),arg)
                dynamic_cross.append((qlo,qhi,self._prepare_cross_harmonics(phased)))
                del phased
        return _PreparedPolarObservations(weakref.ref(g),self._observation_grid_signature(),
            self.matrix_dtype,y.dtype,y.device,n,q,shift_chunk_size,
            energy_harmonics,tuple(dynamic_cross))

    @torch.no_grad()
    def score_online_lse(self, particles, ctf_params=None, *, shifts=None,
                         weights=None, ctf=None, particle_rings=None, topk=16,
                         temperature=1.0, shift_chunk_size=None, view_chunk_size=None,
                         return_diagnostics=False, prepared_observations=None,
                         profile_stages=False, lse_only=False):
        """Stream direct-shift scores into a :class:`PoseShardSummary`.

        IDs use ``((q * V) + v) * Nphi + alpha``, exactly the flattened
        ``score(..., shifts=shifts)`` order. Scores are centered log weights;
        pass inverse physical variance in ``weights`` (or a scalar variance
        as ``temperature``). Ties prefer smaller global IDs.
        GPU FP16/FP32 Top-K<=16 uses fused WMMA Fourier synthesis, energy,
        FP32 LSE and Top-K with FP64/int64 public outputs and no angle tensor. The
        portable path retains only one [N,Qchunk,Vchunk,Nphi] score block.
        Direct shifts avoid storing a full FTK reconstruction or pose tensor.
        Pass prepare_observations(...) via prepared_observations to reuse
        volume-independent FFT/packing work; omit all other observation inputs.
        The ordinary path still includes that preparation on every call.
        This inference-only helper disables autograd so earlier chunks can be freed.
        """
        from .distributed import PoseShardSummary, merge_pose_shard_topk_lse
        if profile_stages and not self.grid.coords.is_cuda:
            raise ValueError("profile_stages requires CUDA/ROCm events")
        stage_events = [] if profile_stages else None
        def begin_stage():
            if stage_events is None:
                return None
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        def end_stage(name, start):
            if start is not None:
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                stage_events.append((name,start,event))
        for value, name in ((topk,"topk"), (shift_chunk_size,"shift_chunk_size"),
                            (view_chunk_size,"view_chunk_size")):
            if value is None and name != "topk":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        cached_observations = prepared_observations is not None
        prep_start = begin_stage()
        if prepared_observations is None:
            prepared = self.prepare_observations(particles,ctf_params,shifts=shifts,
                weights=weights,ctf=ctf,particle_rings=particle_rings,
                shift_chunk_size=shift_chunk_size)
        else:
            if any(value is not None for value in
                   (particles,ctf_params,shifts,weights,ctf,particle_rings)):
                raise ValueError("prepared_observations requires all observation arguments omitted")
            prepared = prepared_observations
            if (not isinstance(prepared,_PreparedPolarObservations)
                    or prepared.grid_ref() is not self.grid
                    or prepared.grid_signature != self._observation_grid_signature()
                    or prepared.matrix_dtype != self.matrix_dtype):
                raise ValueError("prepared_observations requires the same unmodified grid and matrix_dtype")
            if shift_chunk_size is not None and shift_chunk_size != prepared.shift_chunk_size:
                raise ValueError("shift_chunk_size must match prepared_observations")
        end_stage("particle_harmonic_prep_ms",prep_start)
        g = self.grid
        n,q,v,nangles = prepared.particles,prepared.shifts,len(self.base_rotations),g.n_phi
        device = prepared.device
        shift_chunk_size = prepared.shift_chunk_size
        energy_harmonics,dynamic_cross = prepared.energy_harmonics,prepared.cross_harmonics
        if view_chunk_size is None:
            # Bound the energy array and both coefficient layouts, not an
            # imaginary FP64 [N,Q,V,A] score tensor. Aligned chunks avoid
            # fragmenting the common N=256,V=256 case into two launches.
            bytes_per_view = max(1,n*(nangles*4+shift_chunk_size*(g.bandlimit+1)*16))
            budget = max(32,((2*1024**3)//bytes_per_view)//32*32)
            view_chunk_size = min(v,512,budget)
        fused = (device.type == "cuda" and triton is not None and self.matrix_dtype in
                 (torch.float16,torch.float32) and prepared.input_dtype == torch.complex64
                 and topk <= 16 and 16 <= nangles <= 512 and nangles & (nangles-1) == 0
                 and q*v*nangles < 2**31)
        if n == 0:
            width = 0 if lse_only else min(topk,q*v*nangles)
            summary = PoseShardSummary(torch.empty((0,width),device=device,dtype=torch.float64),
                torch.empty((0,width),device=device,dtype=torch.int64),
                torch.empty((0,),device=device,dtype=torch.float64))
        else:
            summary = None
        compact_merge = fused and (math.ceil(v/view_chunk_size)*len(dynamic_cross)>1)
        compact_summaries = []
        chunks, peak_scores = 0, 0
        for vlo in range(0,v,view_chunk_size) if n else ():
            vhi = min(vlo+view_chunk_size,v)
            radial_start = begin_stage()
            energy = self._energy_from_harmonics(energy_harmonics,vlo,vhi)
            end_stage("energy_and_radial_gemm_ms",radial_start)
            for qlo,qhi,harmonics in dynamic_cross:
                radial_start = begin_stage()
                raw = _static_harmonic_mm(harmonics,self._cross_bank,self.matrix_dtype,vlo,vhi)
                coeff = raw.permute(1,2,0).reshape(n,qhi-qlo,vhi-vlo,g.bandlimit+1)
                end_stage("energy_and_radial_gemm_ms",radial_start)
                if fused:
                    local = _fused_dft_summary(coeff,energy,self._synthesis_basis,
                        topk,temperature,qlo,vlo,v,g.n_phi,split_wmma=self.matrix_dtype==torch.float32,
                        lse_only=lse_only,stage_timings=stage_events,public_output=not compact_merge)
                else:
                    scores = torch.fft.irfft(coeff,n=nangles,dim=-1)*(2*math.pi/nangles)-.5*energy[:,None]
                    ids = ((torch.arange(qlo,qhi,device=device)[:,None,None]*v
                            +torch.arange(vlo,vhi,device=device)[None,:,None])*nangles
                           +torch.arange(nangles,device=device)[None,None,:]).flatten()
                    local = PoseShardSummary.from_scores(scores.flatten(1),topk,
                                global_indices=ids,temperature=temperature)
                    if lse_only:
                        local = PoseShardSummary(local.top_scores[:,:0],local.top_indices[:,:0],local.lse)
                    peak_scores = max(peak_scores,scores.numel())
                    del scores
                merge_start = begin_stage()
                if compact_merge:
                    compact_summaries.append(local)
                elif summary is None:
                    summary = local
                elif lse_only:
                    summary = PoseShardSummary(local.top_scores,local.top_indices,torch.logaddexp(summary.lse,local.lse))
                else:
                    summary = merge_pose_shard_topk_lse(summary,local,topk)
                end_stage("flash_reduce_stage2_ms",merge_start)
                chunks += 1
                del coeff, raw, local
        if compact_summaries:
            merge_start = begin_stage()
            # Keep all intermediate chunk summaries FP32/INT32. Only the
            # final global summary is widened to the distributed API types.
            cs,ci,cz = (torch.stack([part[j] for part in compact_summaries],1).contiguous()
                        for j in range(3))
            width = cs.shape[-1]
            nz = len(compact_summaries)
            if nz > 32:
                splits = min(32,max(8,triton.next_power_of_2(triton.cdiv(nz,64))))
                block = min(64,triton.next_power_of_2(triton.cdiv(nz,splits)))
                ps = torch.empty((n,splits,width),device=device,dtype=torch.float32)
                pi = torch.empty_like(ps,dtype=torch.int32)
                pz = torch.empty((n,splits),device=device,dtype=torch.float32)
                bk = triton.next_power_of_2(max(1,width))
                _polar_split_reduce_kernel[(n,splits)](cs,ci,cz,ps,pi,pz,nz,width,width,
                    splits,block,triton.next_power_of_2(block*width+bk),bk,num_warps=4)
                cs,ci,cz,nz = ps,pi,pz,splits
            out = torch.empty((n,width),device=device,dtype=torch.float64)
            indices = torch.empty_like(out,dtype=torch.int64)
            lse = torch.empty((n,),device=device,dtype=torch.float64)
            _polar_summary_reduce_kernel[(n,)](cs,ci,cz,out,indices,lse,nz*width,nz,width,
                triton.next_power_of_2(max(1,nz*width)),triton.next_power_of_2(nz),num_warps=4)
            summary = PoseShardSummary(out,indices,lse)
            end_stage("flash_reduce_stage2_ms",merge_start)
        timings = {key:0. for key in ("particle_harmonic_prep_ms","energy_and_radial_gemm_ms",
                                     "dft_stage1_ms","flash_reduce_stage2_ms")}
        if stage_events is not None:
            torch.cuda.synchronize(device)
            for name,start,end in stage_events:
                timings[name] += start.elapsed_time(end)
        if not return_diagnostics and not profile_stages:
            return summary
        return summary, {"objective":"polar_area_quadrature", "pose_count":q*v*nangles,
            "score_chunks":chunks, "peak_score_elements":peak_scores,
            "output_elements":summary.top_scores.numel()+summary.top_indices.numel()+summary.lse.numel(),
            "pose_index_order":"q,v,alpha", "shift_chunk_size":shift_chunk_size,
            "view_chunk_size":view_chunk_size,"matrix_dtype":str(self.matrix_dtype),
            "cartesian_equivalent":False,"full_pose_scores_materialized":False,
            "fused_dft_online":fused,"active_cross_harmonics":g.bandlimit+1,
            "active_energy_harmonics":min(2*g.bandlimit,g.n_phi//2)+1,
            "stored_energy_harmonics":self._energy_bank["packed"].shape[0],
            "harmonic_bank_bytes":self.harmonic_bank_bytes,
            "scorer_resident_bytes":self.scorer_resident_bytes,
            "observations_prepared":cached_observations,
            "prepared_observation_bytes":prepared.retained_bytes,
            "stage_timings_ms":timings if profile_stages else None,
            "lse_only":lse_only,"topk_exact_refinement":fused and not lse_only}


def score_so3_polar_ring_fft(volume, particles, base_rotations=None, ctf_params=None,
                            *, grid=None, n_views=32, oversample=2,
                            interpolation="cubic", matrix_dtype=None, **kwargs):
    """Convenience one-shot scorer; retain PolarRingScorer to amortize preparation."""
    scorer = PolarRingScorer(volume,base_rotations,grid,n_views=n_views,oversample=oversample,
                            interpolation=interpolation,matrix_dtype=matrix_dtype)
    return scorer.score(particles,ctf_params,**kwargs)


def score_so3_polar_online_lse(volume, particles, base_rotations=None, ctf_params=None,
                              *, grid=None, n_views=32, oversample=2,
                              interpolation="cubic", matrix_dtype=None,
                              scorer=None, **kwargs):
    """Online LSE/global Top-K; pass a cached ``scorer`` to amortize 3D prep.

    With a cached scorer, pass ``volume=None``; constructor settings and
    base_rotations must be omitted to avoid silently ignoring a new reference.
    """
    if scorer is None:
        scorer = PolarRingScorer(volume,base_rotations,grid,n_views=n_views,
            oversample=oversample,interpolation=interpolation,matrix_dtype=matrix_dtype)
    elif (not isinstance(scorer,PolarRingScorer) or volume is not None
          or base_rotations is not None or grid is not None or matrix_dtype is not None
          or n_views != 32 or oversample != 2 or interpolation != "cubic"):
        raise ValueError("cached scorer requires volume=None and no constructor settings")
    return scorer.score_online_lse(particles,ctf_params,**kwargs)



if triton is not None:
    @triton.jit
    def _polar_weighted_inputs_kernel(Y, C, W, O, E, R: tl.constexpr,
                                      A: tl.constexpr, TOTAL: tl.constexpr,
                                      YS0: tl.constexpr, YS1: tl.constexpr, YS2: tl.constexpr,
                                      CS0: tl.constexpr, CS1: tl.constexpr, CS2: tl.constexpr,
                                      WS0: tl.constexpr, WS1: tl.constexpr, WS2: tl.constexpr,
                                      COMPLEX_C: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        n,r,a = i//(R*A),i//A%R,i%A
        yi = n*YS0+r*YS1+a*YS2
        yr,ym = tl.load(Y+yi,i<TOTAL,other=0),tl.load(Y+yi+1,i<TOTAL,other=0)
        ci = n*CS0+r*CS1+a*CS2
        cr = tl.load(C+ci,i<TOTAL,other=0)
        cm = tl.load(C+ci+1,i<TOTAL,other=0) if COMPLEX_C else tl.full((BLOCK,),0.,tl.float32)
        w = tl.load(W+n*WS0+r*WS1+a*WS2,i<TOTAL,other=0)
        wr,wi = w*cr,w*cm
        tl.store(O+2*i,wr*yr+wi*ym,i<TOTAL)
        tl.store(O+2*i+1,wr*ym-wi*yr,i<TOTAL)
        tl.store(E+i,w*(cr*cr+cm*cm),i<TOTAL)

    @triton.jit
    def _polar_phase_inputs_kernel(Y, S, C, O, K: tl.constexpr, Q: tl.constexpr,
                                   TOTAL: tl.constexpr, SN: tl.constexpr,
                                   SQ: tl.constexpr, SC: tl.constexpr,
                                   D: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        n,q,k = i//(Q*K),i//K%Q,i%K
        yr = tl.load(Y+2*(n*K+k),i<TOTAL,other=0)
        yi = tl.load(Y+2*(n*K+k)+1,i<TOTAL,other=0)
        row = tl.load(S+n*SN+q*SQ,i<TOTAL,other=0)
        col = tl.load(S+n*SN+q*SQ+SC,i<TOTAL,other=0)
        x,y = tl.load(C+2*k,i<TOTAL,other=0),tl.load(C+2*k+1,i<TOTAL,other=0)
        phase = (row*y+col*x)*(6.283185307179586/D)
        cs,sn = libdevice.cos(phase),libdevice.sin(phase)
        tl.store(O+2*i,yr*cs-yi*sn,i<TOTAL)
        tl.store(O+2*i+1,yr*sn+yi*cs,i<TOTAL)

    @triton.jit
    def _polar_energy_pack_kernel(F, W, O, S, N: tl.constexpr, R: tl.constexpr,
                                  A: tl.constexpr, TINY: tl.constexpr,
                                  GAIN: tl.constexpr, BR: tl.constexpr):
        row = tl.program_id(0)
        h,n = row//N,row%N
        r = tl.arange(0,BR)
        index = 2*((n*R+r)*A+2*h)
        w = tl.load(W+r,r<R,other=0)
        real = tl.load(F+index,r<R,other=0)*w
        imag = -tl.load(F+index+1,r<R,other=0)*w
        peak = tl.maximum(tl.max(tl.abs(real),0),tl.max(tl.abs(imag),0))
        scale = (peak.to(tl.int32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
        scale = tl.where(peak==0,1.,tl.maximum(scale/GAIN,1.1754943508222875e-38))
        real,imag = (real/scale).to(O.dtype.element_ty),(imag/scale).to(O.dtype.element_ty)
        tl.store(O+row*(2*R)+r,tl.where(tl.abs(real)<TINY,0.,real),r<R)
        tl.store(O+row*(2*R)+R+r,tl.where(tl.abs(imag)<TINY,0.,imag),r<R)
        tl.store(S+row,scale)

    @triton.jit
    def _polar_validate_kernel(Y, C, W, S, O, R: tl.constexpr, A: tl.constexpr,
                               TOTAL: tl.constexpr, SHIFTS: tl.constexpr,
                               YS0: tl.constexpr, YS1: tl.constexpr, YS2: tl.constexpr,
                               CS0: tl.constexpr, CS1: tl.constexpr, CS2: tl.constexpr,
                               WS0: tl.constexpr, WS1: tl.constexpr, WS2: tl.constexpr,
                               COMPLEX_C: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        n,r,a = i//(R*A),i//A%R,i%A
        yi = n*YS0+r*YS1+a*YS2
        yr = tl.load(Y+yi,i<TOTAL,other=0)
        ym = tl.load(Y+yi+1,i<TOTAL,other=0)
        ci = n*CS0+r*CS1+a*CS2
        cr = tl.load(C+ci,i<TOTAL,other=0)
        cm = tl.load(C+ci+1,i<TOTAL,other=0) if COMPLEX_C else tl.full((BLOCK,),0.,tl.float32)
        w = tl.load(W+n*WS0+r*WS1+a*WS2,i<TOTAL,other=0)
        s = tl.load(S+i,i<SHIFTS,other=0)
        valid = ((yr==yr)&(tl.abs(yr)!=float('inf'))&(ym==ym)&(tl.abs(ym)!=float('inf'))
                 &(cr==cr)&(tl.abs(cr)!=float('inf'))&(cm==cm)&(tl.abs(cm)!=float('inf'))
                 &(w>=0)&(w!=float('inf'))&(s==s)&(tl.abs(s)!=float('inf')))
        tl.store(O+tl.program_id(0),tl.min(valid.to(tl.int32),0))

    @triton.jit
    def _polar_fold_pack_kernel(F, W, O, S, N: tl.constexpr, R: tl.constexpr,
                                A: tl.constexpr, TINY: tl.constexpr,
                                GAIN: tl.constexpr, BR: tl.constexpr):
        row = tl.program_id(0)
        h,n = row//N,row%N
        r = tl.arange(0,BR)
        p = 2*((n*R+r)*A+h)
        m = 2*((n*R+r)*A+(A-h)%A)
        pr,pi = tl.load(F+p,r<R,other=0),tl.load(F+p+1,r<R,other=0)
        nr,ni = tl.load(F+m,r<R,other=0),tl.load(F+m+1,r<R,other=0)
        w = tl.load(W+r,r<R,other=0)
        real = tl.where(h%2==0,.5*(pr+nr),.5*(pi+ni))*w
        imag = tl.where(h%2==0,.5*(ni-pi),.5*(pr-nr))*w
        peak = tl.maximum(tl.max(tl.abs(real),0),tl.max(tl.abs(imag),0))
        scale = (peak.to(tl.int32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
        scale = tl.where(peak==0,1.,tl.maximum(scale/GAIN,1.1754943508222875e-38))
        real,imag = (real/scale).to(O.dtype.element_ty),(imag/scale).to(O.dtype.element_ty)
        tl.store(O+row*(2*R)+r,tl.where(tl.abs(real)<TINY,0.,real),r<R)
        tl.store(O+row*(2*R)+R+r,tl.where(tl.abs(imag)<TINY,0.,imag),r<R)
        tl.store(S+row,scale)

    @triton.jit
    def _polar_static_mm_kernel(A, B, SA, SB, O, M: tl.constexpr,
                                V: tl.constexpr, FULLV: tl.constexpr,
                                VLO, K: tl.constexpr,
                                COMPACT: tl.constexpr, SPLIT: tl.constexpr,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        h = tl.program_id(2)
        mi = tl.program_id(0)*BM+tl.arange(0,BM)
        jj = tl.program_id(1)*BN+tl.arange(0,BN)
        kk = tl.arange(0,BK)
        acc = tl.zeros((BM,BN),tl.float32)
        for lo in range(tl.cdiv(K,BK)):
            k = lo*BK+kk
            a = tl.load(A+(h*M+mi[:,None])*K+k[None,:],
                        (mi[:,None]<M)&(k[None,:]<K),other=0)
            if COMPACT:
                component = tl.where(k[:,None]<K//2,jj[None,:]%2,1-jj[None,:]%2)
                b = tl.load(B+(h*(K//2)+k[:,None]%(K//2))*(2*FULLV)
                            +2*VLO+2*(jj[None,:]//2)+component,
                            (k[:,None]<K)&(jj[None,:]<2*V),other=0)
                b = tl.where((k[:,None]>=K//2)&(jj[None,:]%2==0),-b,b)
            else:
                b = tl.load(B+(h*K+k[:,None])*(2*FULLV)+2*VLO+jj[None,:],
                            (k[:,None]<K)&(jj[None,:]<2*V),other=0)
            if SPLIT:
                bs = tl.load(SB+h*FULLV+VLO+jj//2,jj<2*V,other=1)
                b = b/bs[None,:]
                ah,bh = a.to(tl.float16),b.to(tl.float16)
                al,bl = (a-ah.to(tl.float32)).to(tl.float16),(b-bh.to(tl.float32)).to(tl.float16)
                acc = tl.dot(ah,bh,acc)
                acc = tl.dot(al,bh,acc)
                acc = tl.dot(ah,bl,acc)
            else:
                acc = tl.dot(a,b,acc)
        sa = tl.load(SA+h*M+mi,mi<M,other=1)
        sb = tl.load(SB+h*FULLV+VLO+jj//2,jj<2*V,other=1)
        result = (acc*sa[:,None])*sb[None,:]
        tl.store(O+(h*M+mi[:,None])*(2*V)+jj[None,:],result,
                 (mi[:,None]<M)&(jj[None,:]<2*V))

    @triton.jit
    def _polar_synthesize_rows(C, E, F, n, rows, valid,
                               Q: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
                               A: tl.constexpr, TEMP: tl.constexpr,
                               SPLIT_WMMA: tl.constexpr, BM: tl.constexpr,
                               KD: tl.constexpr, SN: tl.constexpr,
                               SR: tl.constexpr, SH: tl.constexpr):
        modes = tl.arange(0,KD)
        angles = tl.arange(0,A)
        # Real Fourier series: Re(c0), Re(c1..L), Im(c1..L).
        harmonic = tl.where(modes<H,modes,modes-H+1)
        component = tl.where(modes<H,0,1)
        val = tl.load(C+2*(n*SN+rows[:,None]*SR+harmonic[None,:]*SH)+component[None,:],
                      valid[:,None]&(modes[None,:]<2*H-1),other=0)
        peak = tl.max(tl.abs(val),1)
        scale = (peak.to(tl.int32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
        scale = tl.where(peak==0,1.,tl.maximum(scale/16384.,1.1754943508222875e-38))
        # FP16 has one WMMA pass; FP32 retains the three hi/lo products.
        acc = tl.zeros((BM,A),tl.float32)
        for block in range(tl.cdiv(2*H-1,32)):
            mode = block*32+tl.arange(0,32)
            hm = tl.where(mode<H,mode,mode-H+1)
            cp = tl.where(mode<H,0,1)
            cv = tl.load(C+2*(n*SN+rows[:,None]*SR+hm[None,:]*SH)+cp[None,:],
                         valid[:,None]&(mode[None,:]<2*H-1),other=0)/scale[:,None]
            hi = cv.to(tl.float16)
            basis = tl.load(F+mode[:,None]*A+angles[None,:],mode[:,None]<2*H-1,other=0)
            bhi = basis.to(tl.float16)
            acc = tl.dot(hi,bhi,acc)
            if SPLIT_WMMA:
                lo = (cv-hi.to(tl.float32)).to(tl.float16)
                blo = (basis-bhi.to(tl.float32)).to(tl.float16)
                acc = tl.dot(lo,bhi,acc)
                acc = tl.dot(hi,blo,acc)
        cross = acc*scale[:,None]*(6.283185307179586/(A*A))
        energy = tl.load(E+(n*V+rows[:,None]%V)*A+angles[None,:],valid[:,None],other=0)
        return tl.where(valid[:,None],(cross-.5*energy)/TEMP,-float('inf'))

    @triton.jit
    def _polar_dft_topk_kernel(C, E, F, TS, TI, Z, N: tl.constexpr,
                               Q: tl.constexpr, V: tl.constexpr, H: tl.constexpr,
                               A: tl.constexpr, FULLV: tl.constexpr, QLO, VLO,
                               TEMP: tl.constexpr, ROWK: tl.constexpr,
                               SPLIT_WMMA: tl.constexpr, BM: tl.constexpr,
                               KD: tl.constexpr, SN: tl.constexpr,
                               SR: tl.constexpr, SH: tl.constexpr):
        n, tile = tl.program_id(0),tl.program_id(1)
        rows = tile*BM+tl.arange(0,BM)
        angles = tl.arange(0,A)
        score = _polar_synthesize_rows(C,E,F,n,rows,rows<Q*V,
            Q,V,H,A,TEMP,SPLIT_WMMA,BM,KD,SN,SR,SH)
        maximum = tl.max(score,1)
        mass = tl.sum(tl.exp(score-tl.where(rows<Q*V,maximum,0.)[:,None]),1)
        tl.store(Z+n*Q*V+rows,maximum+tl.log(mass),rows<Q*V)
        ids = ((QLO+rows//V)*FULLV+VLO+rows%V)[:,None]*A+angles[None,:]
        for k in range(ROWK):
            best = tl.max(score,1)
            index = tl.min(tl.where(score==best[:,None],ids,0x7fffffff),1)
            tl.store(TS+(n*Q*V+rows)*ROWK+k,best,rows<Q*V)
            tl.store(TI+(n*Q*V+rows)*ROWK+k,index,rows<Q*V)
            score = tl.where(ids==index[:,None],-float('inf'),score)

    @triton.jit
    def _polar_split_reduce_kernel(S,I,Z,OS,OI,OZ,ROWS:tl.constexpr,
                                    ROWK:tl.constexpr,TOPK:tl.constexpr,
                                    SPLITS:tl.constexpr,CHUNK:tl.constexpr,
                                    BS:tl.constexpr,BK:tl.constexpr):
        n,split = tl.program_id(0),tl.program_id(1)
        j = tl.arange(0,BS)
        k = tl.arange(0,BK)
        r = tl.arange(0,CHUNK)
        rs = tl.full((BK,),-float('inf'),tl.float32)
        ri = tl.full((BK,),0x7fffffff,tl.int32)
        zm,zmass = -float('inf'),0.
        for chunk in range(split,tl.cdiv(ROWS,CHUNK),SPLITS):
            row = chunk*CHUNK+r
            zz = tl.load(Z+n*ROWS+row,row<ROWS,other=-float('inf'))
            zmax = tl.max(zz,0)
            newmax = tl.maximum(zm,zmax)
            zmass = zmass*tl.exp(zm-newmax)+tl.sum(tl.exp(zz-newmax),0)
            zm = newmax
            if TOPK > 0:
                offset = chunk*CHUNK*ROWK+j-BK
                ss = tl.load(S+n*ROWS*ROWK+offset,(j>=BK)&(j<BK+CHUNK*ROWK)&(offset<ROWS*ROWK),other=-float('inf'))
                ii = tl.load(I+n*ROWS*ROWK+offset,(j>=BK)&(j<BK+CHUNK*ROWK)&(offset<ROWS*ROWK),other=0x7fffffff)
                ss = tl.where(j<BK,tl.gather(rs,j%BK,0),ss)
                ii = tl.where(j<BK,tl.gather(ri,j%BK,0),ii)
                rs = tl.full((BK,),-float('inf'),tl.float32)
                ri = tl.full((BK,),0x7fffffff,tl.int32)
                for rank in range(TOPK):
                    best = tl.max(ss,0)
                    idx = tl.min(tl.where(ss==best,ii,0x7fffffff),0)
                    rs = tl.where(k==rank,best,rs)
                    ri = tl.where(k==rank,idx,ri)
                    ss = tl.where(ii==idx,-float('inf'),ss)
        tl.store(OZ+n*SPLITS+split,zm+tl.log(zmass))
        if TOPK > 0:
            tl.store(OS+(n*SPLITS+split)*TOPK+k,rs,k<TOPK)
            tl.store(OI+(n*SPLITS+split)*TOPK+k,ri,k<TOPK)

    @triton.jit
    def _polar_summary_reduce_kernel(S, I, Z, OS, OI, OZ, COUNT: tl.constexpr,
                                      NZ: tl.constexpr, TOPK: tl.constexpr, BS: tl.constexpr,
                                      BZ: tl.constexpr):
        n = tl.program_id(0)
        j = tl.arange(0,BS)
        t = tl.arange(0,BZ)
        score = tl.load(S+n*COUNT+j,j<COUNT,other=-float('inf'))
        ids = tl.load(I+n*COUNT+j,j<COUNT,other=0x7fffffff)
        zz = tl.load(Z+n*NZ+t,t<NZ,other=-float('inf'))
        maximum = tl.max(zz,0)
        tl.store(OZ+n,maximum+tl.log(tl.sum(tl.exp(zz-maximum),0)))
        for k in range(TOPK):
            best = tl.max(score,0)
            index = tl.min(tl.where(score==best,ids,0x7fffffff),0)
            tl.store(OS+n*TOPK+k,best)
            tl.store(OI+n*TOPK+k,index)
            score = tl.where(ids==index,-float('inf'),score)

    @triton.jit
    def _polar_refine_rows_kernel(C,E,F,PS,PI,OS,OI,Q:tl.constexpr,V:tl.constexpr,
                                  H:tl.constexpr,A:tl.constexpr,FULLV:tl.constexpr,
                                  QLO,VLO,TEMP:tl.constexpr,TOPK:tl.constexpr,
                                  SPLIT_WMMA:tl.constexpr,BM:tl.constexpr,KD:tl.constexpr,
                                  SN:tl.constexpr,SR:tl.constexpr,SH:tl.constexpr):
        # Any omitted angle has two retained predecessors. It can enter the
        # global Top-K only if BOTH predecessors are in the preliminary Top-K.
        # Refine at most floor(K/2) rows per particle, wholly on the GPU.
        n = tl.program_id(0)
        r = tl.arange(0,BM)
        idx = tl.load(PI+n*TOPK+r,r<TOPK,other=0x7fffffff)
        rowid = idx//A
        refine = (r<TOPK)&(tl.sum(((rowid[:,None]==rowid[None,:])&(r[:,None]>r[None,:])).to(tl.int32),1)>0)
        initial = tl.load(PS+n*TOPK+r,r<TOPK,other=-float('inf'))
        tl.store(OS+n*(TOPK+1)*TOPK+r,initial,r<TOPK)
        tl.store(OI+n*(TOPK+1)*TOPK+r,idx,r<TOPK)
        rows = (rowid//FULLV-QLO)*V+rowid%FULLV-VLO
        angles = tl.arange(0,A)
        if tl.sum(refine.to(tl.int32),0)>0:
            score = _polar_synthesize_rows(C,E,F,n,rows,refine,Q,V,H,A,TEMP,SPLIT_WMMA,BM,KD,SN,SR,SH)
        else:
            score = tl.full((BM,A),-float('inf'),tl.float32)
        ids = rowid[:,None]*A+angles[None,:]
        for rank in range(TOPK):
            best = tl.max(score,1)
            index = tl.min(tl.where((score==best[:,None])&refine[:,None],ids,0x7fffffff),1)
            offset = n*(TOPK+1)*TOPK+(r+1)*TOPK+rank
            tl.store(OS+offset,best,r<TOPK)
            tl.store(OI+offset,index,r<TOPK)
            score = tl.where(ids==index[:,None],-float('inf'),score)

    @triton.jit
    def _polar_pack_complex_kernel(X, O, S, ROWS: tl.constexpr, R: tl.constexpr,
                                   S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
                                   RHS: tl.constexpr, TINY: tl.constexpr,
                                   GAIN: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        batch, j = row // ROWS, row % ROWS
        r = tl.arange(0,BLOCK)
        index = batch*S0 + (r*S1+j*S2 if RHS else j*S1+r*S2)
        real = tl.load(X+index,r<R,other=0)
        imag = tl.load(X+index+1,r<R,other=0)
        peak = tl.maximum(tl.max(tl.abs(real),0),tl.max(tl.abs(imag),0))
        # Exponent bits give an exact power of two, without frexp/ldexp passes.
        scale = (peak.to(tl.int32,bitcast=True)&0x7f800000).to(tl.float32,bitcast=True)
        scale = tl.where(peak==0,1.,tl.maximum(scale/GAIN,1.1754943508222875e-38))
        real = (real/scale).to(O.dtype.element_ty)
        imag = (imag/scale).to(O.dtype.element_ty)
        real = tl.where(tl.abs(real)<TINY,0.,real)
        imag = tl.where(tl.abs(imag)<TINY,0.,imag)
        tl.store(S+row,scale)
        if RHS:
            index = batch*(4*R*ROWS)+r*(2*ROWS)+j
            tl.store(O+index,real,r<R)
            tl.store(O+index+ROWS,imag,r<R)
            tl.store(O+index+R*(2*ROWS),-imag,r<R)
            tl.store(O+index+R*(2*ROWS)+ROWS,real,r<R)
        else:
            index = row*(2*R)+r
            tl.store(O+index,real,r<R)
            tl.store(O+index+R,imag,r<R)

    @triton.jit
    def _polar_unpack_complex_kernel(X, O, SA, SB, N: tl.constexpr,
                                     V: tl.constexpr, TOTAL: tl.constexpr,
                                     BLOCK: tl.constexpr):
        index=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        h=index//(N*V)
        n=index//V%N
        v=index%V
        sa=tl.load(SA+h*N+n,index<TOTAL,other=1)
        sb=tl.load(SB+h*V+v,index<TOTAL,other=1)
        base=(h*N+n)*(2*V)+v
        real=(tl.load(X+base,index<TOTAL,other=0)*sa)*sb
        imag=(tl.load(X+base+V,index<TOTAL,other=0)*sa)*sb
        tl.store(O+2*index,real,index<TOTAL)
        tl.store(O+2*index+1,imag,index<TOTAL)

    @triton.jit
    def _polar_half_mm_kernel(A, B, O, M: tl.constexpr, N: tl.constexpr,
                              K: tl.constexpr, BM: tl.constexpr,
                              BN: tl.constexpr, BK: tl.constexpr):
        mi = tl.program_id(0) * BM + tl.arange(0, BM)
        ni = tl.program_id(1) * BN + tl.arange(0, BN)
        ki = tl.arange(0, BK)
        batch = tl.program_id(2)
        acc = tl.zeros((BM, BN), tl.float32)
        for start in range(tl.cdiv(K, BK)):
            kk = start * BK + ki
            a = tl.load(A + batch * M * K + mi[:, None] * K + kk[None, :],
                        (mi[:, None] < M) & (kk[None, :] < K), other=0)
            b = tl.load(B + batch * K * N + kk[:, None] * N + ni[None, :],
                        (kk[:, None] < K) & (ni[None, :] < N), other=0)
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        tl.store(O + batch * M * N + mi[:, None] * N + ni[None, :],
                 acc, (mi[:, None] < M) & (ni[None, :] < N))


def _packed_complex_half_mm(a,b,matrix_dtype):
    """Fused realification/scaling around one FP32-output vendor BMM."""
    h,n,r = a.shape
    v = b.shape[-1]
    ah = torch.empty((h,n,2*r),device=a.device,dtype=matrix_dtype)
    bh = torch.empty((h,2*r,2*v),device=a.device,dtype=matrix_dtype)
    sa = torch.empty((h,n),device=a.device,dtype=torch.float32)
    sb = torch.empty((h,v),device=a.device,dtype=torch.float32)
    ar,br = a.resolve_conj().real,b.resolve_conj().real
    block = triton.next_power_of_2(r)
    tiny = torch.finfo(matrix_dtype).tiny
    gain = 16384. if matrix_dtype == torch.float16 else 1.
    _polar_pack_complex_kernel[(h*n,)](ar,ah,sa,n,r,*ar.stride(),False,tiny,gain,block)
    _polar_pack_complex_kernel[(h*v,)](br,bh,sb,v,r,*br.stride(),True,tiny,gain,block)
    product = _half_mm(ah,bh)
    out = torch.empty((h,n,v),device=a.device,dtype=torch.complex64)
    _polar_unpack_complex_kernel[(triton.cdiv(out.numel(),256),)](
        product,torch.view_as_real(out),sa,sb,n,v,out.numel(),256)
    return out


def _weighted_polar_inputs_gpu(y,c,w):
    a = torch.empty_like(y,memory_format=torch.contiguous_format)
    b = torch.empty(y.shape,device=y.device,dtype=torch.float32)
    if not y.numel():
        return a,b
    yr,cr = y.resolve_conj().resolve_neg().real,c.resolve_conj().resolve_neg().real
    _polar_weighted_inputs_kernel[(triton.cdiv(y.numel(),256),)](
        yr,cr,w,torch.view_as_real(a),b,y.shape[1],y.shape[2],y.numel(),
        *yr.stride(),*cr.stride(),*w.stride(),c.is_complex(),256,
        num_warps=4,enable_fp_fusion=False)
    return a,b


def _phase_polar_inputs_gpu(a,shifts,grid):
    n,r,angles = a.shape
    q = shifts.shape[-2]
    out = torch.empty((n,q,r,angles),device=a.device,dtype=torch.complex64)
    _polar_phase_inputs_kernel[(triton.cdiv(out.numel(),256),)](
        torch.view_as_real(a.contiguous()),shifts,grid.coords,torch.view_as_real(out),
        r*angles,q,out.numel(),0 if shifts.shape[0]==1 else shifts.stride(0),
        shifts.stride(1),shifts.stride(2),grid.box_size,256,
        num_warps=4,enable_fp_fusion=False)
    return out


def _validate_online_gpu(y,c,w,shifts):
    """One bounded input pass and one synchronization for all numeric checks."""
    block = 1024
    total = max(y.numel(),shifts.numel())
    valid = torch.empty((triton.cdiv(total,block),),device=y.device,dtype=torch.int32)
    yr,cr = y.real,c.real
    _polar_validate_kernel[(len(valid),)](yr,cr,w,shifts.contiguous(),valid,
        y.shape[1],y.shape[2],y.numel(),shifts.numel(),*yr.stride(),*cr.stride(),
        *w.stride(),c.is_complex(),block,num_warps=4)
    return bool(valid.all())


def _prepare_static_harmonics(b, matrix_dtype):
    """Prepack interleaved complex-output columns exactly once per model."""
    h,r,v = b.shape
    real_dtype = torch.float64 if matrix_dtype == torch.float64 else torch.float32
    br,bi = b.real.to(real_dtype),b.imag.to(real_dtype)
    compact = (b.is_cuda and triton is not None and matrix_dtype in
               (torch.float16,torch.bfloat16,torch.float32))
    if compact:
        # Realification signs/column swaps are applied when loading the GEMM
        # tile. Keep only one complex bank, with no duplicated four-block RHS.
        peak = torch.maximum(br.abs(),bi.abs()).amax(1)
        _,exponent = torch.frexp(peak)
        scale = torch.where(peak==0,torch.ones_like(peak),torch.ldexp(torch.ones_like(peak),exponent-1))
        if matrix_dtype != torch.bfloat16:
            scale = (scale/16384.).clamp_min(torch.finfo(torch.float32).tiny)
        packed = torch.view_as_real(b.to(torch.complex64).resolve_conj()).reshape(h,r,2*v)
        if matrix_dtype != torch.float32:
            packed = (packed/scale.repeat_interleave(2,-1)[:,None]).to(matrix_dtype)
            packed = torch.where(packed.abs()<torch.finfo(matrix_dtype).tiny,0.,packed)
        return {"packed":packed.contiguous(),"scale":scale,"views":v,"rings":r,"compact":True}
    # [Re A, Im A] @ [[Re B, Im B],[-Im B, Re B]].
    packed = torch.stack((torch.cat((br,-bi),dim=1),
                          torch.cat((bi,br),dim=1)),dim=-1).reshape(h,2*r,2*v)
    if matrix_dtype in (torch.float16,torch.bfloat16):
        # Scale per complex column over radial and component dimensions.
        peak = torch.maximum(br.abs(),bi.abs()).amax(1)
        _,exponent = torch.frexp(peak)
        scale = torch.where(peak==0,torch.ones_like(peak),torch.ldexp(torch.ones_like(peak),exponent-1))
        if matrix_dtype == torch.float16:
            scale = (scale/16384.).clamp_min(torch.finfo(torch.float32).tiny)
        packed = (packed/scale.repeat_interleave(2,-1)[:,None]).to(matrix_dtype)
        packed = torch.where(packed.abs()<torch.finfo(matrix_dtype).tiny,0.,packed)
    else:
        scale = None
    return {"packed":packed.contiguous(),"scale":scale,"views":v,"rings":r,"compact":False}


def _prepare_dynamic_harmonics(a, matrix_dtype):
    """Pack a particle harmonic bank once for reuse over all view tiles."""
    if a.is_cuda and matrix_dtype in (torch.float16,torch.bfloat16,torch.float32):
        a = a.to(torch.complex64)
    h,n,r = a.shape
    gpu_packed = (a.is_cuda and triton is not None and a.dtype == torch.complex64
                  and matrix_dtype in (torch.float16,torch.bfloat16,torch.float32))
    if matrix_dtype in (torch.float16,torch.bfloat16) or gpu_packed:
        if a.is_cuda and triton is not None and a.dtype == torch.complex64:
            packed = torch.empty((h,n,2*r),device=a.device,dtype=matrix_dtype)
            scales = torch.empty((h,n),device=a.device,dtype=torch.float32)
            ar = a.resolve_conj().real
            _polar_pack_complex_kernel[(h*n,)](ar,packed,scales,n,r,*ar.stride(),False,
                torch.finfo(matrix_dtype).tiny,1. if matrix_dtype==torch.bfloat16 else 16384.,triton.next_power_of_2(r))
        else:
            aa = torch.cat((a.real,a.imag),-1).float()
            scale = _power2_row_scale(aa,-1)
            if matrix_dtype == torch.float16:
                scale = (scale/16384.).clamp_min(torch.finfo(torch.float32).tiny)
            packed = (aa/scale).to(matrix_dtype)
            packed = torch.where(packed.abs()<torch.finfo(matrix_dtype).tiny,0.,packed)
            scales = scale.squeeze(-1)
    else:
        dtype = torch.float64 if matrix_dtype == torch.float64 else torch.float32
        packed = torch.cat((a.real,a.imag),-1).to(dtype)
        scales = None
    return {"packed":packed,"scale":scales,"shape":(h,n,r)}


def _static_harmonic_mm(a, bank, matrix_dtype, vlo=0, vhi=None):
    """One radial real GEMM against an immutable, view-sliceable bank."""
    dynamic = a if isinstance(a,dict) else _prepare_dynamic_harmonics(a,matrix_dtype)
    h,n,r = dynamic["shape"]
    packed,scales = dynamic["packed"],dynamic["scale"]
    vhi = bank["views"] if vhi is None else vhi
    v = vhi-vlo
    if bank.get("compact",False) or matrix_dtype in (torch.float16,torch.bfloat16):
        if packed.is_cuda and triton is not None:
            out = torch.empty((h,n,v),device=packed.device,dtype=torch.complex64)
            bm,bn = ((64,128) if matrix_dtype == torch.float16 else (64,64)) if n >= 64 else (16,64)
            _polar_static_mm_kernel[(triton.cdiv(n,bm),triton.cdiv(2*v,bn),h)](
                packed,bank["packed"],scales,bank["scale"],torch.view_as_real(out),
                n,v,bank["views"],vlo,2*r,bank.get("compact",False),
                matrix_dtype==torch.float32,bm,bn,32,num_warps=4,num_stages=1)
            return out
        product = _half_mm(packed,bank["packed"][...,2*vlo:2*vhi])
        product = (product*scales[...,None])*bank["scale"][:,None,vlo:vhi].repeat_interleave(2,-1)
    else:
        product = torch.bmm(packed,bank["packed"][...,2*vlo:2*vhi])
    return torch.view_as_complex(product.reshape(h,n,v,2).contiguous())


def _fused_dft_summary(coeff, energy, basis, topk, temperature, qlo, vlo, fullv, angles,
                       *, split_wmma=True, lse_only=False, stage_timings=None,
                       public_output=True):
    from .distributed import PoseShardSummary
    n,q,v,h = coeff.shape
    # On gfx1201 the one-pass A=256 synthesis benefits from 32-row WMMA
    # tiles and contiguous harmonic loads; larger tiles spill registers.
    tuned_half = not split_wmma and angles == 256 and h == 64 and q*v >= 64
    bm = 32 if tuned_half else 16
    tiles = triton.cdiv(q*v,bm)
    width = 0 if lse_only else min(topk,q*v*angles)
    # Tiny banks require up to K angles from a single row, not K/(Q*V).
    rowk = min(angles,width) if q*v < topk else min(2,width)
    scores = torch.empty((n,q*v,rowk),device=coeff.device,dtype=torch.float32)
    ids = torch.empty_like(scores,dtype=torch.int32)
    z = torch.empty((n,q*v),device=coeff.device,dtype=torch.float32)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if stage_timings is not None else None
    kd = max(16,triton.next_power_of_2(2*h-1))
    if events:
        events[0].record()
    # Read harmonic-major contractions directly except for the measured
    # one-pass FP16 tile, where coalesced harmonic loads repay the transpose.
    # Unusual sliced inputs may also require a compact Q/V row layout first.
    if tuned_half or coeff.stride(1) != v*coeff.stride(2):
        coeff = coeff.contiguous()
    coeff = coeff.resolve_conj()
    sn,sr,sh = coeff.stride(0),coeff.stride(2),coeff.stride(3)
    c = torch.view_as_real(coeff)
    _polar_dft_topk_kernel[(n,tiles)](c,energy,basis,
        scores,ids,z,n,q,v,h,angles,fullv,qlo,vlo,float(temperature),rowk,split_wmma,bm,
        kd,sn,sr,sh,num_warps=4,num_stages=1)
    if events:
        events[1].record()
    splits = min(32,max(8,triton.next_power_of_2(triton.cdiv(q*v,128)))) if q*v >= 64 else 1
    chunk = min(64,triton.next_power_of_2(triton.cdiv(q*v,splits)))
    # Each split streams compact rows, retaining only K scores in registers.
    ps = torch.empty((n,splits,width),device=coeff.device,dtype=torch.float32)
    pi = torch.empty_like(ps,dtype=torch.int32)
    pz = torch.empty((n,splits),device=coeff.device,dtype=torch.float32)
    bk = triton.next_power_of_2(max(1,width))
    _polar_split_reduce_kernel[(n,splits)](scores,ids,z,ps,pi,pz,q*v,rowk,width,
        splits,chunk,triton.next_power_of_2(chunk*rowk+bk),bk,num_warps=4)
    score_dtype = torch.float64 if public_output else torch.float32
    index_dtype = torch.int64 if public_output else torch.int32
    out = torch.empty((n,width),device=coeff.device,dtype=score_dtype)
    indices = torch.empty_like(out,dtype=index_dtype)
    lse = torch.empty((n,),device=coeff.device,dtype=score_dtype)
    refine = width > rowk and rowk == 2
    first_s = torch.empty_like(out,dtype=torch.float32) if refine else out
    first_i = torch.empty_like(indices,dtype=torch.int32) if refine else indices
    first_z = torch.empty_like(lse,dtype=torch.float32) if refine else lse
    _polar_summary_reduce_kernel[(n,)](ps,pi,pz,first_s,first_i,first_z,splits*width,splits,width,
        triton.next_power_of_2(max(1,splits*width)),triton.next_power_of_2(splits),num_warps=4)
    if refine:
        rs = torch.empty((n,(width+1)*width),device=coeff.device,dtype=torch.float32)
        ri = torch.empty_like(rs,dtype=torch.int32)
        _polar_refine_rows_kernel[(n,)](c,energy,basis,first_s,first_i,rs,ri,
            q,v,h,angles,fullv,qlo,vlo,float(temperature),width,split_wmma,16,kd,sn,sr,sh,
            num_warps=4,num_stages=1)
        _polar_summary_reduce_kernel[(n,)](rs,ri,first_z,out,indices,lse,(width+1)*width,1,width,
            triton.next_power_of_2((width+1)*width),1,num_warps=4)
    if events:
        events[2].record()
        stage_timings.append(("dft_stage1_ms",events[0],events[1]))
        stage_timings.append(("flash_reduce_stage2_ms",events[1],events[2]))
    return PoseShardSummary(out,indices,lse) if public_output else (out,indices,lse)


_VENDOR_HALF_MM_SUPPORT = {}


def _half_mm(a, b):
    """FP16/BF16 operands, FP32 accumulation/output; prefer vendor BLAS.

    Recent PyTorch exposes FP32 output on mm/bmm. Older builds and devices
    retain the Triton route; pre-MFMA gfx9 devices use a portable FP32 GEMM.
    A half-output intermediate is never used, even on the fallback paths.
    """
    if a.dtype not in (torch.float16, torch.bfloat16) or b.dtype != a.dtype:
        raise ValueError("operands must share float16 or bfloat16 dtype")
    legacy_matrix = False
    if a.device.type == "cuda":
        properties = torch.cuda.get_device_properties(a.device)
        arch = getattr(properties, "gcnArchName", "").split(":")[0]
        legacy_matrix = (arch in ("gfx900", "gfx902", "gfx904", "gfx906", "gfx909")
                         or arch.startswith("gfx10"))
        if not torch.version.hip:
            major = getattr(properties,"major",0)
            legacy_matrix |= major < 7 or (a.dtype == torch.bfloat16 and major < 8)
        shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
        aa = a.expand(*shape, m, k).contiguous().reshape(-1, m, k)
        bb = b.expand(*shape, k, n).contiguous().reshape(-1, k, n)
        key = (a.device.index, a.dtype, bool(shape))
        # ROCm 7.13 alpha gfx1201 hipBLASLt BF16 can hang indefinitely.
        # Always use the Triton BF16 route on ROCm, including opt-in tests.
        safe_vendor = not (torch.version.hip and a.dtype == torch.bfloat16)
        if not legacy_matrix and safe_vendor and _VENDOR_HALF_MM_SUPPORT.get(key, True):
            try:
                out = (torch.bmm(aa, bb, out_dtype=torch.float32) if shape else
                       torch.mm(aa[0], bb[0], out_dtype=torch.float32))
                _VENDOR_HALF_MM_SUPPORT[key] = True
                return out.reshape(*shape, m, n)
            except (TypeError, NotImplementedError):
                _VENDOR_HALF_MM_SUPPORT[key] = False
            except RuntimeError as exc:
                # Do not hide allocation failures or invalid matrix arguments.
                if not any(word in str(exc).lower() for word in
                           ("not supported", "unsupported", "not implemented")):
                    raise
                _VENDOR_HALF_MM_SUPPORT[key] = False
    if a.device.type == "cuda" and triton is not None and not legacy_matrix:
        out = torch.empty((len(aa), m, n), device=a.device, dtype=torch.float32)
        _polar_half_mm_kernel[(triton.cdiv(m, 32), triton.cdiv(n, 64), len(aa))](
            aa, bb, out, m, n, k, 32, 64, 32, num_warps=4)
        return out.reshape(*shape, m, n)
    # Never return a half-output GEMM: it can overflow before de-scaling.
    return a.float() @ b.float()


def _power2_row_scale(x, dim):
    peak = x.abs().amax(dim=dim, keepdim=True)
    _, exponent = torch.frexp(peak)
    scale = torch.ldexp(torch.ones_like(peak), exponent - 1)
    return torch.where(peak == 0, torch.ones_like(scale), scale)


def _scaled_mm(a, b, *, return_error_bounds=False, matrix_dtype=torch.float16):
    """Separately row/column-scaled FP16/BF16-input, FP32-output batched GEMM.

    ``a[...,M,K] @ b[...,K,J]`` accepts broadcast batch dimensions. Power-of-two
    scaling preserves the FP32 operands before quantization. Optional absolute
    bounds use measured FP16 input residual norms, Cauchy--Schwarz, and the
    standard FP32 ``gamma_(K+4)`` model (also allowing an FP32 direct rescore).
    The certificate concerns these supplied matrices, not prior interpolation,
    CTF evaluation, or physical-model errors. Underflow is included explicitly.
    """
    if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-2]:
        raise ValueError("matrix operands must have compatible [...,M,K] and [...,K,J] shapes")
    if a.device != b.device or a.is_complex() or b.is_complex():
        raise ValueError("matrix operands must be real and on one device")
    if matrix_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("matrix_dtype must be float16 or bfloat16")
    a, b = a.float(), b.float()
    if not a.shape[-1] or not a.shape[-2] or not b.shape[-1]:
        raise ValueError("matrix dimensions must be nonempty")
    sa, sb = _power2_row_scale(a, -1), _power2_row_scale(b, -2)
    if matrix_dtype == torch.float16:
        # Use FP16's available exponent range: peak is in [2^14,2^15).
        # Normalizing to ~1 then flushing denormals can erase CTF-energy
        # products when the radial peaks of the two operands differ.
        sa = (sa/16384.).clamp_min(torch.finfo(torch.float32).tiny)
        sb = (sb/16384.).clamp_min(torch.finfo(torch.float32).tiny)
    ah, bh = (a / sa).to(matrix_dtype), (b / sb).to(matrix_dtype)
    # Make the result independent of device-specific FP16 denormal handling;
    # the actual residual norm below includes these explicitly flushed inputs.
    ah = torch.where(ah.abs() < torch.finfo(matrix_dtype).tiny, 0., ah)
    bh = torch.where(bh.abs() < torch.finfo(matrix_dtype).tiny, 0., bh)
    out = (_half_mm(ah, bh) * sa) * sb
    if not return_error_bounds:
        return out
    # These FP64 vector reductions are inexpensive compared with a second
    # dense matrix product. They measure actual quantization, including zeros
    # and subnormal inputs, instead of assuming independent rounding noise.
    aq, bq = ah.double() * sa.double(), bh.double() * sb.double()
    an = torch.linalg.vector_norm(a.double(), dim=-1, keepdim=True)
    bn = torch.linalg.vector_norm(b.double(), dim=-2, keepdim=True)
    en = torch.linalg.vector_norm(a.double() - aq, dim=-1, keepdim=True)
    fn = torch.linalg.vector_norm(b.double() - bq, dim=-2, keepdim=True)
    aqn = torch.linalg.vector_norm(aq, dim=-1, keepdim=True)
    bqn = torch.linalg.vector_norm(bq, dim=-2, keepdim=True)
    ku = (a.shape[-1] + 4) * 2.0 ** -24
    gamma = ku / (1 - ku) if ku < 1 else math.inf
    bound = en * bn + an * fn + en * fn + gamma * (aqn * bqn + an * bn)
    # Outward cushion for FP64 norm reduction and conversion to FP32.
    bound = bound * (1 + 64 * a.shape[-1] * 2.0 ** -52) + torch.finfo(torch.float32).tiny
    bound = bound.float()
    bound = torch.nextafter(bound, torch.full_like(bound, torch.inf))
    return out, bound


def score_shared_rotations_fp16_gemm(volume, images, coords, ctf_params=None, *,
                                     rotations, shifts=None, weights=None,
                                     ctf=None, box_size=None, top_b=None,
                                     rescore=True, return_diagnostics=False):
    """Centered scores ``[N,Q,J]`` from one unique-rotation FP32 slice bank.

    Coordinates are Fourier indices ``(kx,ky)``; translations are pixel
    ``(row,column)``. ``box_size`` is the phase/CTF sampling box (it can differ
    from a coarse volume box). Weights include any multiplicity and whitening;
    the default is unit weight. CTF is detector-fixed and is never divided out.

    Cross and shift-invariant energy products use separately scaled FP16
    operands and FP32 accumulation. Energy is squared in FP32 before scaling.
    With ``top_b`` and ``rescore=True``, every candidate whose upper interval
    reaches the B-th incumbent lower interval is rescored by direct FP32 sums
    using the existing slice bank. Near ties can therefore rescore the entire
    bank. Top-B refers to the flattened ``Q*J`` hypotheses per particle; for B
    unique rotations after maximizing shifts, request ``min(B*Q,Q*J)``.

    The interval guarantee uses the usual IEEE round-to-nearest FP32 model,
    relative to the prepared FP32 bank/CTF/phase/weights. It does not certify a
    continuous pose, the physical truth, or interpolation versus an exact DFT.
    ``top_b=None`` returns approximate scores without rescoring. Diagnostics
    contain error radii and the rescore mask when requested.
    """
    from .ab_initio import project_fourier, evaluate_ctf
    v = torch.as_tensor(volume)
    if v.ndim != 3 or not v.is_complex() or v.shape != (v.shape[0], v.shape[0], v.shape[0] // 2 + 1):
        raise ValueError("volume must be complex [D,D,D//2+1]")
    device = v.device
    y = torch.as_tensor(images, device=device)
    if y.ndim != 2 or not y.is_complex() or not y.shape[0] or not y.shape[1]:
        raise ValueError("images must be nonempty complex [N,K]")
    y = y.to(torch.complex64)
    k = torch.as_tensor(coords, device=device, dtype=torch.float32)
    r = torch.as_tensor(rotations, device=device, dtype=torch.float32)
    if k.shape != (y.shape[1], 2) or r.ndim != 3 or r.shape[1:] != (3, 3) or not len(r):
        raise ValueError("coords must be [K,2] and rotations nonempty [J,3,3]")
    d0 = v.shape[0] if box_size is None else float(box_size)
    if not math.isfinite(d0) or d0 <= 0:
        raise ValueError("box_size must be positive and finite")
    if not bool((k.square().sum(-1).sqrt() < v.shape[0] / 2).all()):
        raise ValueError("coordinates must stay inside the volume Nyquist sphere")
    ss = torch.zeros((1, 2), device=device) if shifts is None else torch.as_tensor(shifts, device=device, dtype=torch.float32)
    if ss.ndim == 2:
        ss = ss[None].expand(len(y), -1, -1)
    if ss.ndim != 3 or ss.shape[0] != len(y) or ss.shape[-1] != 2 or not ss.shape[1]:
        raise ValueError("shifts must be nonempty [Q,2] or [N,Q,2]")
    if ctf is not None and ctf_params is not None:
        raise ValueError("specify ctf or ctf_params, not both")
    if ctf is None:
        cc = (torch.ones_like(y.real) if ctf_params is None else
              evaluate_ctf(torch.as_tensor(ctf_params, device=device, dtype=torch.float32), k, d0))
    else:
        cc = torch.as_tensor(ctf, device=device)
    try:
        cc = torch.broadcast_to(cc, y.shape).to(torch.complex64)
        w = torch.broadcast_to(torch.as_tensor(1. if weights is None else weights,
                                               device=device, dtype=torch.float32), y.shape)
    except RuntimeError as exc:
        raise ValueError("ctf and weights must broadcast to [N,K]") from exc
    if not all(bool(torch.isfinite(x).all()) for x in (v, y, k, r, ss, cc, w)) or bool((w < 0).any()):
        raise ValueError("inputs must be finite and weights nonnegative")
    n, q, j, nk = len(y), ss.shape[1], len(r), len(k)
    if top_b is not None and (isinstance(top_b, bool) or not isinstance(top_b, int) or not 1 <= top_b <= q * j):
        raise ValueError("top_b must be in [1,Q*J]")
    # One gather for J, independent of Q. No projection occurs during rescore.
    slices = project_fourier(v.to(torch.complex64), r, k).contiguous()
    phase_angle = (2 * math.pi / d0) * (ss[..., :1].double() * k[:, 1].double()
                                       + ss[..., 1:].double() * k[:, 0].double())
    phase = torch.polar(torch.ones_like(phase_angle), phase_angle).to(torch.complex64)
    a = (w * cc.conj() * y)[:, None, :] * phase
    ar = torch.cat((a.real, a.imag), -1).reshape(n * q, 2 * nk)
    sr = torch.cat((slices.real, slices.imag), -1)
    ww = w * (cc.real.square() + cc.imag.square())
    ee = slices.real.square() + slices.imag.square()
    if not all(bool(torch.isfinite(x).all()) for x in (ar, sr, ww, ee)):
        raise ValueError("prepared FP32 weighted observations or energies overflowed")
    need_bounds = return_diagnostics or (rescore and top_b is not None)
    cross_result = _scaled_mm(ar, sr.T, return_error_bounds=need_bounds)
    energy_result = _scaled_mm(ww, ee.T, return_error_bounds=need_bounds)
    if need_bounds:
        cross, cross_error = cross_result
        energy, energy_error = energy_result
    else:
        cross, energy = cross_result, energy_result
    scores = cross.reshape(n, q, j) - 0.5 * energy[:, None, :]
    error = None
    mask = torch.zeros_like(scores, dtype=torch.bool)
    if need_bounds:
        error = cross_error.reshape(n, q, j) + 0.5 * energy_error[:, None, :]
        error += 4 * 2.0 ** -24 * (cross.reshape(n, q, j).abs() + 0.5 * energy[:, None, :].abs())
        error = torch.nextafter(error, torch.full_like(error, torch.inf))
    if rescore and top_b is not None:
        lower = scores - error
        upper = scores + error
        cutoff = lower.flatten(1).topk(top_b, dim=-1).values[:, -1]
        mask = upper >= cutoff[:, None, None]
        selected = mask.nonzero(as_tuple=False)
        # Deduplicate energy rescores across translations too.
        pair = selected[:, 0] * j + selected[:, 2]
        unique_pair, inverse = torch.unique(pair, return_inverse=True)
        exact_energy = torch.empty(len(unique_pair), device=device)
        for start in range(0, len(unique_pair), 2048):
            ids = unique_pair[start:start + 2048]
            exact_energy[start:start + len(ids)] = (ww[ids // j] * ee[ids % j]).sum(-1)
        for start in range(0, len(selected), 2048):
            ids = selected[start:start + 2048]
            ai = ids[:, 0] * q + ids[:, 1]
            exact_cross = (ar[ai] * sr[ids[:, 2]]).sum(-1)
            scores[ids[:, 0], ids[:, 1], ids[:, 2]] = exact_cross - 0.5 * exact_energy[inverse[start:start + len(ids)]]
    if not return_diagnostics:
        return scores
    diagnostics = {
        "backend": "scaled_fp16_fp32_vendor_or_fallback" if device.type == "cuda" else "torch_fp32_accumulation",
        "unique_rotation_gathers": 1,
        "gathered_rotation_count": j,
        "cross_gemm_count": 1,
        "energy_gemm_count": 1,
        "shift_count": q,
        "error_bounds": error,
        "rescored_mask": mask,
        "rescored_count": int(mask.sum().item()),
        "top_b_certified_for_prepared_fp32_bank": bool(rescore and top_b is not None),
        "continuous_optimum_certified": False,
        "max_unscaled_template_energy": float(ee.max().item()),
    }
    return scores, diagnostics




class PolarTranslationFTK:
    """Certified finite-grid Fourier translation kernel, with real synthesis.

    ``coords`` are [K,2] (kx,ky) Fourier indices; ``shifts`` are [Q,2]
    (row,column) pixels in a ``box_size`` field of view.  The positive phase
    T[k,q] = exp(2*pi*i*(kx*t_col + ky*t_row)/box_size) aligns observations.
    ``weights`` are the strictly positive quadrature weights of active nodes.

    This is the discrete phase-matrix realization of the Bessel--SVD FTK:
    it computes the matrix exactly instead of truncating a Jacobi--Anger
    series.  A realified weighted SVD makes the synthesis coefficients real,
    so a real score needs P correlations, not 2P.  On a Friedel-symmetric
    grid the Gram matrix is real and this equals the complex phase SVD.
    Off such a grid the real rank can be larger; a sqrt(2) spectral bound
    remains valid.  This is a finite-set certificate, not a continuum or
    angular/resampling error certificate.

    ``tolerance`` is an ABSOLUTE spectral error for sqrt(W)*(T-T_hat).
    Rank selection and residual checks use float64 on CPU.  Factors stay
    float64/complex128 on the input device.  Their certificate does not
    include subsequent FP32 casts or GEMM errors.  Setup always needs an
    SVD; ``use_low_rank=False`` avoids any extra low-rank *scoring* work.
    """

    def __init__(self, coords, shifts, *, box_size, tolerance=1e-6, weights=None):
        c = torch.as_tensor(coords)
        s = torch.as_tensor(shifts)
        if c.ndim != 2 or c.shape[1] != 2 or c.shape[0] == 0:
            raise ValueError("coords must be nonempty [K,2]")
        if s.ndim != 2 or s.shape[1] != 2 or s.shape[0] == 0:
            raise ValueError("shifts must be nonempty [Q,2]")
        if not math.isfinite(float(box_size)) or box_size <= 0:
            raise ValueError("box_size must be finite and positive")
        if not math.isfinite(float(tolerance)) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if not bool(torch.isfinite(c).all()) or not bool(torch.isfinite(s).all()):
            raise ValueError("coords and shifts must be finite")
        device = c.device
        c64, s64 = c.detach().cpu().double(), s.detach().cpu().double()
        w = (torch.ones(len(c64), dtype=torch.float64) if weights is None else
             torch.as_tensor(weights).detach().cpu().double())
        if w.shape != (len(c64),) or not bool(torch.isfinite(w).all()) or not bool((w > 0).all()):
            raise ValueError("weights must be finite strictly positive [K] active-node weights")
        phase = (2*math.pi/float(box_size)) * (c64[:, 1:2]*s64[None, :, 0] + c64[:, 0:1]*s64[None, :, 1])
        exact = torch.polar(torch.ones_like(phase), phase)
        root_w = w.sqrt()
        weighted = root_w[:, None]*exact
        realified = torch.cat((weighted.real, weighted.imag), dim=0)
        u, singular, vh = torch.linalg.svd(realified, full_matrices=False)
        # sqrt(2)*sigma controls the complex operator on general coordinates.
        # For symmetric grids this is conservative but avoids a fragile
        # floating-point test of whether the imaginary Gram matrix is zero.
        numerical = 64*torch.finfo(torch.float64).eps * max(realified.shape) * float(singular[0])
        eligible = (math.sqrt(2)*singular + numerical <= float(tolerance)).nonzero()
        rank = int(eligible[0, 0]) if len(eligible) else len(singular)
        q = len(s64)
        self.sigma_next = float(singular[rank]) if rank < len(singular) else 0.0
        self.singular_values = singular.to(device)
        self.tolerance = float(tolerance)
        self.box_size = float(box_size)
        self.coords = c64.to(device)
        self.shifts = s64.to(device)
        self.weights = w.to(device)
        self.max_shift_radius = float(s64.square().sum(-1).sqrt().max())
        self.space_bandwidth = 2*math.pi*float(c64.square().sum(-1).sqrt().max())*self.max_shift_radius/self.box_size
        self.factorization_rank = rank
        self.use_low_rank = rank < q
        if self.use_low_rank:
            basis = (u[:len(c64), :rank] + 1j*u[len(c64):, :rank])/root_w[:, None]
            coefficients = singular[:rank, None]*vh[:rank]
            reconstruction = basis @ coefficients.to(torch.complex128)
            residual = root_w[:, None]*(exact-reconstruction)
            measured = float(torch.linalg.matrix_norm(residual, ord=2))
            certificate = max(math.sqrt(2)*self.sigma_next, measured) + numerical
            # The achieved tolerance includes the factorization roundoff.
            # At extremely small requested tolerances, use exact phases.
            if certificate > self.tolerance:
                self.use_low_rank = False
        if not self.use_low_rank:
            rank, basis = q, exact
            coefficients = torch.eye(q, dtype=torch.float64)
            residual = torch.zeros_like(exact)
            certificate = 0.0
        self.rank = rank
        self.basis = basis.T.contiguous().to(device)
        self.coefficients = coefficients.contiguous().to(device)
        self.certified_residual = certificate
        # Every column is bounded by both the computed norm (+roundoff)
        # and the spectral certificate.  Store the spectral bound as the
        # robust certificate; the measured column values remain diagnostic.
        self.measured_column_residuals = residual.abs().square().sum(0).sqrt().to(device)
        self.column_error_bounds = torch.full((q,), certificate, dtype=torch.float64, device=device)

    def reconstruct(self):
        """Return [K,Q] phase approximation (exact stored phase on fallback)."""
        if not self.use_low_rank:
            return self.basis.T
        return self.basis.T @ self.coefficients.to(torch.complex128)

    def score_error_bound(self, observations, templates=None):
        """Bound absolute cross-score error, without the invariant energy term.

        With ``templates=None``, observations are unweighted products
        conj(A)*G [...,K], and the result is [...,Q].  With A [N,K] and G
        [J,K], return [N,J,Q].  The bound is
        ||sqrt(w) conj(A)G||_2 * ||sqrt(w) residual[:,q]||_2.
        It applies separately to every in-plane rotated template.
        """
        a = torch.as_tensor(observations, device=self.basis.device)
        if a.shape[-1] != len(self.coords) or not bool(torch.isfinite(a).all()):
            raise ValueError("observations must be finite with trailing dimension K")
        if templates is not None:
            g = torch.as_tensor(templates, device=self.basis.device)
            if a.ndim != 2 or g.ndim != 2 or g.shape[-1] != len(self.coords) or not bool(torch.isfinite(g).all()):
                raise ValueError("observations/templates must be finite [N,K]/[J,K]")
            norm = ((a.abs().double().square()*self.weights) @ g.abs().double().square().T).sqrt()
        else:
            norm = (a.abs().double().square()*self.weights).sum(-1).sqrt()
        return norm[..., None]*self.column_error_bounds


def _prune_interval_mask(lower, upper, top_b):
    incumbent = lower.topk(top_b, dim=-1).values[..., -1:]
    return upper >= incumbent


def subspace_gaussian_prune(observations, dictionary, *, rank=None, basis=None,
                            top_b=1, delta=0.01, tau_star=None,
                            noise_is_whitened_independent=False):
    """Top-B retention by orthogonal projection score intervals (Eq.22--24).

    Inputs are REAL whitened observations [N,D] (or [D]) and a fixed real
    dictionary [M,D].  Supply an orthonormal basis [D,r], or a rank for the
    dictionary SVD.  The deterministic Eq.23 bound is always returned.

    Gaussian tightening is opt-in: tau_star must bound the true signal's
    residual norm, and noise_is_whitened_independent must explicitly assert
    y=h_*+N(0,I), with dictionary and projection independent of that noise.
    A dictionary learned from these same noisy observations does not meet
    this assumption.  Delta controls the union across ALL N*M scores.
    Neither bound promises recovery of a physical pose absent from the bank.

    Returns a dictionary with retained mask, score intervals, residual norms
    and both bounds.  Computation is in float64; it never evaluates the full
    observation--dictionary score matrix to decide retention.
    """
    y0, h0 = torch.as_tensor(observations), torch.as_tensor(dictionary)
    if y0.is_complex() or h0.is_complex():
        raise ValueError("realify and whiten complex spectra before subspace pruning")
    squeeze = y0.ndim == 1
    y = y0[None] if squeeze else y0
    if y.ndim != 2 or h0.ndim != 2 or h0.shape[1] != y.shape[1] or not min(y.shape) or not len(h0):
        raise ValueError("observations/dictionary must be nonempty [N,D]/[M,D]")
    y, h = y.double(), h0.to(device=y.device, dtype=torch.float64)
    n, d = y.shape
    m = len(h)
    if not bool(torch.isfinite(y).all()) or not bool(torch.isfinite(h).all()):
        raise ValueError("observations and dictionary must be finite")
    if isinstance(top_b, bool) or not isinstance(top_b, int) or not 1 <= top_b <= m:
        raise ValueError("top_b must be an integer in [1,M]")
    if not 0 < float(delta) < 1:
        raise ValueError("delta must be in (0,1)")
    if basis is None:
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank <= min(m, d):
            raise ValueError("rank must be an integer in [0,min(M,D)]")
        u = torch.linalg.svd(h, full_matrices=False).Vh[:rank].T if rank else h.new_empty((d, 0))
    else:
        if rank is not None:
            raise ValueError("supply basis or rank, not both")
        u = torch.as_tensor(basis, device=y.device, dtype=torch.float64)
        if u.ndim != 2 or u.shape[0] != d or u.shape[1] > d or not bool(torch.isfinite(u).all()):
            raise ValueError("basis must be finite [D,r]")
        if not torch.allclose(u.T@u, torch.eye(u.shape[1], dtype=u.dtype, device=u.device), atol=1e-7, rtol=1e-7):
            raise ValueError("basis must have orthonormal columns")
        # Restore float64 orthogonality when a float32 basis is supplied.
        u = torch.linalg.qr(u, mode="reduced").Q if u.shape[1] else u
    yp, hp = y@u, h@u
    yr, hr = y-yp@u.T, h-hp@u.T
    tau = torch.linalg.vector_norm(hr, dim=1)
    y_tail = torch.linalg.vector_norm(yr, dim=1)
    approx = yp@hp.T - 0.5*hp.square().sum(-1)[None]
    deterministic = y_tail[:, None]*tau[None] + 0.5*tau.square()[None]
    gaussian = None
    bound = deterministic
    if tau_star is not None:
        if not noise_is_whitened_independent:
            raise ValueError("Gaussian pruning requires the explicit whitened independent-noise hypothesis")
        ts = torch.as_tensor(tau_star, device=y.device, dtype=torch.float64)
        if ts.ndim == 0:
            ts = ts.expand(n)
        if ts.shape != (n,) or not bool(torch.isfinite(ts).all()) or not bool((ts >= 0).all()):
            raise ValueError("tau_star must be finite nonnegative scalar or [N]")
        gaussian = ts[:, None]*tau + 0.5*tau.square() + tau*math.sqrt(2*math.log(2*n*m/float(delta)))
        bound = torch.minimum(deterministic, gaussian)
    # A numerical guard for projection, dot products and norm reductions.
    guard = 128*torch.finfo(torch.float64).eps*max(d, u.shape[1], 1)*(1 + y.norm(dim=1)[:, None]*h.norm(dim=1)[None] + h.square().sum(1)[None])
    lower, upper = approx-bound-guard, approx+bound+guard
    result = dict(retained=_prune_interval_mask(lower, upper, top_b),
                  lower=lower, upper=upper, approximate_scores=approx,
                  deterministic_bound=deterministic, gaussian_bound=gaussian,
                  residual_norms=tau, observation_residual_norms=y_tail,
                  delta=float(delta), gaussian_hypothesis_used=gaussian is not None)
    if squeeze:
        for key in ("retained", "lower", "upper", "approximate_scores", "deterministic_bound", "gaussian_bound"):
            if result[key] is not None:
                result[key] = result[key][0]
    return result


def anytime_confidence_sequence_prune(contributions, *, top_b=1, delta=0.01,
                                      bounds=None, batch_size=16, seed=0,
                                      n_candidates=None, n_frequencies=None,
                                      n_particles=1, device=None):
    """Random-frequency, time-uniform Hoeffding Top-B elimination (Eq.26).

    Supply finite REAL contributions [M,K] or [N,M,K], or a lazy callable
    ``loader(particle_indices, candidate_indices, frequency_indices)`` that
    returns [active_pairs, sampled_frequencies].  The callable requires
    n_candidates, n_frequencies and known ``bounds=(lower,upper)`` covering
    EVERY contribution.  Bounds broadcast to [N,M]; no distribution/noise
    hypothesis is needed.  Materialized arrays may omit bounds, in which
    case exact row min/max are computed (this helper then saves no loading).

    A uniform random permutation samples WITHOUT replacement.  Hoeffding's
    bounded finite-population inequality is valid at each prefix; allocating
    6*delta/(pi^2*N*M*t^2) makes the intervals simultaneous in time and over
    candidates.  Deterministic radial-shell ordering is not supported.
    Intervals are intersected across time.  At K samples they become exact;
    near-ties therefore degrade gracefully to full evaluation.  Ties at the
    Top-B threshold are retained.  The returned score estimates are not
    exact unless fully_evaluated is true.
    """
    lazy = callable(contributions)
    squeeze = False
    if lazy:
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (n_particles, n_candidates, n_frequencies)):
            raise ValueError("lazy input requires positive n_particles/n_candidates/n_frequencies")
        n, m, k = n_particles, n_candidates, n_frequencies
        dev = torch.device("cpu" if device is None else device)
        if bounds is None:
            raise ValueError("lazy input requires known bounds for all contributions")
        loader = contributions
    else:
        x = torch.as_tensor(contributions)
        if x.is_complex():
            raise ValueError("contributions must be real")
        squeeze = x.ndim == 2
        if squeeze:
            x = x[None]
        if x.ndim != 3 or not min(x.shape) or not bool(torch.isfinite(x).all()):
            raise ValueError("contributions must be finite nonempty [M,K] or [N,M,K]")
        x = x.double()
        n, m, k = x.shape
        dev = x.device
        def loader(particles, candidates, frequencies):
            return x[particles[:, None], candidates[:, None], frequencies[None]]
        if bounds is None:
            bounds = (x.amin(-1), x.amax(-1))
    if isinstance(top_b, bool) or not isinstance(top_b, int) or not 1 <= top_b <= m:
        raise ValueError("top_b must be an integer in [1,M]")
    if not 0 < float(delta) < 1:
        raise ValueError("delta must be in (0,1)")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("bounds must be a pair (lower,upper)")
    try:
        lo = torch.broadcast_to(torch.as_tensor(bounds[0], dtype=torch.float64, device=dev), (n, m))
        hi = torch.broadcast_to(torch.as_tensor(bounds[1], dtype=torch.float64, device=dev), (n, m))
    except RuntimeError as exc:
        raise ValueError("bounds must broadcast to [N,M]") from exc
    if not bool(torch.isfinite(lo).all()) or not bool(torch.isfinite(hi).all()) or not bool((lo <= hi).all()):
        raise ValueError("bounds must be finite with lower <= upper")
    if not lazy and (bool((x < lo[..., None]).any()) or bool((x > hi[..., None]).any())):
        raise ValueError("bounds do not contain all contributions")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    order = torch.randperm(k, generator=generator).to(dev)
    lower, upper = k*lo.clone(), k*hi.clone()
    sums = torch.zeros((n, m), dtype=torch.float64, device=dev)
    estimate = (lower+upper)/2
    counts = torch.zeros((n, m), dtype=torch.long, device=dev)
    retained = torch.ones((n, m), dtype=torch.bool, device=dev)
    for begin in range(0, k, batch_size):
        # Rows already reduced to B certified survivors need no further work.
        active = retained & (retained.sum(-1, keepdim=True) > top_b)
        pairs = active.nonzero()
        if not len(pairs):
            break
        p, c = pairs[:, 0], pairs[:, 1]
        end = min(begin+batch_size, k)
        frequency = order[begin:end]
        values = torch.as_tensor(loader(p, c, frequency), device=dev, dtype=torch.float64)
        if values.shape != (len(pairs), len(frequency)) or not bool(torch.isfinite(values).all()):
            raise ValueError("loader must return finite [active_pairs,sampled_frequencies]")
        if bool((values < lo[p, c, None]).any()) or bool((values > hi[p, c, None]).any()):
            raise ValueError("observed contribution violates the supplied bounds")
        sums[p, c] += values.sum(-1)
        counts[p, c] = end
        mean = sums[p, c]/end
        estimate[p, c] = k*mean
        numerical = 32*torch.finfo(torch.float64).eps*k*end*torch.maximum(lo[p, c].abs(), hi[p, c].abs())
        if end == k:
            l, u = sums[p, c]-numerical, sums[p, c]+numerical
        else:
            radius = (hi[p, c]-lo[p, c])*math.sqrt(math.log(math.pi**2*n*m*end**2/(3*float(delta)))/(2*end))
            l, u = k*(mean-radius)-numerical, k*(mean+radius)+numerical
            # Known support of the unseen finite population is an additional
            # deterministic bound, useful late in a sampling pass.
            l = torch.maximum(l, sums[p, c]+(k-end)*lo[p, c]-numerical)
            u = torch.minimum(u, sums[p, c]+(k-end)*hi[p, c]+numerical)
        lower[p, c] = torch.maximum(lower[p, c], l)
        upper[p, c] = torch.minimum(upper[p, c], u)
        retained &= _prune_interval_mask(lower, upper, top_b)
    result = dict(retained=retained, lower=lower, upper=upper,
                  score_estimates=estimate, evaluated_frequencies=counts,
                  fully_evaluated=counts == k, frequency_order=order,
                  evaluated_terms=int(counts.sum()), exhaustive_terms=n*m*k,
                  delta=float(delta), method="random_permutation_hoeffding")
    if squeeze:
        for key in ("retained", "lower", "upper", "score_estimates", "evaluated_frequencies", "fully_evaluated"):
            result[key] = result[key][0]
    return result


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
    Complex64/float32 on CUDA or ROCm uses one launch for all 16/64 cubic
    corners.  FP64 and CPU continue through the reference implementation.
    ``chunk_size`` is accepted for the common dispatch interface; the fused
    launch does not materialize intermediate stencil arrays and needs no
    point chunks.  FMA fusion is disabled to match the reference arithmetic.
    """
    if (triton is None or spectrum.device.type != "cuda" or points.device != spectrum.device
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


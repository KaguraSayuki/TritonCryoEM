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

import numpy as np
import torch

from ._refinement_common import fp64_device
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as libdevice
except ImportError:  # CPU-only installations remain usable.
    triton = None

from ._polar_extras import (
    PolarTranslationFTK,
    _prune_interval_mask,
    _score_dense,
    anytime_confidence_sequence_prune,
    score_shared_rotations_fp16_gemm,
    subspace_gaussian_prune,
)
from ._polar_grid import (
    GumbelPoseSummary,
    PolarRingGrid,
    _PreparedPolarObservations,
    _complex_harmonic_mm,
    _gather_half,
    _gather_half_triton,
    _interpolation_weights,
    _oversampled_half,
    _pad_half,
    _philox_gumbel,
    _resample_particles,
    _resample_shifted_particles,
    _resample_volume,
    _shift_fft_batch,
    _validate_half,
    gumbel_ht_weights,
)
from ._polar_kernels import (
    _cartesian_polar_products,
    _fused_dft_summary,
    _half_mm,
    _packed_complex_half_mm,
    _phase_polar_inputs_gpu,
    _power2_row_scale,
    _prepare_dynamic_harmonics,
    _prepare_static_harmonics,
    _quadrant_coefficients,
    _scaled_mm,
    _static_harmonic_mm,
    _validate_online_gpu,
    _weighted_polar_inputs_gpu,
)
if triton is not None:
    from ._polar_grid import (
        _polar_half_gather_kernel,
        _polar_interp_weight,
        _polar_modulo,
    )
    from ._polar_kernels import (
        _cartesian_fold_energy_kernel,
        _polar_dft_topk_kernel,
        _polar_energy_pack_kernel,
        _polar_fold_pack_kernel,
        _polar_gumbel,
        _polar_gumbel_replay_kernel,
        _polar_half_mm_kernel,
        _polar_pack_complex_kernel,
        _polar_phase_inputs_kernel,
        _polar_refine_rows_kernel,
        _polar_split_reduce_kernel,
        _polar_static_mm_kernel,
        _polar_summary_reduce_kernel,
        _polar_synthesize_rows,
        _polar_unpack_complex_kernel,
        _polar_validate_kernel,
        _polar_weighted_inputs_kernel,
    )

_VENDOR_HALF_MM_SUPPORT = {}

__all__ = ["PolarRingGrid", "PolarRingScorer", "PolarTranslationFTK",
           "GumbelPoseSummary", "gumbel_ht_weights",
           "score_so3_polar_ring_fft", "score_so3_polar_online_lse", "score_shared_rotations_fp16_gemm",
           "subspace_gaussian_prune", "anytime_confidence_sequence_prune"]


class PolarRingScorer:
    """Cache one S² slice bank and correlate both astigmatic likelihood terms.

    One complex FFT folds positive/negative modes into the real/imaginary
    component selected by each template harmonic's Friedel parity. Energy is formed after the explicit
    |j|<=L projection, in FP32 or FP64. Correlation uses G(phi+alpha), consistent
    with R_v Rz(alpha). Energy is evaluated once and reused for all shifts/FTK
    modes. Cost is O(N Q V Nr Nphi), O(L^4) per particle/shift for V~L², Nr~L.
    """

    @classmethod
    def from_2d_templates(cls, templates_2d_rfft, *, grid=None,
                          matrix_dtype=torch.float16, oversample=2,
                          interpolation="cubic", active_radius=None,
                          active_bandlimit=None):
        """Build the same polar WMMA banks directly from 2D class averages."""
        from .class2d import scorer_from_2d_templates
        return scorer_from_2d_templates(templates_2d_rfft,grid=grid,
            matrix_dtype=matrix_dtype,oversample=oversample,
            interpolation=interpolation,active_radius=active_radius,
            active_bandlimit=active_bandlimit,scorer_type=cls)

    def __init__(self, volume, base_rotations=None, grid=None, *, n_views=32,
                 oversample=2, interpolation="cubic", matrix_dtype=None,
                 active_radius: float | None = None,
                 active_bandlimit: int | None = None,
                 use_fused_builder: bool = True, oversampled_volume=None, view_group=None):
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
        self.view_search = None
        if view_group is not None:
            if base_rotations is not None or oversampled_volume is not None:
                raise ValueError("Automatic view reduction requires the original volume and no custom frames")
            from .polar_symmetry import polar_view_bank
            base_rotations, self.view_search = polar_view_bank(volume, view_group, n_views)
        frames = grid.fibonacci_frames(n_views) if base_rotations is None else torch.as_tensor(base_rotations,device=volume.device,dtype=volume.real.dtype)
        if frames.ndim != 3 or frames.shape[1:] != (3,3) or not len(frames) or not bool(torch.isfinite(frames).all()):
            raise ValueError("base_rotations must be finite nonempty [V,3,3]")
        eye = torch.eye(3,device=frames.device,dtype=frames.dtype)
        if not torch.allclose(frames@frames.transpose(-1,-2),eye.expand_as(frames),atol=2e-5,rtol=2e-5) or not bool((torch.linalg.det(frames.detach().cpu())>0).all()):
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
        wide = fp64_device(self.grid.coords.device)
        phase = (torch.arange(self.grid.bandlimit+1,device=wide,dtype=torch.float64)[:,None]
                 *torch.arange(self.grid.n_phi,device=wide,dtype=torch.float64)[None]
                 *(2*math.pi/self.grid.n_phi))
        self._synthesis_basis = torch.cat((torch.ones_like(phase[:1]),
            2*phase[1:].cos(),-2*phase[1:].sin()),0).float().to(self.grid.coords.device).contiguous()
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

    def _energy_from_harmonics(self, a, vlo=0, vhi=None, *, half_only=False):
        g = self.grid
        coeff = _static_harmonic_mm(a,self._energy_bank,self.matrix_dtype,vlo,vhi).permute(1,2,0)
        half = torch.fft.irfft(coeff,n=g.n_phi//2,dim=-1)*(math.pi/g.n_phi)
        return half.contiguous() if half_only else torch.cat((half,half),dim=-1)

    def _prepare_energy_harmonics(self, rings, *, folded=False):
        g = self.grid
        # DFT_{2H}(b)[2j] = DFT_H(b[:H] + b[H:])[j], including DC.
        step = 1 if folded else 2
        if (rings.is_cuda and triton is not None
                and (rings.dtype == torch.float32 or (folded and rings.dtype == torch.float64))
                and self.matrix_dtype in (torch.float16,torch.bfloat16,torch.float32)):
            fft = torch.fft.rfft(rings,dim=-1)
            n,r,a = fft.shape
            h = self._energy_bank["packed"].shape[0]
            packed = torch.empty((h,n,2*r),device=rings.device,dtype=self.matrix_dtype)
            scales = torch.empty((h,n),device=rings.device,dtype=torch.float32)
            _polar_energy_pack_kernel[(h*n,)](torch.view_as_real(fft),g.radial_weights,
                packed,scales,n,r,a,torch.finfo(self.matrix_dtype).tiny,
                1. if self.matrix_dtype==torch.bfloat16 else 16384.,triton.next_power_of_2(r),step)
            return {"packed":packed,"scale":scales,"shape":(h,n,r)}
        h = self._energy_bank["packed"].shape[0]
        eh = torch.fft.rfft(rings,dim=-1)[...,:step*h:step]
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
        """Return centered [N,V,A] or [N,Q,V,A] area-quadrature scores."""
        return _score_dense(self, particles, ctf_params, shifts=shifts, weights=weights,
                            ctf=ctf, translation_ftk=translation_ftk, particle_rings=particle_rings,
                            shift_chunk_size=shift_chunk_size, return_diagnostics=return_diagnostics)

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
                             shift_chunk_size=None, fold_energy=False, real_fft=False,
                             stencil_count=1):
        """Snapshot volume-independent, active particle/CTF/shift harmonics.

        The returned object owns packed input coefficients and scales, without
        retaining raw particles, CTF, shifts, weights or pose scores. It may be
        reused across reference updates with the SAME unmodified grid object
        and matrix_dtype. Changing any observation or its weights/shifts/CTF
        requires an explicit new preparation; later source-tensor mutations
        do not change this snapshot. Preparation is inference-only.
        Explicit shifts correct raw Cartesian spectra before resampling;
        supplied particle_rings retain ring-space phase correction.
        Eligible AMD inputs use compensated WMMA for shifted cross terms;
        unsupported inputs fall back to the standard resampling path.
        fold_energy pairs opposite weighted CTF powers before the angular
        FFT. Both weights are used even when the CTF is centrosymmetric.
        Real FP32 Cartesian CTFs on Triton use FP64 for this sum and FFT.
        Later matrix quantization can outweigh the gain, so it is opt-in.
        real_fft uses one real FFT for the even-real and odd-imaginary
        angular harmonics of eligible shifted WMMA observations.
        With stencil_count > 1, return a tuple of independent Cartesian
        shift stencils with local shift IDs. Share validation, CTF and
        energy harmonics within this call. Each stencil must fill one tile.
        """
        from .ab_initio import evaluate_ctf
        if type(real_fft) is not bool:
            raise ValueError("real_fft must be a bool")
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
        cartesian_shifts = particle_rings is None and shifts is not None
        if type(stencil_count) is not int or stencil_count < 1:
            raise ValueError("stencil_count must be a positive integer")
        if stencil_count > 1:
            if (not cartesian_shifts or q % stencil_count or
                    shift_chunk_size not in (None, q//stencil_count)):
                raise ValueError("expected equal Cartesian stencils, one per shift tile")
            shift_chunk_size = q//stencil_count
        if shift_chunk_size is None:
            shift_chunk_size = min(q,max(1,(768*1024**2)//max(1,n*g.n_rings*nangles*32)))
        if cartesian_shifts:
            a, b = _cartesian_polar_products(c,w,fold_energy)
        elif (y.is_cuda and triton is not None and y.dtype == torch.complex64
                and c.dtype in (torch.float32,torch.complex64) and w.dtype==torch.float32):
            a,b = _weighted_polar_inputs_gpu(y,c,w)
        else:
            a, b = w*c.conj()*y, w*c.abs().square()
        # Particle FFTs and dynamic radial packing are invariant across view
        # tiles. Cache only active coefficients, never the full phased rings.
        dynamic_cross = []
        energy_harmonics = None
        if n:
            if fold_energy and not cartesian_shifts:
                b0,b1 = b.chunk(2,-1)
                b = b0+b1
            energy_harmonics = self._prepare_energy_harmonics(b,folded=fold_energy)
            if (
                cartesian_shifts
                and gpu_validation
                and torch.version.hip
                and self.matrix_dtype == torch.float16
                and particles.dtype == torch.complex64
                and a.dtype == torch.float32
                and g.coords.dtype == torch.float32
                and g.box_size == 128
                and particles.shape[1:] == (128,65)
                and self.oversample == 2
                and self.interpolation == "cubic"
                and g.radius < 62
                and 9 <= q <= 1089
                and getattr(
                    torch.cuda.get_device_properties(particles.device),
                    "gcnArchName", ""
                ).split(':')[0] == 'gfx1201'
            ):
                from ._polar_shift_wmma import prepare_shifted_cross
                if stencil_count == 1:
                    dynamic_cross = prepare_shifted_cross(
                        particles,a.contiguous(),g,ss,shift_chunk_size,real_fft=real_fft
                    )
                else:
                    from ._polar_shift_wmma import _stencil_products
                    axes = _stencil_products(ss, stencil_count)
                    for j, block in enumerate(ss.chunk(stencil_count,-2)):
                        tiles = prepare_shifted_cross(particles,a.contiguous(),g,block.contiguous(),
                                                      shift_chunk_size,real_fft=real_fft,_axes=axes[j])
                        if len(tiles) != 1 or tiles[0][:2] != (0,shift_chunk_size):
                            dynamic_cross.clear()
                            break
                        dynamic_cross.append((j*shift_chunk_size,(j+1)*shift_chunk_size,tiles[0][2]))
            pending = 0 if dynamic_cross else q
            for qlo in range(0,pending,shift_chunk_size):
                qhi = min(qlo+shift_chunk_size,q)
                s = ss[...,qlo:qhi,:]
                if cartesian_shifts:
                    phased = _resample_shifted_particles(
                        particles,s,g,self.oversample,self.interpolation)
                    phased = a[:,None]*phased
                else:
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
        if stencil_count > 1:
            signature = self._observation_grid_signature()
            width = q//stencil_count
            return tuple(_PreparedPolarObservations(weakref.ref(g),signature,
                         self.matrix_dtype,y.dtype,y.device,n,width,width,energy_harmonics,
                         ((0,width,dynamic_cross[j][2]),) if n else ())
                         for j in range(stencil_count))
        return _PreparedPolarObservations(weakref.ref(g),self._observation_grid_signature(),
            self.matrix_dtype,y.dtype,y.device,n,q,shift_chunk_size,
            energy_harmonics,tuple(dynamic_cross))

    @torch.no_grad()
    def score_online_lse(self, particles, ctf_params=None, *, shifts=None,
                         weights=None, ctf=None, particle_rings=None, topk=16,
                         temperature=1.0, shift_chunk_size=None, view_chunk_size=None,
                         return_diagnostics=False, prepared_observations=None,
                         profile_stages=False, lse_only=False, shift_log_prior=None,
                         gumbel_seed: int | None = None, return_pose_marginals=False,
                         row_topk_group=None, mirror_cosine=False, fold_energy=False,
                         quadrant_synthesis=None, real_fft=False, coeff_storage=None,
                         _stencil_energy=None):
        """Stream direct-shift scores into a :class:`PoseShardSummary`.

        IDs use ``((q * V) + v) * Nphi + alpha``, exactly the flattened
        ``score(..., shifts=shifts)`` order. Scores are centered log weights;
        pass inverse physical variance in ``weights`` (or a scalar variance
        as ``temperature``). Ties prefer smaller global IDs.
        GPU FP16/FP32 Top-K<=16 uses fused WMMA Fourier synthesis, energy,
        FP32 LSE and Top-K with FP64/int64 public outputs. The
        portable path retains only one [N,Qchunk,Vchunk,Nphi] score block.
        Direct shifts avoid storing a full FTK reconstruction or pose tensor.
        ``shift_log_prior`` is an additive [Q] or [N,Q] log prior, applied
        AFTER likelihood temperature scaling. It is not implicitly normalized.
        With return_pose_marginals, also return unperturbed angle log-sums
        [N,Q,V] alongside the summary. No dense angle array is kept.
        A ``gumbel_seed`` returns a GumbelPoseSummary with K distinct samples,
        K+1 priority threshold and stable FP64 Horvitz--Thompson weights. LSE
        always sums the UNPERTURBED scores. Philox counters use particle row
        and global pose ID, independently of shift/view chunking. One full
        WMMA synthesis pass is followed only by bounded collision-row refill;
        retaining only two angles per row without this refill is not exact.
        Default to quadrant synthesis with up to 8 logical view chunks
        on gfx1201 (FP16, 64 harmonics, 256 angles, deterministic K=16).
        An explicit row_topk_group of 1, 2, 4, 8 or 16 selects row
        reduction alone unless a synthesis mode is also specified.
        This batches up to that many logical view chunks per launch while
        preserving their LSE reduction order. Only 16 selected rows per
        particle and logical chunk need temporary angle scores for replay.
        With row selection and Triton FP fusion enabled, mirror_cosine=True
        shares the FP32 cosine prefix of reflected angles in the first pass.
        quadrant_synthesis=True instead splits the harmonics by parity,
        reconstructs all four quadrants and replays 16 rows per physical
        tile. This changes FP32 addition order and can affect close ties.
        Optional coeff_storage="fp16" requires this path.
        Compress only the cross coefficients between the two WMMA kernels.
        Accumulations remain FP32.
        Unsupported cases fall back. Zero keeps the original implementation.
        Pass prepare_observations(...) via prepared_observations to reuse
        volume-independent FFT/packing work; omit all other observation inputs.
        Set fold_energy=True during preparation to run a half-length energy
        FFT. Both fold_energy and real_fft are passed to uncached preparation.
        The ordinary path still includes that preparation on every call.
        This inference-only helper disables autograd so earlier chunks can be freed.

        MPS retains the FP64 summary on the CPU. Optional row marginals
        stay on the input device at the input real precision.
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
        if gumbel_seed is not None and (isinstance(gumbel_seed,bool)
                or not isinstance(gumbel_seed,int) or not 0 <= gumbel_seed < 2**63):
            raise ValueError("gumbel_seed must be an integer in [0,2**63)")
        if gumbel_seed is not None and lse_only:
            raise ValueError("gumbel_seed requires sampled poses, not lse_only")
        if quadrant_synthesis is None:
            quadrant_synthesis = row_topk_group is None and not mirror_cosine
        if row_topk_group is None:
            row_topk_group = 8
        if type(row_topk_group) is not int or row_topk_group not in (0,1,2,4,8,16):
            raise ValueError("row_topk_group must be 0, 1, 2, 4, 8 or 16")
        if type(mirror_cosine) is not bool:
            raise ValueError("mirror_cosine must be a bool")
        if type(quadrant_synthesis) is not bool or (quadrant_synthesis and mirror_cosine):
            raise ValueError("quadrant_synthesis must be a bool and excludes mirror_cosine")
        sample_topk = topk
        if gumbel_seed is not None:
            topk += 1
        cached_observations = prepared_observations is not None
        # Skip empty GPU event pairs for cached observations.
        prep_start = None if cached_observations else begin_stage()
        if prepared_observations is None:
            prepared = self.prepare_observations(particles,ctf_params,shifts=shifts,
                weights=weights,ctf=ctf,particle_rings=particle_rings,
                shift_chunk_size=shift_chunk_size,fold_energy=fold_energy,real_fft=real_fft)
        else:
            if real_fft:
                raise ValueError("set real_fft when preparing observations")
            if fold_energy:
                raise ValueError("set fold_energy when preparing observations")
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
        # Keep FP64 pose summaries and Philox replay together on the CPU for MPS.
        # The projection, FFT and harmonic contractions remain on the GPU.
        wide = fp64_device(device)
        row_lse = (torch.empty((n,q,v), device=device, dtype=torch.float64
                     if prepared.input_dtype == torch.complex128 else torch.float32)
                   if return_pose_marginals else None)
        log_prior = None
        if shift_log_prior is not None:
            log_prior = torch.as_tensor(shift_log_prior, device=device,
                                       dtype=torch.float64 if prepared.input_dtype == torch.complex128 else torch.float32)
            if log_prior.shape not in ((q,), (n,q)) or not bool(torch.isfinite(log_prior).all()):
                raise ValueError("shift_log_prior must be finite [Q] or [N,Q]")
            log_prior = log_prior.expand(n,q).to(wide)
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
                 and topk <= (17 if gumbel_seed is not None else 16)
                 and 16 <= nangles <= 512 and nangles & (nangles-1) == 0
                 and q*v*nangles < 2**31)
        if n == 0:
            width = 0 if lse_only else min(topk,q*v*nangles)
            summary = PoseShardSummary(torch.empty((0,width),device=wide,dtype=torch.float64),
                torch.empty((0,width),device=wide,dtype=torch.int64),
                torch.empty((0,),device=wide,dtype=torch.float64))
        else:
            summary = None
        compact_merge = fused and (math.ceil(v/view_chunk_size)*len(dynamic_cross)>1)
        row_mode = (row_topk_group > 0 and n > 0 and compact_merge and not lse_only
                    and gumbel_seed is None and topk == 16 and self.matrix_dtype == torch.float16
                    and g.bandlimit == 63 and nangles == 256 and v % view_chunk_size == 0
                    and view_chunk_size % 64 == 0 and torch.version.hip is not None
                    and getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
                        .split(":")[0] == "gfx1201")
        group = 1
        if row_mode:
            from ._polar_row_topk import row_summary
            # The dominant temporary is complex64 [64,N*Qchunk,views].
            # Bound its size and the int32 address range of the fused kernels.
            per_chunk = n*view_chunk_size*(min(q,shift_chunk_size)*524+1024)
            while (group < row_topk_group and v % (view_chunk_size*group*2) == 0
                   and per_chunk*group*2 <= 2**30):
                group *= 2
            row_mode = per_chunk <= 2**30
            if row_mode:
                row_basis = F.pad(self._synthesis_basis.half(), (0,0,0,1))
        quadrant = bool(row_mode and quadrant_synthesis)
        if coeff_storage is not None:
            if not quadrant or coeff_storage != "fp16":
                raise ValueError("coeff_storage requires fp16 and active quadrant synthesis")
        mirror = bool(row_mode and mirror_cosine and getattr(
            getattr(getattr(triton, "knobs", None), "language", None), "default_fp_fusion", False))
        physical_views = group * view_chunk_size
        compact_summaries = []
        chunks, peak_scores = 0, 0
        # Bound outstanding ROCm work (including temporary GEMM allocations).
        # A fence changes neither pose enumeration nor the reduction order.
        queue_interval = 16
        drain_queue = (device.type == "cuda" and torch.version.hip is not None
                       and math.ceil(v/view_chunk_size)*len(dynamic_cross) > queue_interval)
        queue_flushes = 0
        for vlo in range(0,v,physical_views) if n else ():
            vhi = min(vlo+physical_views,v)
            radial_start = begin_stage()
            # Only share one complete half-period tile within a four-peak batch.
            # Never retain streamed views or cache across changes of reference.
            share = _stencil_energy is not None and quadrant and vhi-vlo == v
            if share and _stencil_energy:
                bank, source, energy = _stencil_energy
                if bank is not self._energy_bank or source is not energy_harmonics:
                    raise ValueError("Only stencils of the same batch and reference can share energy")
            else:
                energy = self._energy_from_harmonics(energy_harmonics,vlo,vhi,half_only=quadrant)
                if share:
                    _stencil_energy.extend((self._energy_bank, energy_harmonics, energy))
            end_stage("energy_and_radial_gemm_ms",radial_start)
            for qlo,qhi,harmonics in dynamic_cross:
                radial_start = begin_stage()
                ra = rb = None
                if coeff_storage is None:
                    raw = _static_harmonic_mm(harmonics,self._cross_bank,self.matrix_dtype,vlo,vhi)
                    coeff = raw.permute(1,2,0).reshape(n,qhi-qlo,vhi-vlo,g.bandlimit+1)
                else:
                    raw,ra,rb = _quadrant_coefficients(harmonics,self._cross_bank,vlo,vhi,coeff_storage)
                    coeff = raw.permute(1,2,0,3).reshape(n,qhi-qlo,vhi-vlo,64,2)
                end_stage("energy_and_radial_gemm_ms",radial_start)
                if row_mode:
                    local = row_summary(coeff,energy,row_basis,temperature,qlo,vlo,v,
                        view_chunk_size,log_prior,
                        None if row_lse is None else row_lse[:,qlo:qhi,vlo:vhi],stage_events,
                        mirror=mirror, quadrant=quadrant, ra=ra, rb=rb)
                    peak_scores = n*(1 if quadrant else group)*topk*nangles
                elif fused:
                    local = _fused_dft_summary(coeff,energy,self._synthesis_basis,
                        topk,temperature,qlo,vlo,v,g.n_phi,split_wmma=self.matrix_dtype==torch.float32,
                        lse_only=lse_only,stage_timings=stage_events,public_output=not compact_merge,
                        shift_log_prior=log_prior,gumbel_seed=gumbel_seed,
                        full_pose_count=q*v*nangles,
                        row_lse=None if row_lse is None else row_lse[:,qlo:qhi,vlo:vhi])
                else:
                    scores = torch.fft.irfft(coeff,n=nangles,dim=-1)*(2*math.pi/nangles)-.5*energy[:,None]
                    scores = scores.to(wide).double()/temperature
                    if log_prior is not None:
                        scores += log_prior[:,qlo:qhi,None,None]
                    if row_lse is not None:
                        row_lse[:,qlo:qhi,vlo:vhi] = scores.logsumexp(-1).to(row_lse.dtype).to(device)
                    ids = ((torch.arange(qlo,qhi,device=wide)[:,None,None]*v
                            +torch.arange(vlo,vhi,device=wide)[None,:,None])*nangles
                           +torch.arange(nangles,device=wide)[None,None,:]).flatten()
                    if lse_only:
                        local = PoseShardSummary(scores.new_empty((n,0),dtype=torch.float64),
                            torch.empty((n,0),device=wide,dtype=torch.int64),
                            scores.flatten(1).logsumexp(1))
                    elif gumbel_seed is not None:
                        lse = scores.flatten(1).logsumexp(1)
                        counters = torch.arange(n,device=wide)[:,None]*(q*v*nangles)+ids[None,:]
                        perturbed = scores.flatten(1)+_philox_gumbel(gumbel_seed,counters)
                        selected = PoseShardSummary.from_scores(perturbed,topk,global_indices=ids)
                        local = PoseShardSummary(selected.top_scores,selected.top_indices,lse)
                    else:
                        local = PoseShardSummary.from_scores(scores.flatten(1),topk,
                                    global_indices=ids)
                    peak_scores = max(peak_scores,scores.numel())
                    del scores
                merge_start = begin_stage()
                if compact_merge:
                    # A final shard may contain fewer poses than K+1 (e.g.
                    # A=16, one remaining shift, requested stochastic K=16).
                    # Keep the merge width uniform without inventing candidates.
                    if not row_mode and local[0].shape[1] < topk:
                        padding = topk-local[0].shape[1]
                        local = (F.pad(local[0], (0,padding), value=-float("inf")),
                                 F.pad(local[1], (0,padding), value=torch.iinfo(torch.int32).max),
                                 local[2])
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
                if drain_queue and chunks % queue_interval == 0:
                    torch.cuda.synchronize(device)
                    queue_flushes += 1
        if drain_queue and chunks % queue_interval:
            torch.cuda.synchronize(device)
            queue_flushes += 1
        if compact_summaries:
            merge_start = begin_stage()
            # Keep all intermediate chunk summaries FP32/INT32. Only the
            # final global summary is widened to the distributed API types.
            cs,ci,cz = (torch.stack([part[j] for part in compact_summaries],1).contiguous()
                        for j in range(3))
            if row_mode:
                # Restore view-major, shift-minor order before the LSE merge.
                def unpack(t):
                    return (t.unflatten(1, (-1, len(dynamic_cross))).transpose(2,3)
                            .flatten(1,3).contiguous())
                cs,ci,cz = map(unpack, (cs,ci,cz))
            width = cs.shape[-1]
            nz = cs.shape[1]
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
        if gumbel_seed is not None:
            # Recover each winning unperturbed score by replaying only O(NK)
            # Philox counters; never revisit the full pose score grid.
            count = min(sample_topk,q*v*nangles)
            perturbed = summary.top_scores[:,:count]
            indices = summary.top_indices[:,:count].contiguous()
            counters = torch.arange(n,device=wide,dtype=torch.int64)[:,None]*(q*v*nangles)+indices
            if fused and n:
                noise = torch.empty(indices.shape,device=device,dtype=torch.float32)
                _polar_gumbel_replay_kernel[(triton.cdiv(indices.numel(),256),)](
                    indices,noise,gumbel_seed,q*v*nangles,count,indices.numel(),256)
            else:
                noise = _philox_gumbel(gumbel_seed,counters)
            unperturbed = perturbed.double()-noise.double()
            threshold = (summary.top_scores[:,count]-summary.lse if count < q*v*nangles
                         else torch.full_like(summary.lse,-torch.inf))
            ht = gumbel_ht_weights(unperturbed-summary.lse[:,None],threshold)
            normal = ht/ht.sum(-1,keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
            summary = GumbelPoseSummary(unperturbed,indices,summary.lse,perturbed,
                                       threshold,ht,normal)
        timings = {key:0. for key in ("particle_harmonic_prep_ms","energy_and_radial_gemm_ms",
                                     "dft_stage1_ms","flash_reduce_stage2_ms")}
        if stage_events is not None:
            torch.cuda.synchronize(device)
            for name,start,end in stage_events:
                timings[name] += start.elapsed_time(end)
        result = (summary, row_lse) if return_pose_marginals else summary
        if not return_diagnostics and not profile_stages:
            return result
        return result, {"objective":"polar_area_quadrature", "pose_count":q*v*nangles,
            "score_chunks":chunks, "peak_score_elements":peak_scores,
            "row_topk_group":group if row_mode else 0,
            "mirror_cosine":mirror,
            "quadrant_synthesis":quadrant,
            "coeff_storage":coeff_storage,
            "logical_score_chunks":chunks*group,
            "queue_flushes":queue_flushes,
            "output_elements":(summary.top_scores.numel()+summary.top_indices.numel()
                               +summary.lse.numel()+(0 if row_lse is None else row_lse.numel())),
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
            "lse_only":lse_only,"topk_exact_refinement":fused and not lse_only,
            "gumbel_sampling":gumbel_seed is not None,
            "gumbel_uniform_bits":52 if gumbel_seed is not None else None,
            "full_grid_synthesis_passes":1,"posterior_cdf_passes":0}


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



"""Dense polar scorer, FP16 shared-rotation GEMM, PolarTranslationFTK, and pruning bounds."""
from __future__ import annotations

import math

import numpy as np
import torch

from ._polar_grid import (
    _complex_harmonic_mm,
    _resample_particles,
    _resample_shifted_particles,
    _shift_fft_batch,
)
from ._polar_kernels import _half_mm, _power2_row_scale, _scaled_mm


def _score_dense(self, particles, ctf_params=None, *, shifts=None, weights=None, ctf=None,
          translation_ftk=None, particle_rings=None, shift_chunk_size=16,
          return_diagnostics=False):
    """Return centered [N,V,A] or [N,Q,V,A] area-quadrature scores.

    ``ctf`` and ``weights`` are broadcastable to [N,Nr,A] on these rings;
    CTF parameters [N,9] use the package convention. CTF is always detector
    fixed. ``particle_rings`` permits reuse across reference updates. FTK
    must use the identical coordinates, quadrature weights and shared shifts.
    Raw spectra with explicit shifts are corrected on the Cartesian grid
    before resampling; supplied particle_rings and FTK use ring-space phases.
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
    cartesian_shifts = particle_rings is None and shifts is not None and translation_ftk is None
    a = w*c.conj() if cartesian_shifts else w*c.conj()*y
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
    resampling_batches = int(particle_rings is None)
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
            if cartesian_shifts:
                phased = _resample_shifted_particles(
                    particles,s,g,self.oversample,self.interpolation)
                parts.append(cross(a[:,None]*phased))
                batch = _shift_fft_batch(particles.shape[1],self.oversample)
                resampling_batches += (len(y)*s.shape[-2]+batch-1)//batch
                continue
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
        "particle_resampling_batches":resampling_batches,
        "translation_phase_domain":"cartesian" if cartesian_shifts else "polar",
        "view_slice_banks":1,"energy_contractions":1,"translation_mode":mode,
        "translation_contractions":translation_ftk.rank if mode == "ftk" else shifts.shape[-2],
        "ftk_score_error_bound":ftk_bound,
        "ftk_bound_excludes":["FFT_roundoff","contraction_roundoff","reconstruction_roundoff",
                              "interpolation","quadrature","angular_projection"],
        "matrix_dtype":str(self.matrix_dtype)}
    return (result,diagnostics) if return_diagnostics else result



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
        h_svd = h.detach().cpu() if (h.is_cuda and getattr(torch.version, "hip", None)) else h
        u = torch.linalg.svd(h_svd, full_matrices=False).Vh[:rank].T.to(h.device) if rank else h.new_empty((d, 0))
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



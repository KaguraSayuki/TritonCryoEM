"""Noise-calibrated finite-grid inference and regularized sufficient statistics.

Variance means E[|complex Fourier noise|**2]. A full Hermitian Fourier grid
therefore uses -0.5 * sum(|residual|**2 / variance). FFT normalization is the
caller's responsibility. None of these routines infer a molecular symmetry.
"""
from __future__ import annotations

import math
import torch


def gaussian_shift_log_prior(shifts, sigma, *, mean=None, normalize=True):
    """Isotropic translation prior; final two dimensions are [poses, (dy,dx)]."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if shifts.shape[-1] != 2 or not torch.isfinite(shifts).all():
        raise ValueError("shifts must be finite (...,Q,2)")
    delta = shifts if mean is None else shifts - mean[..., None, :]
    value = -delta.square().sum(-1) / (2 * sigma**2)
    return value - value.logsumexp(-1, keepdim=True) if normalize else value


def spectral_map_update(volume, numerator, normal, prior_precision, *, rate=1.):
    """Damped diagonal MAP solve with a real objective ridge, not a floor.

For interpolating forward operators, ``normal`` is a row-sum majorizer, so
the corresponding gradient step must instead use ``regularized_gradient_step``.
Numerator/normal and the ridge must all have the same sum/mean convention.
"""
    if not 0 < rate <= 1:
        raise ValueError("rate must lie in (0,1]")
    if not torch.isfinite(prior_precision).all() or (prior_precision <= 0).any():
        raise ValueError("prior precision must be finite and strictly positive")
    if not torch.isfinite(normal).all() or (normal < 0).any():
        raise ValueError("normal must be finite and nonnegative")
    return volume.lerp(numerator / (normal + prior_precision), rate)


def regularized_gradient_step(volume, gradient, majorizer, prior_precision, *, rate=1.):
    """VMGD step: v <- v - eta*(data_gradient + lambda*v)/(F + lambda)."""
    if not 0 < rate <= 1:
        raise ValueError("rate must lie in (0,1]")
    if not torch.isfinite(prior_precision).all() or (prior_precision <= 0).any():
        raise ValueError("prior precision must be positive")
    if not torch.isfinite(majorizer).all() or (majorizer < 0).any():
        raise ValueError("majorizer must be nonnegative")
    return volume - rate * (gradient + prior_precision * volume) / (majorizer + prior_precision)


def strict_lowpass(volume, radius):
    """Exact zero above the cutoff; no taper extending into shared high frequencies."""
    d = volume.shape[0]
    if volume.shape != (d, d, d//2+1) or not 0 < radius < d/2:
        raise ValueError("expected a cubic rFFT and an interior positive radius")
    k = torch.fft.fftfreq(d, device=volume.device) * d
    z, y, x = torch.meshgrid(k, k, torch.arange(d//2+1, device=volume.device, dtype=k.dtype), indexing="ij")
    return volume * (x*x+y*y+z*z <= radius*radius)


def rotation_exp_map(vectors):
    """SO(3) exponential for axis-angle vectors, including the zero limit."""
    if vectors.shape[-1] != 3 or not torch.isfinite(vectors).all():
        raise ValueError("expected finite axis-angle vectors [...,3]")
    x, y, z = vectors.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(*vectors.shape[:-1],3,3)
    angle = vectors.norm(dim=-1)[...,None,None]
    eye = torch.eye(3,device=vectors.device,dtype=vectors.dtype)
    return eye + torch.sinc(angle/math.pi)*skew + .5*torch.sinc(angle/(2*math.pi)).square()*(skew@skew)


@torch.no_grad()
def metropolis_pose_updates(rotations, shifts, log_target, *, steps,
                            rotation_scale_radians, shift_scale_px, generator=None):
    """Reversible random-walk Metropolis transitions on SO(3) x R^2.

    ``log_target(R,S)`` must return log density relative to Haar x Lebesgue
    measure, including any translation prior. Isotropic Gaussian increments
    in the Lie algebra are inversion-symmetric, so proposal densities cancel.
    This preserves the target; a finite run from arbitrary initialization is
    NOT claimed to produce independent or equilibrium posterior samples.
    """
    if rotations.shape[:-2] != shifts.shape[:-1] or rotations.shape[-2:] != (3,3) or shifts.shape[-1] != 2:
        raise ValueError("rotations and shifts must have matching leading dimensions")
    if isinstance(steps,bool) or not isinstance(steps,int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if any(not math.isfinite(s) or s < 0 for s in (rotation_scale_radians,shift_scale_px)):
        raise ValueError("proposal scales must be finite and nonnegative")
    r,s = rotations.clone(),shifts.clone()
    value = log_target(r,s)
    if value.shape != s.shape[:-1] or not torch.isfinite(value).all():
        raise ValueError("initial log target must be finite and match pose dimensions")
    accepted = torch.zeros_like(value)
    for _ in range(steps):
        delta = torch.randn((*s.shape[:-1],3),device=r.device,dtype=r.dtype,generator=generator)*rotation_scale_radians
        rp = r@rotation_exp_map(delta)
        sp = s+torch.randn(s.shape,device=s.device,dtype=s.dtype,generator=generator)*shift_scale_px
        proposed = log_target(rp,sp)
        logu = torch.rand(value.shape,device=value.device,dtype=value.dtype,generator=generator).log()
        take = torch.isfinite(proposed)&(logu < proposed-value)
        r = torch.where(take[...,None,None],rp,r)
        s = torch.where(take[...,None],sp,s)
        value = torch.where(take,proposed,value)
        accepted += take
    return r,s,value,accepted/steps


def planar_rotation_stencil(d, angles):
    """Bilinear periodic Fourier sampling P(k)=F(R k), and its exact adjoint stencil."""
    k = torch.fft.fftfreq(d, device=angles.device, dtype=angles.dtype) * d
    y, x = torch.meshgrid(k, k, indexing="ij")
    co, si = angles.cos()[:, None, None], angles.sin()[:, None, None]
    xx, yy = co*x-si*y, si*x+co*y
    bx, by = xx.floor().long(), yy.floor().long()
    tx, ty = xx-bx, yy-by
    indices, weights = [], []
    for ey in (0, 1):
        for ex in (0, 1):
            indices.append((((by+ey) % d)*d+(bx+ex) % d).flatten(1))
            weights.append(((tx if ex else 1-tx)*(ty if ey else 1-ty)).flatten(1))
    return torch.stack(indices, -1), torch.stack(weights, -1)


def rotate_fourier_classes(classes, stencil):
    """Return [classes*angles,D,D] in class-major order."""
    indices, weights = stencil
    d = classes.shape[-1]
    return (classes.flatten(1)[:, indices] * weights).sum(-1).reshape(-1, d, d)


def adjoint_rotate_statistics(numerator, normal, stencil, n_classes):
    """Adjoint of the same interpolator, plus its nonnegative row-sum majorizer."""
    indices, weights = stencil
    d, a = numerator.shape[-1], len(indices)
    num = numerator.new_zeros((n_classes, d*d))
    den = normal.new_zeros((n_classes, d*d))
    index = indices.flatten()[None].expand(n_classes, -1)
    num.scatter_add_(1, index, (numerator.reshape(n_classes, a, d*d, 1)*weights).flatten(1))
    den.scatter_add_(1, index, (normal.reshape(n_classes, a, d*d, 1)*weights).flatten(1))
    return num.reshape(n_classes, d, d), den.reshape(n_classes, d, d)


def _planar_inner(left, right):
    """Sum short real dot products in float64 to limit large-K reduction error."""
    if left.dtype == torch.float64:
        return left @ right.T
    # Each batch covers 128 or 256 contiguous real frequency components.
    width = 256 if left.shape[1] % 256 == 0 else 128
    if left.shape[1] % width:
        return (left @ right.T).double()
    a = left.reshape(len(left), -1, width).transpose(0, 1)
    b = right.reshape(len(right), -1, width).permute(1, 2, 0)
    return torch.bmm(a, b).sum(0, dtype=torch.float64)


def _planar_direct(images, ctf, templates, precision, flat_shift, shift_log_prior,
                   template_chunk, class_log_prior, n_angles, gemm_dtype):
    """Small-Q path. Integrate translations by contracting a shared shifted image bank."""
    b, d, _ = images.shape
    m, q = len(templates), len(flat_shift)
    n_classes = m // n_angles
    y, c, w = images.to(torch.complex128), ctf.double(), precision.double()
    cp = (c.new_full((n_classes,), -math.log(n_classes))
          if class_log_prior is None else class_log_prior.double())
    tp = cp.repeat_interleave(n_angles) - math.log(n_angles)
    # Integer shifts allow periodic reduction before evaluating the phase.
    flat_shift = flat_shift.to(y.device)
    k = torch.arange(d, device=y.device)
    roots = torch.exp((2j * math.pi / d) * k.double())
    iy = (flat_shift // d)[:, None] * k
    ix = (flat_shift % d)[:, None] * k
    phase = roots[(iy[:, :, None] + ix[:, None, :]) % d]
    aligned = torch.view_as_real((y*c)[:, None] * phase).reshape(b*q, -1).to(gemm_dtype)
    csq = c.square().flatten(1).to(gemm_dtype)
    scores = c.new_empty((b, m, q))
    for lo in range(0, m, template_chunk):
        sl = slice(lo, lo + template_chunk)
        t = torch.view_as_real(templates[sl].resolve_conj()).double()
        tw = (t*w[..., None]).flatten(1).to(gemm_dtype)
        cross = _planar_inner(aligned, tw).reshape(b, q, -1).transpose(1, 2)
        energy = _planar_inner(csq, (t.square().sum(-1) * w).flatten(1).to(gemm_dtype))
        scores[:, sl] = cross - .5*energy[..., None] + tp[sl, None] + shift_log_prior[..., None, :]
    z = scores.flatten(1).logsumexp(1)
    prob = scores.flatten(1).softmax(1).view_as(scores)
    masses = prob.sum(-1)
    numerator, normal = torch.empty_like(templates), torch.empty_like(templates.real)
    y2 = torch.view_as_real(y.resolve_conj()).square().sum(-1)
    residual = y2.sum(0)
    # U and V are unweighted. The residual also needs frequencies where w=0.
    for lo in range(0, m, template_chunk):
        sl = slice(lo, lo + template_chunk)
        t = torch.view_as_real(templates[sl].resolve_conj()).double()
        p = prob[:, sl].transpose(0, 1).reshape(len(t), b*q)
        u = (p.to(gemm_dtype) @ aligned).reshape_as(t).double()
        v = (masses[:, sl].T.to(gemm_dtype) @ csq).reshape(len(t), d, d).double()
        numerator[sl] = torch.view_as_complex(u)*w
        normal[sl] = v*w
        residual += (t.square().sum(-1)*v - 2*(t*u).sum(-1)).sum(0)
    best = prob.flatten(1).argmax(1)
    dtype = images.real.dtype
    evidence = z - .5*(y2*w).sum((-2, -1))
    return dict(numerator=numerator, normal=normal,
                residual_power_sum=residual.to(dtype),
                log_evidence=evidence.to(torch.promote_types(dtype, precision.dtype)),
                shift_probabilities=prob.sum(1).to(dtype),
                class_probabilities=masses.reshape(b, n_classes, n_angles).sum(-1).to(dtype),
                map_template=best//q, map_shift=best % q,
                entropy=torch.special.entr(prob).sum((1, 2)).to(dtype),
                mass=prob.sum((1, 2)).to(dtype))


@torch.no_grad()
def planar_em_statistics(images, ctf, templates, precision, shift_indices, shift_log_prior,
                         *, template_chunk=32, class_log_prior=None, n_angles=1, method="auto"):
    """Exact full finite-grid SO(2) x translation E-step, with no Top-K truncation.

Inputs are full Hermitian Fourier grids [B,D,D], templates [K*A,D,D],
precision [D,D] (zero outside the data cutoff), integer FFT translation
indices [Q,2], and normalized shift log priors [Q] or [B,Q].
Returns sufficient statistics in rotated-template coordinates. The default
``auto`` uses ``direct`` on gfx1201 for FP32 batches with B=32, D=128,
Q<=9 and chunks of 32 templates. Other cases use ``fft``, which integrates
translation mixtures using a second FFT. For small Q,
``direct_fp64`` uses a pair of real FP64 matrix products with a shared
shifted image bank, requiring O(B Q D²) extra workspace independent of M.
``direct`` uses the input precision for matrix products and FP64 for the
phase, block sums, posterior, and residual. Outputs retain the original
dtypes. All methods integrate every shift.
"""
    b, d, _ = images.shape
    m, q = len(templates), len(shift_indices)
    if images.shape != ctf.shape or images.shape[-2:] != (d, d):
        raise ValueError("images and ctf must have matching square grids")
    if m % n_angles or template_chunk < 1:
        raise ValueError("invalid angle count or template chunk")
    if precision.shape != (d, d) or (precision < 0).any() or not torch.isfinite(precision).all():
        raise ValueError("precision must be finite nonnegative [D,D]")
    if shift_indices.shape != (q, 2) or q == 0:
        raise ValueError("shift_indices must be nonempty [Q,2]")
    flat_shift = (shift_indices[:, 0] % d)*d+shift_indices[:, 1] % d
    if len(torch.unique(flat_shift)) != q:
        raise ValueError("translation grid contains duplicate periodic positions")
    if method == "auto":
        # Bound shifted-bank storage and avoid reduced-precision GEMM dispatch.
        use_direct = (
            b == 32 and d == 128 and q <= 9 and min(m, template_chunk) == 32
            and images.dtype == templates.dtype == torch.complex64
            and ctf.dtype == precision.dtype == torch.float32
            and images.is_cuda and torch.version.hip and not torch.is_autocast_enabled()
            and torch.get_float32_matmul_precision() == "highest"
            and getattr(torch.cuda.get_device_properties(images.device), "gcnArchName", "")
                .split(":")[0] == "gfx1201"
        )
        method = "direct" if use_direct else "fft"
    if method in ("direct", "direct_fp64"):
        gemm_dtype = torch.float64 if method == "direct_fp64" else images.real.dtype
        return _planar_direct(images, ctf, templates, precision, flat_shift, shift_log_prior,
                              template_chunk, class_log_prior, n_angles, gemm_dtype)
    if method != "fft":
        raise ValueError("method must be 'auto', 'fft', 'direct', or 'direct_fp64'")
    n_classes = m//n_angles
    cp = images.real.new_full((n_classes,), -math.log(n_classes)) if class_log_prior is None else class_log_prior
    tp = cp.repeat_interleave(n_angles) - math.log(n_angles)
    source, curvature = images*ctf*precision, ctf.square()*precision
    scores = images.real.new_empty((b, m, q))
    for lo in range(0, m, template_chunk):
        t = templates[lo:lo+template_chunk]
        cross = torch.fft.ifft2(source[:, None]*t.conj()[None]).real*(d*d)
        energy = torch.einsum("bij,mij->bm", curvature, t.abs().square())
        scores[:, lo:lo+len(t)] = (cross.flatten(2)[:, :, flat_shift] - .5*energy[:, :, None]
                                  + tp[None, lo:lo+len(t), None] + shift_log_prior[..., None, :])
    z = scores.flatten(1).logsumexp(1)
    prob = torch.exp(scores-z[:, None, None])
    masses = prob.sum(-1)
    numerator, normal = torch.zeros_like(templates), torch.zeros_like(templates.real)
    predicted_power = torch.zeros_like(images.real)
    cross_power = torch.zeros_like(images.real)
    for lo in range(0, m, template_chunk):
        t = templates[lo:lo+template_chunk]
        p = prob[:, lo:lo+len(t)]
        shifts = images.real.new_zeros((b, len(t), d*d))
        shifts[:, :, flat_shift] = p
        phase_mix = torch.fft.fft2(shifts.reshape(b, len(t), d, d)).conj()
        numerator[lo:lo+len(t)] = (source[:, None]*phase_mix).sum(0)
        normal[lo:lo+len(t)] = torch.einsum("bm,bij->mij", masses[:, lo:lo+len(t)], curvature)
        predicted_power += torch.einsum("bm,mij->bij", masses[:, lo:lo+len(t)], t.abs().square())*ctf.square()
        cross_power += (images*ctf*(t.conj()[None]*phase_mix).sum(1)).real
    residual = (images.abs().square()+predicted_power-2*cross_power).sum(0)
    best = prob.flatten(1).argmax(1)
    return dict(numerator=numerator, normal=normal,
                residual_power_sum=residual, log_evidence=z-.5*(images.abs().square()*precision).sum((-2,-1)),
                shift_probabilities=prob.sum(1), class_probabilities=masses.reshape(b, n_classes, n_angles).sum(-1),
                map_template=best//q, map_shift=best % q,
                entropy=-(prob*(scores-z[:, None, None])).sum((1,2)),
                mass=prob.sum((1,2)))


@torch.no_grad()
def sample_polar_posterior(scorer, prepared, *, samples=32, shift_log_prior=None,
                           generator=None, view_chunk_size=32, diagnostic_topk=True,
                           return_scores=False):
    """Inverse-CDF draws from the FULL discrete polar posterior (two passes).

This uses the portable Fourier-series synthesis in both passes so normalizers
and sampling share the same arithmetic. Draws are with replacement; their
equal-weight sufficient statistics are unbiased for this finite-grid posterior,
not for the continuous-pose integral or Cartesian likelihood. No Top-K tail is
dropped. Return global q/view/angle indices and the diagnostic Top-32 summary.
"""
    from .polar_ring_fft import _static_harmonic_mm
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("samples must be a positive integer")
    # Top-K > 16 selects the portable path, including on HIP/CUDA.
    summary = scorer.score_online_lse(None, prepared_observations=prepared, topk=32,
        shift_log_prior=shift_log_prior, view_chunk_size=view_chunk_size,lse_only=not diagnostic_topk)
    n, q, v = prepared.particles, prepared.shifts, len(scorer.base_rotations)
    a, h = scorer.grid.n_phi, scorer.grid.bandlimit+1
    u = torch.rand((n, samples), device=prepared.device, dtype=torch.float64, generator=generator)
    result = torch.full((n, samples), -1, device=prepared.device, dtype=torch.long)
    sampled_scores = torch.zeros((n,samples),device=prepared.device,dtype=torch.float64)
    total = torch.zeros(n, device=prepared.device, dtype=torch.float64)
    prior = None if shift_log_prior is None else torch.as_tensor(shift_log_prior,
        device=prepared.device, dtype=torch.float64 if prepared.input_dtype==torch.complex128 else torch.float32).expand(n,q)
    for vlo in range(0,v,view_chunk_size):
        vhi=min(v,vlo+view_chunk_size)
        energy=scorer._energy_from_harmonics(prepared.energy_harmonics,vlo,vhi)
        for qlo,qhi,harmonics in prepared.cross_harmonics:
            raw=_static_harmonic_mm(harmonics,scorer._cross_bank,scorer.matrix_dtype,vlo,vhi)
            coeff=raw.permute(1,2,0).reshape(n,qhi-qlo,vhi-vlo,h)
            if prior is not None:
                coeff=coeff.clone()
                coeff[...,0]+=prior[:,qlo:qhi,None]*(a*a/(2*math.pi))
            score=torch.fft.irfft(coeff,n=a,dim=-1)*(2*math.pi/a)-.5*energy[:,None]
            prob=torch.exp(score.flatten(1).double()-summary.lse[:,None])
            cdf=prob.cumsum(1)
            target=(u-total[:,None]).contiguous()
            belongs=(target>=0)&(target<cdf[:,-1,None])&(result<0)
            local=torch.searchsorted(cdf,target).clamp_max(cdf.shape[1]-1)
            gi=((qlo+local//((vhi-vlo)*a))*v+vlo+(local//a)%(vhi-vlo))*a+local%a
            result=torch.where(belongs,gi,result)
            sampled_scores=torch.where(belongs,score.flatten(1).double().gather(1,local),sampled_scores)
            total+=cdf[:,-1]
    if not torch.allclose(total,torch.ones_like(total),atol=2e-5,rtol=2e-5) or (result<0).any():
        raise FloatingPointError("posterior sampling normalization mismatch")
    return (result, summary, total, sampled_scores) if return_scores else (result, summary, total)

"""Read-only reference planes and one blind likelihood scale for all views."""
import math

import torch

from ..ab_initio import project_fourier, evaluate_ctf
from ..class2d import adaptive_shift_grid, scorer_from_2d_templates


@torch.no_grad()
def central_planes(volume, frames, radius):
    """Project once in a common 3D frame. Suppress DC, preserving view amplitudes."""
    d = volume.shape[0]
    if (volume.shape != (d, d, d // 2 + 1) or not volume.is_complex()
            or frames.ndim != 3 or frames.shape[1:] != (3, 3) or len(frames) == 0
            or not 0 < radius < d / 2):
        raise ValueError("Expected volume rFFT, frames [K,3,3] and radius below Nyquist")
    ident = torch.eye(3, device=frames.device, dtype=frames.dtype)
    if not (torch.allclose(frames.transpose(-2, -1) @ frames, ident.expand_as(frames),
                           atol=2e-5) and (torch.linalg.det(frames) > 0).all()):
        raise ValueError("Invalid projection orientations")
    kw = dict(device=volume.device, dtype=volume.real.dtype)
    y, x = torch.meshgrid((torch.fft.fftfreq(d, **kw) * d).round(),
                          torch.arange(d // 2 + 1, **kw), indexing="ij")
    r = (x.square() + y.square()).sqrt()
    band = (r > 0) & (r <= radius)
    planes = volume.new_zeros((len(frames), d, d // 2 + 1))
    planes[:, band] = project_fourier(volume, frames, torch.stack((x[band], y[band]), -1))
    if not torch.isfinite(planes).all():
        raise FloatingPointError("Invalid Fourier planes")
    return planes, r


@torch.no_grad()
def marginal_scale(cross, energy, log_prior):
    """Optimize a single positive amplitude after marginalizing shifts, classes and angles.

    cross [B,Q,K,A], energy [B,K,A], log_prior [B,Q]. The class/angle constants
    cancel. Use a coarse scan and local refinement, keeping only one grid in memory.
    """
    if (cross.ndim != 4 or log_prior.shape != cross.shape[:2]
            or energy.shape != cross[:, 0].shape or not torch.isfinite(energy).all()
            or (energy < -1e-4).any() or not torch.isfinite(log_prior).all()):
        raise ValueError("Invalid log likelihood components")
    prior = log_prior[:, :, None, None]
    half_energy = energy[:, None] * .5
    scores = {}

    def objective(a):
        if a not in scores:
            ll = (cross * a).add_(half_energy, alpha=-a*a).add_(prior)
            scores[a] = float(ll.flatten(1).logsumexp(1).double().mean())
            if not math.isfinite(scores[a]):
                raise FloatingPointError("Nonfinite calibration likelihood")
        return scores[a]

    # The initial unit is the pooled signal-prior RMS, not a separate fit per class.
    width = .125
    for i in range(13):
        objective(i * width)
    while max(scores, key=scores.get) == max(scores):
        right = max(scores)
        if right >= 24:
            raise ValueError("Unbounded amplitude fit, check spectrum conventions")
        width = right / 8
        for i in range(1, 9):
            objective(right + i * width)
    for _ in range(3):
        pivot = max(scores, key=scores.get)
        width /= 4
        for i in (-3, -2, -1, 1, 2, 3):
            objective(max(0., pivot + i * width))
    best = max(scores, key=scores.get)
    if best <= 0 or scores[best] <= scores[0.]:
        raise ValueError("Calibration has no support for a positive signal")
    return best, dict(scale=best, gain_vs_unit=scores[best]-scores[1.],
                      gain_vs_zero=scores[best]-scores[0.],
                      profile=sorted(scores.items()))


@torch.no_grad()
def fit_band(planes, radial, grid, tau, images, ctf_params, anchors, precision,
             *, sigma, extent, expanded_extent, chunk=16):
    """One global calibration on a fixed random blind subset, using the full search."""
    band = (radial > 0) & (radial <= grid.radius)
    base = planes * band
    rms = base[:, band].abs().square().mean().sqrt()
    if not rms.isfinite() or rms <= 0:
        raise ValueError("Missing projection signal")
    unit = tau[radial[band].round().long()].mean().sqrt() / rms
    bank = scorer_from_2d_templates(base * unit, grid=grid, matrix_dtype=torch.float32)
    shifts, lp, _ = adaptive_shift_grid(
        anchors, torch.zeros(len(images), dtype=torch.bool, device=images.device),
        refine=True, sigma=sigma, extent=extent, expanded_extent=expanded_extent)
    ct = evaluate_ctf(ctf_params.to(images.real.dtype), grid.coords.reshape(-1, 2),
                      grid.box_size).reshape(len(images), grid.n_rings, grid.n_phi)
    energy = bank._energy(precision * ct.square())
    cross = images.real.new_empty((len(images), shifts.shape[1], len(planes), grid.n_phi))
    for i in range(0, len(images), chunk):
        part = slice(i, i + chunk)
        score = bank.score(images[part], ctf=ct[part], shifts=shifts[part],
                           weights=precision, shift_chunk_size=16)
        cross[part] = score.add_(energy[part, None], alpha=.5)
        del score
    a, stats = marginal_scale(cross, energy, lp)
    gain = float(unit) * a
    stats.update(radius=float(grid.radius), pooled_unit=float(unit), gain=gain,
                 particles=len(images), shifts=shifts.shape[1])
    return base * gain, stats

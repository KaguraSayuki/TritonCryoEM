"""Reuse polar search harmonics in the Class2D normal equations."""
from copy import copy

import torch


def tapered_model(model, taper):
    """Put the search-only scalar on each bank once, *after* energy formation."""
    if taper.shape != model.scorer.grid.radii.shape or not (taper.isfinite() & (taper >= 0)).all():
        raise ValueError("Expected one nonnegative finite taper per ring")
    out = copy(model)
    out.scorer = copy(model.scorer)
    for key in ("_cross_bank", "_energy_bank"):
        bank = getattr(model.scorer, key)
        packed = bank["packed"]
        w = taper if bank["compact"] else taper.repeat(2)
        data = (packed * w[None, :, None]).to(packed.dtype)
        setattr(out.scorer, key, dict(bank, packed=data))
    return out


def _selected(bank, ids, dtype):
    """Decode only selected sample/shift pairs, undoing the packed conjugation."""
    packed = bank["packed"].index_select(1, ids).to(dtype)
    if bank["scale"] is not None:
        packed.mul_(bank["scale"].index_select(1, ids)[..., None])
    a, b = packed.chunk(2, -1)
    return torch.complex(a, -b).permute(1, 2, 0)


def _reduce(values, classes, count):
    # Accumulate real and imaginary parts together. The class axis is small.
    out = values.real.new_zeros((count, *values.shape[1:], 2))
    out.index_add_(0, classes, torch.view_as_real(values))
    return torch.view_as_complex(out)


@torch.no_grad()
def reuse_statistics(prepared, summary, normal):
    """Add one HT batch to a polar normal operator from *untapered* observations.

    Use the raw noise precision when preparing the cache and apply any search
    taper with tapered_model. This requires the direct 2D angle/shift layout.
    """
    g = normal.grid
    a, l, r, c = g.n_phi, g.bandlimit, g.n_rings, len(normal.cross)
    if prepared.grid_ref() is not g or not 0 < 4*l < a:
        raise ValueError("Expected the same grid with 2L strictly below Nyquist")
    if (summary.top_indices.ndim != 2 or summary.top_indices.shape != summary.ht_weights.shape
            or len(summary.top_indices) != prepared.particles):
        raise ValueError("Expected matching per-particle pose indices and HT weights")
    pose = summary.top_indices.reshape(-1).to(g.radii.device)
    prob = summary.ht_weights.reshape(-1).to(g.radii.dtype).to(g.radii.device)
    if not ((pose >= 0) & (pose < prepared.shifts*c*a) & (prob >= 0) & prob.isfinite()).all():
        raise ValueError("Invalid pose or HT weight")
    particle = torch.arange(prepared.particles, device=pose.device).repeat_interleave(summary.top_indices.shape[1])
    shift, cls = pose // (c*a), pose // a % c
    h = torch.arange(l+1, device=pose.device)
    obs = normal.cross.new_empty((len(pose), r, l+1))
    for lo, hi, bank in prepared.cross_harmonics:
        take = ((shift >= lo) & (shift < hi)).nonzero(as_tuple=True)[0]
        pos = particle[take] * (hi-lo) + shift[take] - lo
        obs[take] = _selected(bank, pos, g.radii.dtype)
    # The cross FFT stores real even modes and the imaginary-signal odd modes.
    # Reduce angles modulo A before evaluating phases in single precision.
    phase = torch.polar(torch.ones_like(g.angles), -g.angles)
    alpha_h = (pose % a)[:, None] * h
    odd = torch.where(h % 2 == 0, 1., 1j).to(phase)
    coef = phase[alpha_h % a] * prob[:, None] * odd
    cross = _reduce(obs.mul_(coef[:, None]), cls, c)
    b = torch.zeros_like(normal.cross)
    b[..., :l+1] = cross
    b[..., -l:] = (cross[..., 1:].conj() * (1 - 2*(h[1:] % 2))).flip(-1)
    # The prepared cache includes radial quadrature. solve() will re-apply it.
    normal.cross.add_(torch.fft.ifft(b, dim=-1) / g.radial_weights[:, None])
    energy = _selected(prepared.energy_harmonics, particle, g.radii.dtype)
    coef = phase[(2*alpha_h) % a] * prob[:, None]
    power = _reduce(energy.mul_(coef[:, None]), cls, c)
    b.zero_()
    b[..., 2*h] = power
    b[..., -2*h[1:]] = power[..., 1:].conj()
    normal.energy.add_(torch.fft.ifft(b, dim=-1).real / g.radial_weights[:, None])

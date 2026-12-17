"""Frequency agreement and class-frame moments for a fixed PolarClass2D search."""
from copy import copy
import math

import torch

from .polar_ring_fft import _static_harmonic_mm


def _masked_bank(bank, mask):
    # Compact WMMA stores R rows. Portable realification stores [real, imag].
    weights = mask if bank["compact"] else mask.repeat(2)
    return dict(bank, packed=bank["packed"] * weights[None, :, None])


def frequency_groups(scorer, precision, mean_ctf2, groups=3):
    """Split whole radial shells near quantiles of whitened template energy."""
    grid = scorer.grid
    bank = scorer._energy_bank
    # Zero angular mode of |template|^2, averaged over candidate classes.
    dc = bank["packed"][0, :grid.n_rings, ::2].to(grid.radii.dtype)
    if bank["scale"] is not None and bank["packed"].dtype in (torch.float16, torch.bfloat16):
        dc = dc * bank["scale"][0]
    power = dc.mean(1).clamp_min(0) / grid.n_phi
    info = power * (precision * mean_ctf2 * grid.quadrature_weights).sum(-1)
    shell, idx = grid.radii.round().long().unique_consecutive(return_inverse=True)
    if len(shell) < groups or groups < 2 or not torch.isfinite(info).all() or info.sum() <= 0:
        raise ValueError("Not enough populated shells for frequency agreement")
    # Avoid a nondeterministic scatter reduction when resuming a partial pass.
    mass = ((idx[None, :] == torch.arange(len(shell), device=idx.device)[:, None]) * info).sum(1)
    cumulative = (mass.double().cumsum(0) / mass.double().sum()).tolist()
    cuts = [0]
    for j in range(1, groups):
        cuts.append(1 + min(range(cuts[-1], len(shell) - (groups - j)),
                            key=lambda k: abs(cumulative[k] - j / groups)))
    cuts.append(len(shell))
    masks = torch.stack([(lo <= idx) & (idx < hi) for lo, hi in zip(cuts, cuts[1:])])
    fractions = (info * masks).sum(1) / info.sum()
    if (fractions <= 0).any():
        raise ValueError("Empty information band")
    return masks, fractions


def _agreement(rows, pooled, full, shifts, mean, tolerance):
    """rows [band,N,shift,class] and pooled/full [N,shift,class] are angle log-sums."""
    rows = rows.double()
    pooled = pooled.double()
    by_class = rows.logsumexp(2)
    by_shift = rows.logsumexp(3)
    logz = by_class.logsumexp(2)
    norm = logz.mean(0)
    full_class = full.double().logsumexp(1)
    winner = full_class.argmax(-1)
    index = torch.arange(len(winner), device=winner.device)
    local = (shifts - mean[:, None]).square().sum(-1) <= tolerance**2
    local_z = by_shift.masked_fill(~local[None], -torch.inf).logsumexp(-1)
    cs = rows.mean(0).logsumexp(1)
    joint = pooled.logsumexp(1)
    cond_norm = by_class.mean(0)[index, winner]
    return dict(
        log_b_c=by_class.mean(0).logsumexp(-1) - norm,
        log_b_cs=cs.logsumexp(-1) - norm,
        log_b_csa=joint.logsumexp(-1) - norm,
        log_b_s=by_shift.mean(0).logsumexp(-1) - norm,
        log_b_s_given_c=cs[index, winner] - cond_norm,
        log_b_sa_given_c=joint[index, winner] - cond_norm,
        log_local_mass=local_z.mean(0) - norm,
        band_log_local_mass=(local_z - logz).T,
        band_class=by_class.argmax(-1).T,
        band_shift=torch.einsum("bnq,nqd->nbd", by_shift.softmax(-1), shifts.double()),
        delta_log_z=joint.logsumexp(-1) - full_class.logsumexp(-1),
        pooled_class=joint.argmax(-1),
    )


def _gauge_moments(angular, pooled, shifts):
    """E[z exp(i a)], E[z^2 exp(2 i a)], E[|z|^2] conditioned on particle and class."""
    y, x = shifts.double().unbind(-1)
    z = torch.complex(x, y)[:, :, None]
    u, v = torch.view_as_complex(angular.double().reshape(*pooled.shape, 2, 2)).unbind(-1)
    weight = pooled.double().softmax(1)
    mu = (weight * z * u).sum(1)
    nu = (weight * z.square() * v).sum(1)
    radius2 = (weight * (x.square() + y.square())[:, :, None]).sum(1)
    return torch.stack((mu.real, mu.imag, nu.real, nu.imag, radius2), dim=-1)


def _basis(theta):
    return torch.stack((theta.cos(), theta.sin(), (2*theta).cos(), (2*theta).sin()), -1)


def _angle_logits(scorer, obs, energy, width):
    a = scorer.grid.n_phi
    coeff = _static_harmonic_mm(obs, scorer._cross_bank, scorer.matrix_dtype)
    coeff = coeff.permute(1, 2, 0).contiguous()
    f = torch.fft.irfft(coeff, n=a, dim=-1).view(len(energy), width, -1, a)
    return f.mul_(2*math.pi/a).add_(energy[:, None], alpha=-.5)


@torch.no_grad()
def pose_moments(scorer, prepared, rows, shifts):
    """Class-conditional moments for the unit-temperature Stage0 E step.

    q|c comes from the production log marginals (including cell area and prior).
    a|q,c uses linear FFT synthesis on the same caches, without reapplying
    the translation prior, which is constant over angles.
    """
    n, q, c = prepared.particles, prepared.shifts, len(scorer.base_rotations)
    if (prepared.grid_ref() is not scorer.grid or prepared.matrix_dtype != scorer.matrix_dtype
            or prepared.grid_signature != scorer._observation_grid_signature()
            or rows.shape != (n, q, c) or shifts.shape != (n, q, 2)):
        raise ValueError("Inconsistent pose grid or observation bank")
    energy = scorer._energy_from_harmonics(prepared.energy_harmonics)
    basis = _basis(scorer.grid.angles)
    angular = rows.new_empty((n, q, c, 4))
    for lo, hi, obs in prepared.cross_harmonics:
        f = _angle_logits(scorer, obs, energy, hi-lo)
        angular[:, lo:hi] = f.softmax(-1) @ basis
        del f
    if angular.device.type == "mps":
        return _gauge_moments(angular.cpu(), rows.cpu(), shifts.cpu())
    return _gauge_moments(angular, rows, shifts)


class PoseConsistency:
    """Share prepared observations and prior. Never edit the production model."""

    def __init__(self, scorer, masks):
        if (masks.dtype != torch.bool or masks.ndim != 2 or len(masks) < 2
                or masks.shape[1] != scorer.grid.n_rings or not (masks.sum(0) == 1).all()
                or not masks.any(1).all()):
            raise ValueError("Expected a disjoint, exhaustive, nonempty ring partition")
        self.bands = []
        for mask in masks:
            part = copy(scorer)
            part._cross_bank = _masked_bank(scorer._cross_bank, mask)
            part._energy_bank = _masked_bank(scorer._energy_bank, mask)
            self.bands.append(part)

    @torch.no_grad()
    def __call__(self, prepared, log_prior, full_rows, shifts, mean, *, tolerance=4., temperature=1.):
        """Use linear FFT synthesis on tiles so the joint logit is the actual
        branch mean, without independent FP16 rounding in WMMA synthesis.
        delta_log_z measures the difference from the production path.
        """
        ref = self.bands[0]
        if (prepared.grid_ref() is not ref.grid or prepared.matrix_dtype != ref.matrix_dtype
                or prepared.grid_signature != ref._observation_grid_signature()):
            raise ValueError("Prepared data must match the unchanged band grid")
        n, q, c = prepared.particles, prepared.shifts, len(ref.base_rotations)
        if (full_rows.shape != (n, q, c) or shifts.shape != (n, q, 2) or mean.shape != (n, 2)
                or log_prior.shape != (n, q) or not 0 < temperature < math.inf or tolerance < 0):
            raise ValueError("Invalid pose grid, temperature or tolerance")
        m = len(self.bands)
        energy = [s._energy_from_harmonics(prepared.energy_harmonics) for s in self.bands]
        rows = full_rows.new_empty((m, n, q, c))
        pooled = torch.empty_like(full_rows)
        basis = _basis(ref.grid.angles)
        angular = full_rows.new_empty((n, q, c, 4))
        # Retain angle logits only for the current tile. The shift prior (including
        # the area of the refined cells) occurs exactly once in every branch.
        for lo, hi, obs in prepared.cross_harmonics:
            total = None
            for b, s in enumerate(self.bands):
                f = _angle_logits(s, obs, energy[b], hi-lo)
                f.mul_(m/temperature).add_(log_prior[:, lo:hi, None, None])
                rows[b, :, lo:hi] = f.logsumexp(-1)
                if total is None:
                    total = f
                else:
                    total.add_(f)
                del f
            total.div_(m)
            pooled[:, lo:hi] = total.logsumexp(-1)
            # Conditional probabilities, not the first two logit harmonics.
            angular[:, lo:hi] = total.softmax(-1) @ basis
            del total
        result = _agreement(rows, pooled, full_rows, shifts, mean, tolerance)
        result["gauge_moments"] = _gauge_moments(angular, pooled, shifts)
        return result

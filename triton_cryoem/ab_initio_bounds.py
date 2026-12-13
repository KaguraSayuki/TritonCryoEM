"""Exact, optional branch-and-bound search of a *finite* rotation/shift bank.

Nonnegative frequency-prefix residuals bound each rotation's best complete shift
score. This certifies discrete top-B bank entries only: there is no continuous
SO(3) covering guarantee, likelihood-tail bound, or posterior-mass certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass
class FiniteBankSearchResult:
    rotation_indices: torch.Tensor
    shift_indices: torch.Tensor
    scores: torch.Tensor
    diagnostics: dict


@torch.no_grad()
def finite_bank_branch_and_bound(
    images, projections, coords, shifts, *, box_size, ctf=None, weights=None,
    top_b=4, rotation_chunk_size=64, frequency_chunk_size=32, n_rotations=None,
):
    """Find exact top-B distinct rotation entries, minimizing over *all* shifts.

    ``images[N,K]`` and projections are complex Fourier samples. Projections are
    either ``[M,K]`` or a callable accepting device-local rotation indices and
    returning ``[chunk,K]``; a callable requires ``n_rotations=M``. Each projection
    chunk is shared across particles. Only one particle's ``[chunk,shift,prefix]``
    residual tensor is allocated, never a full ``[N,M,K]`` score tensor.

    Coordinates are (kx,ky); shifts are (row,column) pixels of ``box_size``.
    Scores are sum(weights * abs(image - CTF * projection * phase)**2), with
    phase exp(-2*pi*i*(ky*row+kx*column)/box_size). Supply Hermitian multiplicities
    as weights when desired. Equal scores retain the lower rotation/shift index.
    """
    if not isinstance(images, torch.Tensor) or images.ndim != 2 or not images.is_complex():
        raise ValueError("images must be a complex tensor [N,K]")
    n, k = images.shape
    device = images.device
    if not n or not k or not torch.isfinite(images).all():
        raise ValueError("images must be nonempty and finite")
    bank = projections if isinstance(projections, torch.Tensor) else None
    if bank is not None:
        if bank.ndim != 2 or bank.shape[1] != k or not bank.is_complex():
            raise ValueError("projections must be complex [M,K]")
        if n_rotations is not None and n_rotations != len(bank):
            raise ValueError("n_rotations disagrees with projection bank")
        n_rotations = len(bank)
    elif not callable(projections):
        raise ValueError("projections must be a tensor or callable")
    for name, value in (("n_rotations", n_rotations), ("top_b", top_b),
                        ("rotation_chunk_size", rotation_chunk_size), ("frequency_chunk_size", frequency_chunk_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if top_b > n_rotations or not math.isfinite(box_size) or box_size <= 0:
        raise ValueError("Invalid top_b or box_size")
    real_dtype = images.real.dtype
    coords = torch.as_tensor(coords, device=device, dtype=real_dtype)
    shifts = torch.as_tensor(shifts, device=device, dtype=real_dtype)
    if coords.shape != (k, 2) or shifts.ndim != 2 or shifts.shape[1] != 2 or not len(shifts):
        raise ValueError("Expected coords[K,2] and nonempty shifts[S,2]")
    if not torch.isfinite(coords).all() or not torch.isfinite(shifts).all():
        raise ValueError("Coordinates and shifts must be finite")
    ctf = torch.ones_like(images.real) if ctf is None else torch.as_tensor(ctf, device=device)
    weights = torch.ones(k, device=device) if weights is None else torch.as_tensor(weights, device=device)
    if ctf.shape != images.shape or not torch.isfinite(ctf).all():
        raise ValueError("CTF must be finite [N,K]")
    if weights.shape != (k,) or weights.is_complex() or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be finite, real and nonnegative [K]")
    weights = weights.double()
    best = torch.full((n, top_b), torch.inf, dtype=torch.float64, device=device)
    best_r = torch.full((n, top_b), -1, dtype=torch.long, device=device)
    best_s = torch.full_like(best_r, -1)
    excluded = torch.full((n,), torch.inf, dtype=torch.float64, device=device)
    full_count, pruned_count = [0] * n, [0] * n
    terms = 0
    for start in range(0, n_rotations, rotation_chunk_size):
        ids = torch.arange(start, min(start + rotation_chunk_size, n_rotations), device=device)
        projected = bank[start:start + len(ids)].to(device) if bank is not None else projections(ids)
        projected = torch.as_tensor(projected, device=device)
        if projected.shape != (len(ids), k) or not projected.is_complex() or not torch.isfinite(projected).all():
            raise ValueError("Projection loader must return finite complex [chunk,K]")
        for particle in range(n):
            partial = torch.zeros((len(ids), len(shifts)), dtype=torch.float64, device=device)
            active = torch.arange(len(ids), device=device)
            threshold = best[particle, -1]
            # Double accumulation and a conservative comparison margin protect
            # the nonnegative bound against near-tied floating point reductions.
            margin = 64 * torch.finfo(torch.float64).eps * threshold.abs().clamp_min(1)
            for lo in range(0, k, frequency_chunk_size):
                hi = min(lo + frequency_chunk_size, k)
                if not len(active):
                    break
                phase_arg = (-2 * math.pi / box_size) * (
                    shifts[:, :1] * coords[None, lo:hi, 1] + shifts[:, 1:] * coords[None, lo:hi, 0]
                )
                phase = torch.polar(torch.ones_like(phase_arg), phase_arg)
                prediction = projected[active, lo:hi, None].transpose(1, 2) * phase[None]
                residual = images[particle, None, None, lo:hi] - ctf[particle, None, None, lo:hi] * prediction
                partial[active] += (residual.abs().square().double() * weights[None, None, lo:hi]).sum(-1)
                if not torch.isfinite(partial[active]).all():
                    raise ValueError("Nonfinite residual scores; rescale images, projections, CTF or weights")
                terms += len(active) * len(shifts) * (hi - lo)
                if hi < k:
                    lower = partial[active].min(-1).values
                    prune = lower > threshold + margin
                    if prune.any():
                        excluded[particle] = torch.minimum(excluded[particle], lower[prune].min())
                        pruned_count[particle] += int(prune.sum())
                        active = active[~prune]
            full_count[particle] += len(active)
            if not len(active):
                continue
            scores, shift_ids = partial[active].min(-1)
            candidate_scores = torch.cat((best[particle], scores))
            order = torch.argsort(candidate_scores, stable=True)
            rejected = order[top_b:]
            if len(rejected):
                excluded[particle] = torch.minimum(excluded[particle], candidate_scores[rejected].min())
            selected = order[:top_b]
            best[particle] = candidate_scores[selected]
            best_r[particle] = torch.cat((best_r[particle], ids[active]))[selected]
            best_s[particle] = torch.cat((best_s[particle], shift_ids))[selected]
    kth = best[:, -1]
    certified = bool((excluded >= kth - 64 * torch.finfo(torch.float64).eps * kth.abs().clamp_min(1)).all())
    excluded_values = [float(v) if math.isfinite(float(v)) else None for v in excluded.cpu()]
    diagnostics = {
        "finite_bank_top_b_certified": certified,
        "continuous_so3_certified": False, "posterior_mass_certified": False,
        "kth_incumbent_scores": kth.cpu().tolist(), "excluded_score_lower_bounds": excluded_values,
        "fully_scored_rotations_per_particle": full_count, "pruned_rotations_per_particle": pruned_count,
        "projected_rotations": n_rotations, "evaluated_residual_terms": terms,
        "exhaustive_residual_terms": n * n_rotations * len(shifts) * k,
    }
    return FiniteBankSearchResult(best_r, best_s, best, diagnostics)

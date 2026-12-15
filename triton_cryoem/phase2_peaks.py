"""Keep four translation hypotheses through the fourth Phase 2 E-step."""
from typing import NamedTuple

import torch


PEAK_ROUNDS = (1, 2, 3, 4)


def peak_pass_options(bank, pass_number):
    """Use one-based passes. Pass 5 starts at the winning joint pose from pass 4."""
    if pass_number < 1:
        raise ValueError("Expected a one-based Phase 2 pass number")
    if bank is None or pass_number not in PEAK_ROUNDS:
        return dict(shift_peaks=None, peak_round=0)
    return dict(shift_peaks=bank, peak_round=pass_number)


class PeakSummary(NamedTuple):
    top_indices: torch.Tensor
    topk_weights: torch.Tensor
    captured_mass: torch.Tensor


def shift_log_mass(summary, row_lse):
    # Angle LSE already includes the absolute shift prior. Sum over views once.
    z = row_lse.logsumexp(-1)
    if not torch.allclose(z.logsumexp(-1).double(), summary.lse.double(), atol=2e-3, rtol=2e-6):
        raise ArithmeticError("Inconsistent angle/view marginal normalization")
    return z


def separated_peaks(choices, log_mass, count=4, distance=4.5):
    """Greedy suppression in detector pixels, with deterministic grid-order ties."""
    n = len(choices)
    batch = torch.arange(n, device=choices.device)
    p = log_mass.log_softmax(1)
    scratch = p.clone()
    peaks = []
    for _ in range(count):
        idx = scratch.argmax(1)
        center = choices[batch, idx]
        peaks.append(torch.cat([center, scratch[batch, idx, None]], -1))
        scratch.masked_fill_((choices-center[:, None]).square().sum(-1) < distance**2,
                             -torch.inf)
    result = torch.stack(peaks, 1)
    if not torch.isfinite(result).all():
        raise ValueError("Insufficient distinct shift peaks")
    return result


def peak_stencils(centers, offsets, sigma=10.):
    """Give duplicated lattice points to the closest center, ties by peak order."""
    n, count, _ = centers.shape
    q = len(offsets)
    choices = (centers[:, :, None, :]+offsets).flatten(1, 2)
    # These stencils are exact multiples of 1/4 px. Keep separated half-pixel
    # lattices distinct even if their bounding boxes overlap.
    duplicate = (choices[:, :, None] == choices[:, None, :]).all(-1)
    radius2 = offsets.square().sum(-1).repeat(count)
    order = torch.arange(count*q, device=centers.device)
    better = (radius2[:, None] > radius2) | (
        (radius2[:, None] == radius2) & (order[:, None] > order))
    valid = ~(duplicate & better).any(-1)
    if not valid.reshape(n, count, q).any(-1).all():
        raise ValueError("Coincident translation centers")
    prior = -choices.square().sum(-1)/(2*sigma*sigma)
    # Triton requires finite logits, including rows excluded from the union.
    prior = prior.masked_fill(~valid, -1e20).log_softmax(1)
    return choices, prior


def combine_peaks(parts, log_masses, choices, pose_stride):
    """Pool pose mass across disjoint stencils, retaining exactly 16 joint poses.

    Each basin keeps its best pose. Remaining slots go to the highest scoring
    poses across basins. Restore each basin's full posterior mass after local
    truncation. Slot zero is the joint winner in the highest-mass basin.
    """
    scores = torch.stack([part.top_scores for part in parts], 1)
    n, count, keep = scores.shape
    q = log_masses[0].shape[-1]
    z = torch.stack([part.lse for part in parts], 1)
    ids = torch.stack([part.top_indices+j*q*pose_stride for j, part in enumerate(parts)], 1)
    rank = z.argsort(dim=1, descending=True, stable=True)
    extra = scores[:, :, 1:].flatten(1).argsort(dim=1, descending=True, stable=True)[:, :keep-count]
    selected = torch.cat([rank*keep, extra+extra//(keep-1)+1], 1)
    group = selected//keep
    joint = ids.flatten(1).gather(1, selected)
    logits = scores.flatten(1).gather(1, selected)
    region = torch.arange(count, device=z.device)[None, :, None]
    local_z = logits[:, None].masked_fill(group[:, None] != region, -torch.inf).logsumexp(2)
    weights = (logits-local_z.gather(1, group)+z.log_softmax(1).gather(1, group)).exp()
    captured = (logits.logsumexp(1)-z.logsumexp(1)).exp().clamp_max(1.)
    # Recenter each surviving region on its shift marginal maximum. Do not
    # multiply old evidence into this round's likelihood of the same image.
    best = torch.stack(log_masses, 1).argmax(2)
    best = best + torch.arange(count, device=z.device)[None, :]*q
    centers = choices.gather(1, best[..., None].expand(-1, -1, 2))
    peaks = torch.cat([centers, z.log_softmax(1)[..., None].to(choices.dtype)], 2)
    if not torch.allclose(weights.sum(1), torch.ones_like(z[:, 0]), atol=1e-5):
        raise ArithmeticError("Translation peak weights lost probability mass")
    return PeakSummary(joint, weights, captured), peaks

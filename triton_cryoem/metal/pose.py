"""Ragged, image-dependent translations for weighted Cartesian Metal searches."""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import torch

from .ops import _check, _project
from .refine import _volume, compact_grid, phase_table


@lru_cache(maxsize=1)
def _pose_lib():
    return torch.mps.compile_shader(Path(__file__).with_suffix(".metal").read_text())


class ShiftProposals:
    """Ordered detector offsets [image, rank, (dy,dx)], in the original image pixels.

    The proposal probabilities determine support, not the 3-D prior. For soft
    reduction, use a Gaussian with sigma in *original* pixels restricted to
    this support. SGDs on smaller grids only rescale the actual phase ramps.
    """

    def __init__(self, positions, counts, *, sigma_px=10., marginal=False, angle_deg=0.):
        pos = torch.as_tensor(positions, device="cpu", dtype=torch.float32).contiguous()
        counts = torch.as_tensor(counts, device="cpu")
        if (pos.ndim != 3 or pos.shape[-1] != 2 or not len(pos) or counts.shape != (len(pos),)
                or counts.dtype not in (torch.int16, torch.int32, torch.int64)
                or counts.min() < 1 or counts.max() > pos.shape[1] or not pos.isfinite().all()):
            raise ValueError("Expected finite [N,Q,2] shifts and one count in 1..Q per image")
        if not math.isfinite(sigma_px) or sigma_px <= 0 or not 0 <= angle_deg < 180:
            raise ValueError("Invalid translation prior or angle")
        self.positions = pos
        self.counts = counts.long()
        self.angle_deg = float(angle_deg)
        self.marginal = marginal
        self.sigma_px = sigma_px
        self.mask = torch.arange(pos.shape[1])[None] < self.counts[:, None]
        if marginal:
            prior = -pos.square().sum(-1) / (2. * sigma_px**2)
            self.logp = prior.masked_fill(~self.mask, -torch.inf).log_softmax(1)
            if not self.logp[self.mask].isfinite().all():
                raise ValueError("Non-finite log-prior")

    def pack(self, ids, scale=1.):
        """Precompute indices on CPU; upload one row per actual shift, with no zero fill."""
        ids = ids.cpu()
        if (ids.ndim != 1 or not len(ids) or ids.dtype not in (torch.int32, torch.int64)
                or ids.min() < 0 or ids.max() >= len(self.positions) or not 0 < scale < math.inf):
            raise ValueError("Invalid proposal rows or detector scale")
        row, rank = self.mask[ids].nonzero(as_tuple=True)
        image = ids[row]
        ptr = torch.cat((torch.zeros(1, dtype=torch.int64), self.counts[ids].cumsum(0)))
        shifts = self.positions[image, rank] * scale
        prior = self.logp[image, rank] if self.marginal else None
        return row, ptr, shifts, prior

    @torch.no_grad()
    def search(self, volume, y, coords, ctf, rotations, ids, d0, top_b, chunk_size, weights,
               *, scale=1., temperature=1., group=None):
        n, k = y.shape
        if (ids.shape != (n,) or not n or not k or coords.shape != (k, 2)
                or ctf.shape != (n, k) or weights.shape != (k,) or not 1 <= top_b <= len(rotations)
                or chunk_size < 1 or not 0 < temperature < math.inf or not 0 < scale < math.inf):
            raise ValueError("Inconsistent packed pose inputs")
        _volume(volume)
        _check(rotations, "rotations", (None, 3, 3))
        _check(y.contiguous(), "particles", (n, k), torch.complex64)
        _check(ctf.contiguous(), "ctf", (n, k))
        _check(weights.contiguous(), "weights", (k,))
        grid = compact_grid(*coords.T)
        row, ptr, shifts, prior = self.pack(ids, scale)
        m = len(shifts)
        if m * k > 0x3fffffff:
            raise ValueError("Packed phase table exceeds Metal index range")
        ptr = ptr.to(y.device, dtype=torch.int32)
        shifts = shifts.to(y.device)
        logp = prior.to(y.device) if prior is not None else weights
        energy = (y.abs().square() * weights).sum(1)
        # Match the retained local posterior's observation scale (one Friedel pair).
        temp = (energy * (.5 * temperature / k)).clamp_min(1.e-12)
        power = ctf.square() * weights
        shifted = (y * (ctf * weights)).index_select(0, row.to(y.device))
        phase = torch.view_as_complex(phase_table(grid, shifts, d0))
        obs = torch.view_as_real(shifted * phase).reshape(m, 2*k)
        chunk_size = min(chunk_size, max(1, 16_000_000 // max(k, m)))
        width = min(len(rotations), 8 * top_b if self.angle_deg else top_b)
        best = None
        for start in range(0, len(rotations), chunk_size):
            r = rotations[start:start + chunk_size]
            proj = _project(volume, r, grid, None, True)
            norm = energy[:, None] + power @ proj.abs().square().T
            basis = torch.view_as_real(proj).reshape(len(r), 2*k)
            corr = obs @ basis.T
            score = torch.empty_like(norm)
            win = torch.empty_like(norm, dtype=torch.int32)
            _pose_lib().reduce_poses(corr, ptr, logp, temp, norm, score, win,
                                     len(r), int(self.marginal), threads=n*len(r))
            idx = torch.arange(start, start+len(r), device=y.device)[None].expand(n, -1)
            if best is not None:
                score, idx, win = (torch.cat((a, b), 1) for a, b in zip(best, (score, idx, win)))
            vals, take = score.topk(min(width, score.shape[1]), largest=False, dim=1)
            best = vals, idx.gather(1, take), win.gather(1, take)
        vals, index, win = best
        # The norm expansion can lose all digits at a clean synthetic match.
        # Recompute hard minima there. For marginal scores the conditional
        # mode alone is not the integral and cannot be substituted for it.
        if not self.marginal:
            near = (vals <= energy[:, None] * 1.e-4) & (energy[:, None] > 0)
            if bool(near.any()):
                a, b = near.nonzero(as_tuple=True)
                step = max(1, 2_000_000 // k)
                for at in range(0, len(a), step):
                    i, j = a[at:at+step], b[at:at+step]
                    p = _project(volume, rotations[index[i, j]].contiguous(), grid, None, True)
                    err = p * ctf[i] - y[i] * phase[win[i, j].long()]
                    vals[i, j] = (err.abs().square() * weights).sum(-1)
                vals, sort = vals.sort(dim=1)
                index, win = index.gather(1, sort), win.gather(1, sort)
        if self.angle_deg:
            selected = diverse_indices(rotations[index], top_b, self.angle_deg, group)
            vals, index, win = (x.gather(1, selected) for x in (vals, index, win))
        return dict(scores=vals, rotations=rotations[index], shifts=shifts[win.long()], indices=index,
                    diagnostics=dict(backend="metal", method="packed_lse" if self.marginal else "packed_max",
                                     rotation_count=len(rotations), translation_count=m,
                                     angular_exclusion_deg=self.angle_deg, finite_bank_exhaustive=True,
                                     continuous_optimum_certified=False))


def diverse_indices(rotations, keep, angle_deg, group=None):
    """Select indices from each sorted list, up to proper point-group equivalence."""
    rotations = rotations.contiguous()
    _check(rotations, "shortlist", (None, None, 3, 3))
    n, b = rotations.shape[:2]
    if not 0 < keep <= b or not 0 < angle_deg < 180:
        raise ValueError("Bad angle or shortlist size")
    if group is None:
        group = torch.eye(3)[None]
    group = group.to(rotations.device, dtype=torch.float32).contiguous()
    _check(group, "symmetry", (None, 3, 3))
    out = torch.empty((n, keep), dtype=torch.int32, device=rotations.device)
    threshold = 1. + 2. * math.cos(math.radians(angle_deg))
    _pose_lib().distinct_poses(rotations, group, out, b, keep, len(group), threshold, threads=n)
    return out.long()

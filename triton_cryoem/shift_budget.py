"""Allocate an exact translation budget independently in each particle half."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import torch


@dataclass(frozen=True)
class ShiftBudget:
    """CPU proposal support, ordered by descending coarse probability.

    Only the first counts[i] positions for image i are active. The retained
    probability is a diagnostic. It must not become a second likelihood term.
    """
    positions: torch.Tensor  # [N, maximum, 2] in detector pixels (dy, dx)
    counts: torch.Tensor     # [N]
    mass: torch.Tensor       # [N]
    indices: torch.Tensor    # [N, maximum] in the input grid

    def groups(self):
        """Yield image indices and their rectangular active grids, without padding."""
        for q in self.counts.unique(sorted=True).tolist():
            ids = torch.where(self.counts == q)[0]
            yield ids, self.positions[ids, :q]

    def search(self, volume, images, coords, ctf_params=None, *, rotations, **options):
        """Apply search_pose_bank to each group and restore the original image order.

        This reference path minimizes over the retained shifts. Repeated
        projections across groups can cost more than a single fixed grid.
        """
        from .ab_initio import search_pose_bank

        n = len(self.counts)
        if len(images) != n or (ctf_params is not None and len(ctf_params) != n):
            raise ValueError("Expected one image and optional CTF row per proposal")
        if "shifts" in options:
            raise ValueError("The budget already supplies shifts")
        parts, order = [], []
        for ids, shifts in self.groups():
            ctf = None if ctf_params is None else ctf_params[ids]
            result = search_pose_bank(volume, images[ids], coords, ctf,
                                      shifts=shifts, rotations=rotations, **options)
            parts.append(result)
            order.append(ids)
        restore = torch.cat(order).argsort().to(volume.device)
        output = {key: torch.cat([p[key] for p in parts]).index_select(0, restore)
                  for key in ("scores", "rotations", "indices", "shifts")}
        output["diagnostics"] = dict(retained_shifts=int(self.counts.sum()),
                                     groups=[p["diagnostics"] for p in parts])
        return output


@torch.no_grad()
def budget_shifts(posterior, grid, half_ids, *, minimum=9, mean=25, maximum=49):
    """Maximize retained coarse probability at exactly mean shifts per image per half.

    Supply normalized [N,P] probabilities and a [P,2] grid shared by
    all images or [N,P,2] image-specific detector grids. Estimate the coarse
    model independently per half before calling this function. Supply one
    or two distinct integer half labels, e.g. 0/1 or 1/2.
    The stable CPU sort breaks ties by original grid order within each image,
    then by image order within each half. This optimizes the retained
    coarse mass. The true shift can still fall outside the support.

    For example, on one half of the data, with at least 49 grid points:

        info, _ = translation_proposals(y, ctf, coord, noise, grid=grid,
                                        return_posterior=True, **options)
        plan = budget_shifts(info["posterior"], grid, half_ids)
        result = plan.search(volume, y, coord, ctf_params, rotations=rotations)

    Here translation_proposals is from triton_cryoem.coarse_center. The
    dense CTF and the per-particle CTF parameter rows serve different APIs.
    """
    p = torch.as_tensor(posterior, device="cpu")
    grid = torch.as_tensor(grid, device="cpu")
    labels = torch.as_tensor(half_ids, device="cpu")
    if p.ndim != 2 or not p.numel() or not p.is_floating_point():
        raise ValueError("Expected a nonempty [N,P] posterior")
    if (not torch.isfinite(p).all() or (p < 0).any()
            or not torch.allclose(p.sum(1, dtype=torch.float64),
                                  torch.ones(len(p), dtype=torch.float64), rtol=1e-5, atol=0.)):
        raise ValueError("Each posterior must be finite, nonnegative and normalized")
    if (grid.shape not in ((p.shape[1], 2), (*p.shape, 2))
            or grid.is_complex() or grid.dtype == torch.bool
            or not torch.isfinite(grid).all()):
        raise ValueError("Expected a finite [P,2] or [N,P,2] detector grid")
    if (labels.shape != (len(p),) or labels.is_floating_point() or labels.is_complex()
            or labels.unique().numel() > 2):
        raise ValueError("Expected one integer half label per image and at most two halves")
    if (any(isinstance(q, bool) or not isinstance(q, Integral) for q in (minimum, mean, maximum))
            or not 1 <= minimum <= mean <= maximum <= p.shape[1]):
        raise ValueError("Require integer 1 <= minimum <= mean <= maximum <= P")

    rank = torch.argsort(p, dim=1, descending=True, stable=True)[:, :maximum].contiguous()
    prob = p.gather(1, rank)
    counts = torch.full((len(p),), minimum, dtype=torch.long)
    if mean > minimum:
        # Each additional candidate contributes its own probability.
        # Non-increasing rows and stable ties make the best remaining
        # increments a prefix for every image, so the allocation is feasible.
        for label in labels.unique():
            ids = torch.where(labels == label)[0]
            extra = (mean - minimum) * len(ids)
            tail = prob[ids, minimum:].flatten()
            pick = torch.argsort(tail, descending=True, stable=True)[:extra]
            counts[ids] += torch.bincount(pick // (maximum - minimum), minlength=len(ids))
    retained = (prob * (torch.arange(maximum) < counts[:, None])).sum(1)
    positions = (grid[rank] if grid.ndim == 2 else
                 grid.gather(1, rank[..., None].expand(-1, -1, 2)))
    return ShiftBudget(positions, counts, retained, rank)

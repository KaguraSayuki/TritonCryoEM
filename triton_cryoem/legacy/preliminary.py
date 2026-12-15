"""Blind particle selection and wide translation quadrature for preliminary 3D fits."""
import math

import numpy as np
import torch


def pose_selection(centering, diagnostics, *, confidence=.95, tolerance=4.):
    """Use the lowest-frequency shift as a consistency check, not an independent label."""
    p = centering["class_prob"]
    shifts = centering["shifts"]
    stable = centering["reliable"]
    bands = diagnostics["band_shift"]
    n = len(p)
    if not (0 < confidence <= 1 and 0 < tolerance < math.inf):
        raise ValueError("Invalid selection thresholds")
    if (p.ndim != 2 or not n or p.shape[1] < 1 or shifts.shape != (n, 2)
            or stable.shape != (n,) or stable.dtype != np.bool_
            or bands.ndim != 3 or bands.shape[1] < 2 or bands.shape[::2] != (n, 2)
            or not all(np.isfinite(x).all() for x in (p, shifts, bands))
            or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=2e-5)
            or not np.array_equal(p.argmax(1), centering["class_id"])):
        raise ValueError("Invalid class or frequency-band assignments")
    gap = np.linalg.norm(bands[:, 0] - shifts, axis=1)
    eligible = stable & (p.max(1) >= confidence)
    return eligible & (gap <= tolerance), eligible, gap


class RescueGrid:
    """Q49 in residual dy,dx after prealignment. Only proposals move between visits.

    The 4 x 6 global strata each cycle over 4 x 3 subcells, giving a 16 x 18
    absolute mesh in 12 visits. The balance denominator is the combined point
    density of both quadratures. Its reciprocal is the effective area per node.
    """
    extent = 32.
    half_width = 5.
    sigma_local = 3.5
    sigma_global = 10.
    global_fraction = .1

    def __init__(self, centers, *, extent=32., half_width=5., sigma_local=3.5,
                 sigma_global=10., global_fraction=.1, tolerance=4.):
        if not (0 < half_width < extent < math.inf and 0 < global_fraction < 1
                and all(0 < x < math.inf for x in (sigma_local, sigma_global, tolerance))):
            raise ValueError("Invalid translation geometry or prior")
        self.extent, self.half_width = extent, half_width
        self.sigma_local, self.sigma_global = sigma_local, sigma_global
        self.global_fraction, self.tolerance = global_fraction, tolerance
        if (centers.ndim != 2 or centers.shape[1] != 2 or not centers.is_floating_point()
                or not torch.isfinite(centers).all()):
            raise ValueError("Expected finite [N,2] Stage0 shifts")
        self.center = centers
        self.anchor = torch.zeros_like(centers)
        self.visits = torch.zeros(len(centers), device=centers.device, dtype=torch.long)
        self.remote = torch.zeros_like(self.visits)
        axis = torch.arange(-2, 3, device=centers.device, dtype=centers.dtype)
        self.local = torch.cartesian_prod(axis, axis) * (2*self.half_width/5)
        tiles = torch.cartesian_prod(*(torch.arange(k, device=centers.device) for k in (4, 6)))
        self.cells = tiles * tiles.new_tensor([4, 3])
        self.pitch = centers.new_tensor([2*self.extent/16, 2*self.extent/18])

    def grid(self, ids):
        base = self.center[ids]
        bound = self.extent-self.half_width
        anchor = (base+self.anchor[ids]).clamp(-bound, bound)
        local = anchor[:, None]+self.local
        # Coprime stride and per-row phase avoid synchronized global samples.
        phase = (self.visits[ids]*5 + ids) % 12
        sub = torch.stack((phase % 4, phase % 3), -1)
        wide = (self.cells[None]+sub[:, None]+.5)*self.pitch-self.extent
        absolute = torch.cat((local, wide), dim=1)
        residual = absolute-base[:, None]
        inside = ((absolute-anchor[:, None]).abs() < self.half_width).all(-1)
        density = 24/(2*self.extent)**2 + inside.to(base.dtype)*(25/(2*self.half_width)**2)
        # Both 2-D Gaussian components are densities in the same physical units.
        def log_density(x, sigma, weight):
            return math.log(weight/(2*math.pi*sigma**2))-x.square().sum(-1)/(2*sigma**2)
        mix = self.global_fraction
        lp = torch.logaddexp(log_density(residual, self.sigma_local, 1-mix),
                             log_density(absolute, self.sigma_global, mix))
        return residual, (lp-density.log()).log_softmax(1)

    def update(self, ids, shifts, marginal):
        # Keep the mode for refinement even if a bimodal mean lies between peaks.
        # Require support for a remote move, avoiding arbitrary jumps on flat data.
        peak = shifts.gather(1, marginal.argmax(1)[:, None, None].expand(-1, 1, 2)).squeeze(1)
        nearby = (shifts-peak[:, None]).square().sum(-1) <= self.tolerance**2
        w = marginal*nearby
        mass = w.sum(1, keepdim=True)
        target = (w[..., None]*shifts).sum(1)/mass.clamp_min(1e-12)
        self.anchor[ids] = torch.where(mass >= .5, target, self.anchor[ids])
        self.visits[ids] += 1
        self.remote[ids] += (self.anchor[ids].abs().amax(1) > self.sigma_global).long()


class RescueCache:
    """Sufficient statistics for changing map coordinates on a non-product mesh."""

    def __init__(self, search):
        self.search = search
        self.mean = torch.zeros_like(search.center)
        self.axes = self.mean.new_zeros((len(self.mean), 2, 3))
        self.valid = torch.zeros_like(search.visits, dtype=torch.bool)

    def put(self, ids, rotations, shifts, normal, post):
        joint = normal[:, :, None]*post
        self.mean[ids] = (joint.sum(1)[..., None]*shifts).sum(1)
        # E[S + (R^T c)_yx] = E[S] + E[(R^T)_yx] c for a fixed map offset c.
        self.axes[ids] = (joint.sum(2)[..., None, None]*rotations.transpose(-2, -1)[:, :, [1, 0]]).sum(1)
        self.valid[ids] = True

    def transport(self, frame, center, old_r, old_s, est, mass, axis):
        if not self.valid.all() or not torch.allclose(self.mean, est, atol=3e-5, rtol=0):
            raise ValueError("Incomplete or inconsistent pose cache at D2 switch")
        delta = self.axes @ center.to(self.axes)
        est.add_(delta)
        self.search.anchor.add_(delta)
        old_s.add_((old_r.transpose(-1, -2) @ center.to(old_r))[:, [1, 0]])
        old_r.copy_(frame.to(old_r) @ old_r)
        return dict(particles=len(est), mean_correction_px=float(delta.norm(dim=1).mean()))

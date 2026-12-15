"""Geometry and input contract for a single-species 2D / preliminary 3D / 2D cycle."""
from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
import torch

from .preliminary import RescueGrid
from ..protein_size import protein_diameter_angstrom

ARRAYS = ("spectra", "ctf", "math_v3/noise_regression", "math_v3/signal_prior_regression")
FILES = (*ARRAYS, "half_ids")


def array(folder, name):
    return np.load(Path(folder)/(name+".npy"), mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class ProteinProfile:
    source: Path
    rows: int
    box: int
    pixel: float
    diameter: float
    classes: int
    confidence: float
    tolerance: float
    extent: float
    cutoff: float
    seed: int

    @classmethod
    def inspect(cls, source, *, mass_kda=None, diameter_a=None, classes=24, confidence=.95,
                tolerance_a=None, extent_a=None, cutoff_a=6., seed=17):
        source = Path(source).resolve()
        if (mass_kda is None) == (diameter_a is None):
            raise ValueError("Provide assembly mass or particle diameter")
        diameter = protein_diameter_angstrom(mass_kda) if mass_kda is not None else diameter_a
        obs, ct, noise, tau, half = (array(source, name) for name in FILES)
        n, d, width = obs.shape
        if d < 32 or d % 2 or width != d//2+1 or obs.dtype != np.complex64:
            raise ValueError("Expected complex64 rFFT [N,D,D//2+1] with even D >= 32")
        if not (2 <= classes <= n and 0 < confidence <= 1 and 0 <= seed < 2**31):
            raise ValueError("Invalid classes, confidence or seed")
        if half.shape != (n,) or half.dtype.kind not in "iu" or not np.array_equal(np.unique(half), [0, 1]):
            raise ValueError("Expected original 0/1 half IDs")
        if ct.shape != (n, 9) or ct.dtype != np.float32 or not np.isfinite(ct).all():
            raise ValueError("Expected finite float32 CTF [N,9]")
        pixel = float(ct[0, 6])
        if (pixel <= 0 or not np.allclose(ct[:, 6], pixel, atol=0, rtol=1e-5)
                or (ct[:, 3] <= 0).any() or (ct[:, 7] < 0).any() or (abs(ct[:, 5]-.5) > .5).any()):
            raise ValueError("Invalid CTF or mixed pixel sizes, resample onto a common grid")
        for a in (noise, tau):
            if (a.shape != (width,) or a.dtype != np.float32 or not np.isfinite(a).all()
                    or not (a > 0).all()):
                raise ValueError("Expected positive float32 shell profiles of length D//2+1")
        if not 0 < diameter <= .8*d*pixel:
            raise ValueError("Diameter must fit inside 80% of the field including mask clearance")
        tolerance = (.08*diameter if tolerance_a is None else tolerance_a)/pixel
        extent = min(d/4, (d-diameter/pixel)/2) if extent_a is None else extent_a/pixel
        if not (0 < tolerance < extent/1.25 and extent <= (d-diameter/pixel)/2):
            raise ValueError("Translation search must fit the particle and local refinement window")
        if not 0 < cutoff_a < math.inf or d*pixel/cutoff_a < 6:
            raise ValueError("Preliminary cutoff must include at least six shells")
        return cls(source, n, d, pixel, diameter, classes, confidence, tolerance, extent, cutoff_a, seed)

    def metadata(self):
        return dict(asdict(self), source=str(self.source))

    @property
    def radii(self):
        high = min(24., self.box/2-2, self.box*self.pixel/self.cutoff)
        low = min(8., high*.65, max(4., 3*self.box*self.pixel/self.diameter))
        return np.linspace(low, high, 5).tolist()

    @property
    def fixed_radii(self):
        a, b, c, _, e = self.radii
        return [a, b, c, e, e, e]

    @property
    def support(self):
        # Use a wider mask than the equal-volume diameter for non-spherical shapes.
        frac = self.diameter / (self.box*self.pixel)
        return [self.box/2*min(.84, 1.35*frac), self.box/2*min(.97, 1.75*frac)]

    def grid(self, center):
        return RescueGrid(center, extent=self.extent, half_width=1.25*self.tolerance,
                          sigma_local=.875*self.tolerance, sigma_global=self.extent/3.2,
                          tolerance=self.tolerance)

    def configure(self, cfg):
        a, b, c, d, e = self.radii
        step = max(1, round(self.extent/8))
        cfg.update(profile=self.metadata(), seed=self.seed, pixel_angstrom=self.pixel,
                   search_diameter_angstrom=self.diameter, search_taper="disk_power_v1",
                   search_characteristic_shell=self.box*self.pixel/self.diameter,
                   radii=[a, a, b, c, d, d]+[e]*(cfg["epochs"]-6), initial_radius=a,
                   center_freeze_epoch=6, particle_window=[x*2/self.box for x in self.support],
                   coarse_grid=[max(1, int(self.extent//step))*step, step],
                   coarse_fit_radius=a, coarse_score_shell=max(2, round(.6*a)),
                   recenter_max_px=self.tolerance, stop_recenter_px=self.tolerance/8,
                   stop_shift_p90_px=self.tolerance/4, reliability_px=self.tolerance,
                   extent_px=self.extent*.75, expanded_extent_px=self.extent,
                   sigma_px=self.extent/3.2)
        cfg["pose_consistency"]["tolerance_px"] = self.tolerance

    def load(self, device, *, folder=None, limit=None):
        folder = self.source if folder is None else folder
        out = []
        for key in ARRAYS:
            a = array(folder, key)
            if key in ARRAYS[:2]:
                a = a[:limit]
            t = torch.from_numpy(a.copy()).to(device)
            if not torch.isfinite(t).all():
                raise ValueError(f"Nonfinite {key}")
            out.append(t)
        return tuple(out)

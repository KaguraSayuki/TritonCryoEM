"""Spherical fundamental domains for a global polar search with all rolls.

Volume symmetries act on the left, detector rotations on the right. One
equal-weight representative per orbit is sufficient for a uniform orientation
prior. The common orbit multiplicity cancels in posterior normalization.
The new quadrature is not a subset of the old full-sphere Fibonacci bank.
"""
from functools import lru_cache
import hashlib
import math

import numpy as np
import torch

from ._refinement_common import fp64_device
from .symmetry import (
    cubic_conjugacy_frame, is_exact_cubic_lattice_group,
    point_group64, symmetrize_halfspace_cubic_exact,
)


def map_symmetry_frame(name):
    """Return the rotation from canonical xyz to map xyz and the map group."""
    pair = cubic_conjugacy_frame(name)
    if pair is None:
        return np.eye(3), point_group64(name)
    u, group = pair
    return u.T, group


def lattice_subgroup(group):
    """Only use actual signed permutations, including for interpolated groups."""
    a = group.detach().cpu().double()
    h = a[(a == a.round()).all(dim=(1, 2))]
    if not is_exact_cubic_lattice_group(h):
        raise ValueError("Invalid lattice subgroup")
    return h


def domain_size(full_views, order):
    # Two or more logical chunks keep the row Top16 path active even at Q=25.
    if order <= 1:
        return full_views
    return min(full_views, max(128, 64 * math.ceil(full_views / (64 * order))))


def view_chunk(views):
    return next((c for c in (256, 128, 64) if c < views and views % c == 0), 256)


@lru_cache(maxsize=32)
def _domain_frames(count, operators):
    """Partition equal mass in a spherical Dirichlet cell, avoiding padded views."""
    g = np.asarray(operators, dtype=np.float64).reshape(-1, 3, 3)
    # Distinct nonzero absolute coordinates give a trivial cubic stabilizer.
    anchor = np.array([.79, .463, .279])
    # Fold a much finer Fibonacci mesh and split by sample count. Each leaf
    # represents exactly the same number of area samples, even for T and O.
    per_cell = 32 * len(g)
    size = count * per_cell
    i = np.arange(size) + .5
    z = 1 - 2 * i / size
    az = i * (math.pi * (3 - math.sqrt(5)))
    r = np.sqrt(1 - z*z)
    normals = np.column_stack((r*np.cos(az), r*np.sin(az), z))
    best = (normals @ (anchor @ g).T).argmax(1)
    folded = np.einsum("nij,nj->ni", g[best], normals)

    def split(points, n):
        if n == 1:
            return [points.mean(0)]
        axis = np.ptp(points, axis=0).argmax()
        mid = (n // 2) * per_cell
        ordered = points[points[:, axis].argpartition(mid)]
        return split(ordered[:mid], n//2) + split(ordered[mid:], n-n//2)

    v = np.array(split(folded, count))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    helper = np.zeros_like(v)
    helper[:, 2] = 1
    helper[np.abs(v[:, 2]) > .9] = [0, 1, 0]
    x = np.cross(helper, v)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.stack((x, np.cross(v, x), v), axis=-1)


def polar_view_bank(volume, group, full_views, *, tolerance=1e-5):
    """Check the actual E template in map coordinates before reducing views.

    A failed check preserves the original global grid. This is a numerical
    check of the imposed constraint, not independent evidence for symmetry.
    """
    h = lattice_subgroup(group)
    count = domain_size(full_views, len(h))
    info = dict(full_views=full_views, views=full_views, group_order=len(group),
                lattice_order=len(h), orbit_size=1, relative_error=None,
                mode="full", tolerance=tolerance)
    if count == full_views:
        info["reason"] = "no usable lattice reduction"
        return None, info
    wide = fp64_device(volume.device)
    vol64 = volume.to(wide).to(torch.complex128)
    projected, _ = symmetrize_halfspace_cubic_exact(
        vol64, torch.zeros_like(vol64.real, dtype=torch.float64),
        h, average=True)
    error = float((vol64 - projected).norm() / vol64.norm())
    if not math.isfinite(error) or error > tolerance:
        info.update(reason="template symmetry check failed",
                    relative_error=error if math.isfinite(error) else None)
        return None, info
    frames = _domain_frames(count, tuple(h.numpy().ravel()))
    info.update(mode="spherical_domain", views=count, orbit_size=len(h),
                relative_error=error, frame_sha256=hashlib.sha256(frames.tobytes()).hexdigest())
    return torch.tensor(frames, device=volume.device, dtype=volume.real.dtype), info

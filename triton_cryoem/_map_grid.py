"""Check registration of MRC half-maps and masks before FSC or sharpening."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mrcfile
import numpy as np


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, ...]
    pixel: float
    start: tuple[int, int, int]
    origin: tuple[float, float, float]

    @classmethod
    def read(cls, handle, path, pixel):
        h = handle.header
        if (int(h.mapc), int(h.mapr), int(h.maps)) != (1, 2, 3):
            raise ValueError(f"{path}: expected MRC axes mapc,mapr,maps = 1,2,3")
        shape = handle.data.shape
        if len(shape) != 3 or len(set(shape)) != 1 or shape[0] < 4 or shape[0] % 2:
            raise ValueError(f"{path}: expected an even cubic 3D map")
        voxel = tuple(float(handle.voxel_size[k]) for k in "xyz")
        # Only missing sampling may be supplied by the caller. Never reinterpret
        # known data on a conflicting grid, even if --apix is supplied.
        if all(v == 0 for v in voxel) and pixel is not None:
            voxel = (float(pixel),) * 3
        apix = float(pixel) if pixel is not None else voxel[0]
        if not math.isfinite(apix) or apix <= 0 or not all(
            v > 0 and math.isclose(v, apix, rel_tol=1e-6) for v in voxel
        ):
            raise ValueError(f"{path}: expected positive isotropic sampling consistent with pixel_size_A, got {voxel}")
        origin = tuple(float(h.origin[k]) for k in "xyz")
        if not all(map(math.isfinite, origin)):
            raise ValueError(f"{path}: non-finite MRC origin")
        return cls(shape, apix, (int(h.nxstart), int(h.nystart), int(h.nzstart)), origin)

    def check(self, other, path):
        if self.shape != other.shape or self.start != other.start or not np.allclose(
            self.origin, other.origin, atol=1e-5, rtol=0
        ):
            raise ValueError(f"{path}: shape, grid start or origin differs from the first half-map")
        if not math.isclose(self.pixel, other.pixel, rel_tol=1e-6):
            raise ValueError(f"{path}: sampling {other.pixel} differs from {self.pixel} Å/px")


def read_registered_maps(half1: Path, half2: Path, mask_path, pixel):
    if half1.samefile(half2):
        raise ValueError("Half-maps must refer to different files")
    paths = [half1, half2]
    if mask_path is not None:
        paths.append(Path(mask_path))
    arrays = []
    reference = None
    for path in paths:
        with mrcfile.open(path, permissive=False) as handle:
            grid = Grid.read(handle, path, pixel)
            if reference is None:
                reference = grid
            else:
                reference.check(grid, path)
            arrays.append(np.array(handle.data, dtype=np.float32, copy=True))
    return arrays[0], arrays[1], arrays[2] if mask_path is not None else None, reference

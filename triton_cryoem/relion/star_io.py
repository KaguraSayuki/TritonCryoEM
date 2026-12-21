"""STAR parser/writer, RELION coordinate/CTF conversions, MRC I/O, and pipeline output nodes."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import uuid

import mrcfile
import numpy as np
import torch
import torch.nn.functional as F

from .._star import Block, Loop, _control, integer, number, parse_star, read_star
from ..symmetry import point_group64


def _quote(value) -> str:
    value = str(value)
    if not value:
        return "''"
    if "\n" not in value and not any(c.isspace() for c in value):
        if value[0] not in "_#;'\"" and not _control((value, False)):
            return value
    if "\n" not in value:
        for quote in ("'", '"'):
            if quote not in value:
                return quote + value + quote
    if any(line.startswith(";") for line in value.splitlines()[1:]):
        raise ValueError("Value cannot be represented as a STAR text field")
    return ";" + value + "\n;"


def star_text(blocks: list[Block]) -> str:
    lines = []
    for block in blocks:
        lines += ["data_" + block.name, ""]
        for key, value in block.values.items():
            encoded = _quote(value)
            lines += [key, encoded] if encoded.startswith(";") else [key + " " + encoded]
        for loop in block.loops:
            lines += ["", "loop_"]
            lines += [f"{name} #{i + 1}" for i, name in enumerate(loop.columns)]
            for row in loop.rows:
                encoded = [_quote(row[name]) for name in loop.columns]
                if any(item.startswith(";") for item in encoded):
                    lines.extend(encoded)
                else:
                    lines.append(" ".join(encoded))
        lines.append("")
    return "\n".join(lines) + "\n"


def atomic_text(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_star(path, blocks: list[Block]) -> None:
    atomic_text(path, star_text(blocks))


# ---------------------------------------------------------------------------
# RELION <-> TritonCryoEM Coordinate, Origin, and CTF Conversions
# ---------------------------------------------------------------------------
def euler_zyz_to_triton_R(rot_deg, tilt_deg, psi_deg) -> np.ndarray:
    """RELION `(rlnAngleRot, rlnAngleTilt, rlnAnglePsi)` -> `R_Triton = A_RELION^T = Z(a) Y(b) Z(p)`."""
    a, b, p = np.broadcast_arrays(
        np.asarray(rot_deg, dtype=np.float64),
        np.asarray(tilt_deg, dtype=np.float64),
        np.asarray(psi_deg, dtype=np.float64),
    )
    if not all(np.isfinite(x).all() for x in (a, b, p)):
        raise ValueError("Euler angles must be finite")
    a, b, p = np.deg2rad(a), np.deg2rad(b), np.deg2rad(p)
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cp, sp = np.cos(p), np.sin(p)
    return np.stack(
        [
            ca * cb * cp - sa * sp,
            -ca * cb * sp - sa * cp,
            ca * sb,
            sa * cb * cp + ca * sp,
            -sa * cb * sp + ca * cp,
            sa * sb,
            -sb * cp,
            sb * sp,
            cb,
        ],
        axis=-1,
    ).reshape(a.shape + (3, 3))


def triton_R_to_euler_zyz(R) -> np.ndarray:
    """Inverse `R_Triton -> (rlnAngleRot, rlnAngleTilt, rlnAnglePsi)` in degrees."""
    R = np.asarray(R, dtype=np.float64)
    if R.shape[-2:] != (3, 3) or not np.isfinite(R).all():
        raise ValueError("Expected finite [..., 3, 3] rotations")
    if not np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=2e-5, rtol=0) or not np.allclose(
        np.linalg.det(R), 1.0, atol=2e-5, rtol=0
    ):
        raise ValueError("Expected proper rotations (det = +1)")

    sine = np.hypot(R[..., 0, 2], R[..., 1, 2])
    a = np.arctan2(R[..., 1, 2], R[..., 0, 2])
    b = np.arctan2(sine, R[..., 2, 2])
    p = np.arctan2(R[..., 2, 1], -R[..., 2, 0])
    singular = sine <= 1e-8
    p_singular = np.where(
        R[..., 2, 2] >= 0,
        np.arctan2(R[..., 1, 0], R[..., 0, 0]),
        np.arctan2(R[..., 1, 0], -R[..., 0, 0]),
    )
    a = np.where(singular, 0.0, a)
    p = np.where(singular, p_singular, p)
    angles = np.rad2deg(np.stack((a, b, p), axis=-1))
    angles[..., 0] = (angles[..., 0] + 180.0) % 360.0 - 180.0
    angles[..., 2] = (angles[..., 2] + 180.0) % 360.0 - 180.0
    return angles


def relion_origins_to_shifts(x, y, pixel_size=1.0, *, angstrom: bool = False) -> np.ndarray:
    x, y, a = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(pixel_size, dtype=np.float64),
    )
    if not np.isfinite([x, y, a]).all() or np.any(a <= 0):
        raise ValueError("Invalid origin or pixel size")
    scale = a if angstrom else 1.0
    return np.stack((-y / scale, -x / scale), axis=-1)


def shifts_to_relion_origins(shifts, pixel_size=1.0, *, angstrom: bool = False) -> np.ndarray:
    shifts = np.asarray(shifts, dtype=np.float64)
    a = np.asarray(pixel_size, dtype=np.float64)
    if shifts.shape[-1] != 2 or not np.isfinite(shifts).all() or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("Invalid shifts or pixel size")
    scale = a if angstrom else 1.0
    return np.stack((-shifts[..., 1] * scale, -shifts[..., 0] * scale), axis=-1)


def wavelength_A(voltage_kV) -> np.ndarray:
    voltage = np.asarray(voltage_kV, dtype=np.float64) * 1000.0
    if not np.isfinite(voltage).all() or np.any(voltage <= 0):
        raise ValueError("Voltage must be positive")
    return 12.2643247 / np.sqrt(voltage * (1.0 + 0.978466e-6 * voltage))


def build_point_group_symmetry(sym: str) -> np.ndarray:
    """Return canonical float64 `[|G|, 3, 3]` RELION point-group rotation matrices."""
    return np.array(point_group64(sym), dtype=np.float64, copy=True)


# ---------------------------------------------------------------------------
# MRC I/O & Memory-Bounded Streaming Particle Reader
# ---------------------------------------------------------------------------
def _check_axes(handle, path) -> None:
    axes = tuple(int(handle.header[k]) for k in ("mapc", "mapr", "maps"))
    if axes != (1, 2, 3):
        raise ValueError(f"{path}: expected MRC axes mapc,mapr,maps = 1,2,3")


def _evict_page_cache(path: Path) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def read_mrc(path):
    with mrcfile.open(path, permissive=False) as handle:
        _check_axes(handle, path)
        data = np.asarray(handle.data, dtype=np.float32).copy()
        pixel = tuple(float(handle.voxel_size[k]) for k in ("x", "y", "z"))
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: nonfinite MRC values")
    return data, pixel


def write_mrc(path, data, pixel_size: float) -> None:
    path = Path(path)
    data = np.ascontiguousarray(data, dtype=np.float32)
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError("Output must be a finite 3-D volume")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with mrcfile.new(temporary, overwrite=False) as handle:
            handle.set_data(data)
            handle.set_volume()
            handle.voxel_size = float(pixel_size)
            handle.header.mapc = 1
            handle.header.mapr = 2
            handle.header.maps = 3
            handle.update_header_stats()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_mrc_stack(path, data, pixel_size: float) -> None:
    """Atomically write a 2D image stack (e.g., `run_classes.mrcs`) with isotropic pixel size."""
    path = Path(path)
    data = np.ascontiguousarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data[None]
    if data.ndim != 3 or data.shape[0] < 1 or not np.isfinite(data).all():
        raise ValueError("Output must be a finite 2-D image stack [K, H, W]")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with mrcfile.new(temporary, overwrite=False) as handle:
            handle.set_data(data)
            handle.set_image_stack()
            handle.voxel_size = float(pixel_size)
            handle.header.mapc = 1
            handle.header.mapr = 2
            handle.header.maps = 3
            handle.update_header_stats()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _is_zero_zernike(raw: str) -> bool:
    """Allow empty or all-zero Zernike arrays written by RELION 4/5 (e.g. `[0,0,0,0,0,0]`)."""
    text = str(raw).strip()
    if text in (".", "?", "", "[]"):
        return True
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return True
        tokens = [tok for tok in re.split(r"[\s,]+", inner) if tok]
        try:
            values = [float(tok) for tok in tokens]
        except ValueError:
            return False
        return all(math.isfinite(v) and abs(v) <= 1e-12 for v in values)
    return False


def _resolve_input(name: str, star_path: Path) -> Path:
    path = Path(name)
    candidates = (
        [path]
        if path.is_absolute()
        else [Path.cwd() / path, *[parent / path for parent in Path(star_path).resolve().parents]]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve input {name!r} from {star_path}")


def _check_supported_metadata(meta: dict) -> None:
    for key in (
        "_rlnCtfDataAreCtfPremultiplied",
        "_rlnCtfDataArePhaseFlipped",
        "_rlnBeamTiltX",
        "_rlnBeamTiltY",
    ):
        if number(meta, key, 0) != 0:
            raise ValueError(f"Unsupported image correction: {key}")
    for key in ("_rlnOddZernike", "_rlnEvenZernike"):
        if key in meta and not _is_zero_zernike(meta[key]):
            raise ValueError(f"Unsupported aberration metadata: {key}")
    for key in ("_rlnMtfFileName", "_rlnCtfImage"):
        if meta.get(key, "") not in ("", ".", "?"):
            raise ValueError(f"Unsupported correction file: {key}")
    for key, expected in (
        ("_rlnMagMat00", 1),
        ("_rlnMagMat11", 1),
        ("_rlnMagMat01", 0),
        ("_rlnMagMat10", 0),
        ("_rlnCtfScalefactor", 1),
    ):
        if not math.isclose(number(meta, key, expected), expected, abs_tol=1e-8):
            raise ValueError(f"Unsupported correction: {key}")
    if integer(meta, "_rlnImageDimensionality", 2) != 2:
        raise ValueError("Only conventional 2-D SPA particles are supported")



def load_user_mask(filename, output_pixel: float, size: int) -> np.ndarray:
    """Read and resample an isotropic 3D soft mask `.mrc` onto `(size, size, size)` in `[0, 1]`."""
    data, pixels = read_mrc(filename)
    if (
        data.ndim != 3
        or len(set(data.shape)) != 1
        or min(pixels) <= 0
        or not np.allclose(pixels, pixels[0], atol=1e-6)
    ):
        raise ValueError("Input 3-D mask must be cubic with isotropic pixels")
    if data.min() < -1e-4 or data.max() > 1.0 + 1e-4:
        raise ValueError("Input 3-D mask values must lie in [0, 1]")
    data = np.clip(data, 0.0, 1.0)
    if data.shape[0] == size and math.isclose(float(pixels[0]), float(output_pixel), rel_tol=1e-5, abs_tol=1e-6):
        mask = data.astype(np.float32, copy=False)
    else:
        src_n = data.shape[0]
        coord = (torch.arange(size, dtype=torch.float32) - size // 2) * (float(output_pixel) / float(pixels[0])) + src_n // 2
        norm = 2.0 * (coord + 0.5) / src_n - 1.0
        zz, yy, xx = torch.meshgrid(norm, norm, norm, indexing="ij")
        grid = torch.stack((xx, yy, zz), dim=-1)[None]
        src = torch.from_numpy(data)[None, None]
        sampled = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
        mask = sampled.clamp(0.0, 1.0).numpy().astype(np.float32, copy=False)
    if float(mask.max()) <= 0.0:
        raise ValueError("Input 3-D mask is empty after resampling")
    return mask



def write_output_nodes(
    directory,
    *,
    include_halfmaps: bool = True,
    include_volume: bool = True,
    include_mask: bool = False,
    include_classes: bool = False,
) -> None:
    directory = Path(directory)
    entries = [
        ("run_data.star", "ParticleGroupMetadata.star.relion", "3"),
    ]
    if include_volume:
        entries.append(("run_class001.mrc", "DensityMap.mrc", "6"))
    if include_halfmaps:
        entries.extend(
            (f"run_half{half}_class001_unfil.mrc", "DensityMap.mrc.halfmap", "10")
            for half in (1, 2)
        )
    if include_mask:
        entries.append(("mask.mrc", "Mask3D.mrc", "7"))
    if include_classes:
        entries.append(("run_classes.mrcs", "Image2DGroupMetadata.mrcs.classaverages", "8"))
    columns = ["_rlnPipeLineNodeName", "_rlnPipeLineNodeTypeLabel", "_rlnPipeLineNodeType"]
    rows = [dict(zip(columns, ((directory / name).as_posix(), label, code))) for name, label, code in entries]
    write_star(directory / "RELION_OUTPUT_NODES.star", [Block("output_nodes", loops=[Loop(columns, rows)])])


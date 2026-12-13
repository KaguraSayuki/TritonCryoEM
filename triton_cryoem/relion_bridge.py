"""Zero-hassle RELION 3.0 / 3.1 / 4.0 / 5.0 SPA drop-in bridge (`triton-cryoem-relion`).

Supports two official RELION workflows with zero C++ compilation of RELION:
1. Mode A — RELION GUI `External` Job Tab:
   `triton-cryoem-relion --o External/jobXXX/ --in_parts Select/jobYYY/particles.star [--in_3dref init.mrc]`
   Reads legacy (`data_images`) and modern (`data_optics` + `data_particles`) `.star` files,
   executes GPU reconstruction or multi-stage local `(SO(3) x R^2)` + defocus refinement
   across AMD ROCm and NVIDIA CUDA, applies exact cubic-lattice symmetry collapse (`O`, `D4`,
   `D2`, `C4`, `C2`, `C1`) or full symmetry expansion (`Cn`, `Dn`, `T`, `I1`, `I2`), and writes
   unfiltered Gold-Standard half-maps (`run_half1/2_class001_unfil.mrc`), postprocessed map
   (`run_class001.mrc`), `run_data.star`, `RELION_OUTPUT_NODES.star`, and `RELION_JOB_EXIT_SUCCESS`.
   `--mode abinitio` instead estimates an initial map and particle poses without a reference
   or input pose priors, writing `run_class001.mrc` and `run_data.star` for later refinement.
2. Mode B — Official `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` Hook:
   `triton-cryoem-relion <run_itXXX_halfY_classZZZ_external_reconstruct.star>`
   Executes direct Bayesian Wiener Fourier inversion and radial `sinc^2` gridding correction.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
import uuid
import warnings

import mrcfile
import numpy as np
import torch
import torch.nn.functional as F

from .distributed import DevicePool
from .symmetry import (
    build_point_group,
    is_exact_cubic_lattice_group,
    point_group64,
    symmetrize_halfspace_cubic_exact,
)


# ---------------------------------------------------------------------------
# STAR parser & writer (preserves block structure, column order, unknown fields)
# ---------------------------------------------------------------------------
@dataclass
class Loop:
    columns: list[str]
    rows: list[dict[str, str]]


@dataclass
class Block:
    name: str
    values: dict[str, str] = field(default_factory=dict)
    loops: list[Loop] = field(default_factory=list)


def _tokens(text: str):
    lines = iter(enumerate(text.splitlines(), 1))
    for line_number, line in lines:
        if line.startswith(";"):
            parts = [line[1:]]
            for _, line in lines:
                if line.startswith(";"):
                    if line[1:].strip():
                        raise ValueError("Text after STAR semicolon delimiter")
                    break
                parts.append(line)
            else:
                raise ValueError("Unterminated STAR text field")
            yield "\n".join(parts), True
            continue

        i = 0
        while i < len(line):
            if line[i].isspace():
                i += 1
                continue
            if line[i] == "#":
                break
            if line[i] in "'\"":
                quote, start = line[i], i + 1
                i += 1
                while i < len(line):
                    if line[i] == quote and (i + 1 == len(line) or line[i + 1].isspace()):
                        yield line[start:i], True
                        i += 1
                        break
                    i += 1
                else:
                    raise ValueError(f"Unclosed STAR quote on line {line_number}")
            else:
                start = i
                while i < len(line) and not line[i].isspace():
                    i += 1
                yield line[start:i], False


def _control(token) -> bool:
    value, quoted = token
    return not quoted and (
        value.startswith("_")
        or value.lower().startswith("data_")
        or value.lower() in {"loop_", "stop_", "global_"}
        or value.lower().startswith("save_")
    )


def parse_star(text: str) -> list[Block]:
    tokens, blocks, i, current = list(_tokens(text)), [], 0, None
    while i < len(tokens):
        value, quoted = tokens[i]
        key = value.lower()

        if not quoted and key.startswith("data_"):
            if any(b.name == value[5:] for b in blocks):
                raise ValueError("Duplicate STAR block")
            current = Block(value[5:])
            blocks.append(current)
            i += 1
        elif current is None:
            raise ValueError("STAR content must start with data_")
        elif not quoted and key == "loop_":
            i += 1
            columns = []
            while i < len(tokens) and not tokens[i][1] and tokens[i][0].startswith("_"):
                columns.append(tokens[i][0])
                i += 1
            if not columns or len(columns) != len(set(columns)):
                raise ValueError("Missing or duplicate loop columns")

            values = []
            while i < len(tokens) and not _control(tokens[i]):
                values.append(tokens[i][0])
                i += 1
            if len(values) % len(columns):
                raise ValueError("Incomplete STAR loop row")

            rows = [
                dict(zip(columns, values[j : j + len(columns)]))
                for j in range(0, len(values), len(columns))
            ]
            current.loops.append(Loop(columns, rows))
            if i < len(tokens) and tokens[i] == ("stop_", False):
                i += 1
        elif not quoted and value.startswith("_"):
            if value in current.values or i + 1 >= len(tokens) or _control(tokens[i + 1]):
                raise ValueError(f"Missing or duplicate scalar {value}")
            current.values[value] = tokens[i + 1][0]
            i += 2
        else:
            raise ValueError(f"Unsupported STAR construct {value!r}")
    return blocks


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


def read_star(path) -> list[Block]:
    return parse_star(Path(path).read_text(encoding="utf-8-sig"))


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


def number(values: dict, key: str, default=None) -> float:
    value = values.get(key)
    if value is None or value in (".", "?"):
        if default is None:
            raise ValueError(f"Missing required field {key}")
        value = default
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def integer(values: dict, key: str, default=None) -> int:
    value = number(values, key, default)
    if value != math.floor(value):
        raise ValueError(f"{key} must be an integer")
    return int(value)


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
        if key in meta and meta[key] not in (".", "?", "", "[]"):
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


class Particles:
    def __init__(self, path, *, ignore_pose_priors: bool = False, require_halfsets: bool = True):
        self.path = Path(path)
        self.blocks = read_star(path)
        self.pose_priors_ignored = bool(ignore_pose_priors)
        if ignore_pose_priors:
            # Remove, rather than parse, pose metadata: even malformed or conflicting
            # priors must not affect a reference-free initial reconstruction or its output.
            for block in self.blocks:
                for key in list(block.values):
                    if key.startswith(("_rlnAngle", "_rlnOrigin")):
                        del block.values[key]
                for loop in block.loops:
                    pose_keys = [key for key in loop.columns if key.startswith(("_rlnAngle", "_rlnOrigin"))]
                    loop.columns[:] = [key for key in loop.columns if key not in pose_keys]
                    for row in loop.rows:
                        for key in pose_keys:
                            row.pop(key, None)
        candidates = [
            (block, loop)
            for block in self.blocks
            for loop in block.loops
            if "_rlnImageName" in loop.columns
        ]
        if len(candidates) != 1:
            raise ValueError("Expected exactly one particle loop")
        self.block, self.loop = candidates[0]
        self.rows = self.loop.rows
        if len(self.rows) < 2:
            raise ValueError("At least two particles are required")

        optics = {}
        optics_blocks = [b for b in self.blocks if b.name == "optics"]
        for block in optics_blocks:
            for loop in block.loops:
                if "_rlnOpticsGroup" not in loop.columns:
                    continue
                for row in loop.rows:
                    group = integer(row, "_rlnOpticsGroup")
                    if group in optics:
                        raise ValueError("Duplicate optics group")
                    optics[group] = dict(block.values, **row)
        self.modern = bool(optics_blocks)
        if self.modern and not optics:
            raise ValueError("Empty or malformed optics table")

        rotations, shifts, ctfs, pixels, norms = [], [], [], [], []
        self.identities, self.groups, self.sizes = [], {}, []
        headers = {}

        for row_id, row in enumerate(self.rows):
            group_meta = {}
            if self.modern:
                group_id = integer(row, "_rlnOpticsGroup")
                if group_id not in optics:
                    raise ValueError(f"Unknown optics group {group_id}")
                group_meta = optics[group_id]
            meta = dict(self.block.values, **group_meta)
            meta.update(row)
            _check_supported_metadata(meta)

            if "_rlnImagePixelSize" in meta:
                pixel = number(meta, "_rlnImagePixelSize")
            else:
                pixel = 1e4 * number(meta, "_rlnDetectorPixelSize") / number(meta, "_rlnMagnification")
            if pixel <= 0:
                raise ValueError("Pixel size must be positive")
            pixels.append(pixel)

            if ignore_pose_priors:
                rotations.append(np.eye(3))
                shifts.append(np.zeros(2))
            else:
                rotations.append(
                    euler_zyz_to_triton_R(
                        number(meta, "_rlnAngleRot"),
                        number(meta, "_rlnAngleTilt"),
                        number(meta, "_rlnAnglePsi"),
                    )
                )
                has_angstrom = any(key in meta for key in ("_rlnOriginXAngst", "_rlnOriginYAngst"))
                has_pixels = any(key in meta for key in ("_rlnOriginX", "_rlnOriginY"))
                if has_angstrom:
                    shift = relion_origins_to_shifts(
                        number(meta, "_rlnOriginXAngst"),
                        number(meta, "_rlnOriginYAngst"),
                        pixel,
                        angstrom=True,
                    )
                    if has_pixels:
                        old = relion_origins_to_shifts(number(meta, "_rlnOriginX"), number(meta, "_rlnOriginY"))
                        if not np.allclose(old, shift, atol=1e-4, rtol=0):
                            raise ValueError("Pixel and angstrom origins disagree")
                elif has_pixels:
                    shift = relion_origins_to_shifts(number(meta, "_rlnOriginX"), number(meta, "_rlnOriginY"))
                else:
                    shift = np.zeros(2)
                shifts.append(shift)

            ctf = [
                number(meta, "_rlnDefocusU"),
                number(meta, "_rlnDefocusV"),
                math.radians(number(meta, "_rlnDefocusAngle")),
                float(wavelength_A(number(meta, "_rlnVoltage"))),
                number(meta, "_rlnSphericalAberration") * 1e7,
                number(meta, "_rlnAmplitudeContrast"),
                pixel,
                number(meta, "_rlnCtfBfactor", 0),
                math.radians(number(meta, "_rlnPhaseShift", 0)),
            ]
            if ctf[4] < 0 or not 0 <= ctf[5] <= 1 or ctf[7] < 0:
                raise ValueError("Invalid CTF parameters")
            ctfs.append(ctf)
            norm = number(meta, "_rlnNormCorrection", 1)
            if norm <= 0:
                raise ValueError("Norm correction must be positive")
            norms.append(norm)

            image_name = row["_rlnImageName"]
            if "@" in image_name:
                index_text, stack_name = image_name.split("@", 1)
                index = int(index_text) - 1
            else:
                index, stack_name = 0, image_name
            stack = _resolve_input(stack_name, self.path)
            if stack not in headers:
                with mrcfile.mmap(stack, permissive=False) as handle:
                    _check_axes(handle, stack)
                    shape = handle.data.shape
                if len(shape) == 2:
                    count, height, width = 1, *shape
                elif len(shape) == 3:
                    count, height, width = shape
                else:
                    raise ValueError(f"{stack}: invalid stack dimensions")
                if height != width or width < 4 or width % 2:
                    raise ValueError("Particle boxes must be square and even")
                headers[stack] = (count, width)
            count, size = headers[stack]
            if not 0 <= index < count:
                raise ValueError(f"Invalid particle index in {image_name}")
            if integer(meta, "_rlnImageSize", size) != size:
                raise ValueError("STAR image size disagrees with MRC stack")
            self.sizes.append(size)
            self.identities.append((str(stack), index))
            self.groups.setdefault((stack, size, pixel), []).append((row_id, index))

        self.R = np.asarray(rotations, dtype=np.float32)
        self.S = np.asarray(shifts, dtype=np.float32)
        self.C = np.asarray(ctfs, dtype=np.float32)
        self.pixels = np.asarray(pixels, dtype=np.float64)
        self.norms = np.asarray(norms, dtype=np.float32)
        self.assigned_subsets = "_rlnRandomSubset" not in self.loop.columns

        if self.assigned_subsets:
            unique = sorted(
                set(self.identities),
                key=lambda identity: hashlib.sha256(repr(identity).encode("utf-8")).digest(),
            )
            if require_halfsets and len(unique) < 2:
                raise ValueError("Need two distinct particles for two halves")
            assignment = {identity: 1 + i % 2 for i, identity in enumerate(unique)}
            self.half = np.array([assignment[x] for x in self.identities], dtype=np.int8)
        else:
            self.half = np.array([integer(row, "_rlnRandomSubset") for row in self.rows])
            if not np.isin(self.half, [1, 2]).all():
                raise ValueError("Random subsets must be 1 or 2")
            seen = {}
            for identity, half in zip(self.identities, self.half):
                if identity in seen and seen[identity] != half:
                    raise ValueError("Duplicate particle occurs in both halves")
                seen[identity] = half

        if require_halfsets and set(self.half.tolist()) != {1, 2}:
            raise ValueError("Both half-sets must be nonempty")

    def batches(self, half: int, batch_size: int, device: torch.device, invert_contrast: bool, abort=None,
                *, shard_index: int = 0, num_shards: int = 1):
        # Partition whole native batches after filtering the half-set. Keeping
        # these boundaries preserves the single-device FP32 kernel reductions.
        batch_index = 0
        for (stack, size, pixel), entries in self.groups.items():
            entries = [entry for entry in entries if self.half[entry[0]] == half]
            if not entries:
                continue
            try:
                with mrcfile.mmap(stack, permissive=False) as handle:
                    images = handle.data
                    if images.ndim == 2:
                        images = images[None]
                    for start in range(0, len(entries), batch_size):
                        owner = batch_index % num_shards
                        batch_index += 1
                        if owner != shard_index:
                            continue
                        if abort is not None and abort.exists():
                            raise KeyboardInterrupt("RELION requested abort")
                        chunk = entries[start : start + batch_size]
                        ids = np.array([x[0] for x in chunk], dtype=np.int64)
                        indices = [x[1] for x in chunk]
                        raw = np.array(images[indices], dtype=np.float32, copy=True)
                        if not np.isfinite(raw).all():
                            raise ValueError(f"{stack}: nonfinite particle")
                        raw /= self.norms[ids, None, None]
                        if invert_contrast:
                            raw *= -1.0
                        image = torch.as_tensor(raw, device=device)
                        spectrum = torch.fft.rfft2(
                            torch.fft.ifftshift(image, dim=(-2, -1))
                        ).to(torch.complex64).contiguous()
                        yield {
                            "ids": ids,
                            "Y": spectrum,
                            "R": torch.as_tensor(self.R[ids], device=device),
                            "S": torch.as_tensor(self.S[ids], device=device),
                            "C": torch.as_tensor(self.C[ids], device=device),
                            "D": size,
                            "a": pixel,
                        }
            finally:
                _evict_page_cache(stack)

    def commit(self, ids, R, S, C) -> None:
        self.R[ids] = R.detach().cpu().numpy()
        self.S[ids] = S.detach().cpu().numpy()
        self.C[ids] = C.detach().cpu().numpy()

    def updated_blocks(self) -> list[Block]:
        angles = triton_R_to_euler_zyz(self.R)
        origin_pixels = shifts_to_relion_origins(self.S)
        origin_angstrom = shifts_to_relion_origins(self.S, self.pixels, angstrom=True)
        values = {
            "_rlnAngleRot": angles[:, 0],
            "_rlnAngleTilt": angles[:, 1],
            "_rlnAnglePsi": angles[:, 2],
            "_rlnDefocusU": self.C[:, 0],
            "_rlnDefocusV": self.C[:, 1],
            "_rlnRandomSubset": self.half,
        }
        if self.modern or "_rlnOriginXAngst" in self.loop.columns:
            values["_rlnOriginXAngst"] = origin_angstrom[:, 0]
            values["_rlnOriginYAngst"] = origin_angstrom[:, 1]
        if not self.modern or "_rlnOriginX" in self.loop.columns:
            values["_rlnOriginX"] = origin_pixels[:, 0]
            values["_rlnOriginY"] = origin_pixels[:, 1]
        for key, column in values.items():
            if key not in self.loop.columns:
                self.loop.columns.append(key)
            for row, value in zip(self.rows, column):
                row[key] = format(float(value), ".10g")
        return self.blocks


# ---------------------------------------------------------------------------
# GPU Operators with Automatic Cubic-Lattice Symmetry Collapse (`24x` on O!)
# ---------------------------------------------------------------------------
def even_ceil(value: float) -> int:
    return 2 * int(math.ceil(float(value) / 2.0))


def compact_disk(size: int, radius: int, device: torch.device):
    ky = torch.arange(size, device=device, dtype=torch.int32)
    ky = torch.where(ky < size // 2, ky, ky - size)
    kx = torch.arange(size // 2 + 1, device=device, dtype=torch.int32)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    keep = (xx.square() + yy.square() <= radius * radius) & ((xx > 0) | (yy >= 0))
    flat = torch.nonzero(keep.flatten(), as_tuple=False).flatten()
    return flat, xx.flatten()[flat].contiguous(), yy.flatten()[flat].contiguous()


def _worker_rotation_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    # These matrices are only 3x3. An explicit contraction avoids retaining a
    # large cuBLAS/hipBLAS workspace for every transient DevicePool stream.
    return (left[..., :, :, None] * right[..., None, :, :]).sum(dim=-2)


def accumulate_half(batches, padded_size: int, output_pixel: float, symmetry: np.ndarray, device: torch.device,
                    *, concurrent: bool = False):
    if device.type == "cpu":
        from .distributed import _cpu_backproject
        backproject_v1 = backproject_v2 = _cpu_backproject
    else:
        from ._kernels_impl import triton_mstep_backproject_v1, triton_mstep_backproject_v2
        backproject_v1, backproject_v2 = triton_mstep_backproject_v1, triton_mstep_backproject_v2
        if concurrent:
            from .distributed import _native_call
            backproject_v1 = partial(_native_call, backproject_v1)
            backproject_v2 = partial(_native_call, backproject_v2)

    p = padded_size
    shape = (p, p, p // 2 + 1)
    numerator = torch.zeros(shape, dtype=torch.complex128, device=device)
    denominator = torch.zeros(shape, dtype=torch.float64, device=device)

    group_f64 = torch.as_tensor(symmetry, dtype=torch.float64, device=device)
    cubic_collapse = len(group_f64) > 1 and is_exact_cubic_lattice_group(group_f64)
    active_group = group_f64[:1].to(torch.float32) if cubic_collapse else group_f64.to(torch.float32)

    for batch in batches():
        Y, R, S, C = (batch[k] for k in ("Y", "R", "S", "C"))
        d, a = batch["D"], batch["a"]
        if d > p or a < output_pixel - 1e-8:
            raise ValueError("Native sampling does not fit output grid")

        coordinate_scale = p * output_pixel / (d * a)
        unit_grid = (d == p) and math.isclose(coordinate_scale, 1.0, rel_tol=0.0, abs_tol=1e-7)

        if unit_grid:
            # Fast V2 lock-free CSR Brick-Gather path!
            for G in active_group:
                R_g = (_worker_rotation_product(G, R) if concurrent and device.type == "cuda"
                       else G[None] @ R).contiguous()
                gn, gd = backproject_v2(
                    Y,
                    R_g,
                    C.contiguous(),
                    shifts=S.contiguous(),
                    fourier_radius_cutoff=float(d // 2 - 1),
                    interpolation="linear",
                )
                alpha = 1.0 if cubic_collapse else (1.0 / len(group_f64))
                numerator.add_(gn.to(torch.complex128), alpha=alpha)
                denominator.add_(gd.to(torch.float64), alpha=alpha)
        else:
            ky = torch.arange(d, dtype=torch.float64, device=device)
            ky = torch.where(ky < d // 2, ky, ky - d)
            kx = torch.arange(d // 2 + 1, dtype=torch.float64, device=device)
            sr = torch.remainder(S[:, 0].double(), d)
            sc = torch.remainder(S[:, 1].double(), d)
            phase = (2.0 * math.pi / d) * (
                sr[:, None, None] * ky[None, :, None] + sc[:, None, None] * kx[None, None, :]
            )
            phase = torch.remainder(phase, 2.0 * math.pi).float()
            aligned = Y * torch.polar(torch.ones_like(phase), phase)
            aligned = aligned * ((a / output_pixel) ** 2)

            grid = torch.zeros((len(Y), p, p // 2 + 1), dtype=torch.complex64, device=device)
            rows = torch.remainder(ky.long(), p)
            grid[:, rows, : d // 2 + 1] = aligned

            effective_ctf = C.clone()
            effective_ctf[:, 6] = d * a / p

            for G in active_group:
                R_g = (_worker_rotation_product(G, R) if concurrent and device.type == "cuda"
                       else G[None] @ R)
                scaled_R = (coordinate_scale * R_g).contiguous()
                gn, gd = backproject_v1(
                    grid,
                    scaled_R,
                    effective_ctf.contiguous(),
                    fourier_radius_cutoff=float(d // 2 - 1),
                )
                alpha = 1.0 if cubic_collapse else (1.0 / len(group_f64))
                numerator.add_(gn.to(torch.complex128), alpha=alpha)
                denominator.add_(gd.to(torch.float64), alpha=alpha)

    if cubic_collapse:
        numerator, denominator = symmetrize_halfspace_cubic_exact(
            numerator, denominator, group_f64, average=True
        )
    return numerator, denominator


def divide_accumulators(numerator: torch.Tensor, denominator: torch.Tensor, regularization: float = 0.0):
    d = denominator + regularization
    valid = d > 0
    safe = torch.where(valid, d, torch.ones_like(d))
    result = torch.where(valid, numerator / safe, torch.zeros_like(numerator))
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Nonfinite reconstructed spectrum")
    return result.to(torch.complex64).contiguous()


def refinement_reference(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    positive = denominator[denominator > 0]
    if not positive.numel():
        raise ValueError("Empty Fourier coverage")
    regularization = 0.02 * float(positive.median())
    return divide_accumulators(numerator, denominator, regularization)


def refine_stage(
    batches,
    particles: Particles,
    reference: torch.Tensor,
    output_pixel: float,
    resolution: float,
    angle_step: float,
    shift_step_A: float,
    defocus_polish: bool,
    *,
    concurrent: bool = False,
) -> None:
    from .refinement_v2 import (
        build_bcc_so3_cone_grid,
        build_shift_stencil,
        triton_estep_local_cone,
        triton_refine_defocus_1d,
    )

    device, p = reference.device, reference.shape[0]
    if device.type == "cpu":
        from .distributed import _cpu_local_cone, _cpu_refine_defocus
        score_cone, score_defocus = _cpu_local_cone, _cpu_refine_defocus
    else:
        score_cone, score_defocus = triton_estep_local_cone, triton_refine_defocus_1d
        if concurrent:
            from .distributed import _native_call
            score_cone = partial(_native_call, score_cone)
            score_defocus = partial(_native_call, score_defocus)
    cone, _ = build_bcc_so3_cone_grid(angle_step, 2.0 * angle_step, device=device)
    for batch in batches():
        Y, R, S, C = (batch[k] for k in ("Y", "R", "S", "C"))
        d, a = batch["D"], batch["a"]
        radius = d // 2 - 1
        if resolution > 0:
            radius = min(radius, int(math.floor(d * a / resolution)))
        if radius < 1:
            raise ValueError("Alignment resolution leaves no usable frequencies")
        flat, kx, ky = compact_disk(d, radius, device)
        compact = (Y.flatten(1)[:, flat] * ((a / output_pixel) ** 2)).contiguous()
        shifts = build_shift_stencil(1, shift_step_A / a, device=device)
        weights = torch.full((len(flat),), 2.0, device=device)
        weights[(kx == 0) & (ky == 0)] = 0.0
        scale = p * output_pixel / (d * a)

        scores = score_cone(
            reference,
            compact,
            (scale * R).contiguous(),
            S.contiguous(),
            C.contiguous(),
            cone,
            shifts,
            kx,
            ky,
            weights,
            d0=d,
        )
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("Nonfinite local alignment scores")
        best = scores.flatten(1).argmin(dim=1)
        rotation_id = torch.div(best, len(shifts), rounding_mode="floor")
        shift_id = best.remainder(len(shifts))
        selected_cone = cone[rotation_id]
        R = (_worker_rotation_product(R, selected_cone) if concurrent and device.type == "cuda"
             else torch.bmm(R, selected_cone)).contiguous()
        S = (S + shifts[shift_id]).contiguous()

        if defocus_polish:
            delta_grid = torch.tensor([-200, -100, 0, 100, 200], dtype=torch.float32, device=device)
            scores_df = score_defocus(
                reference,
                compact,
                (scale * R).contiguous(),
                S,
                C.contiguous(),
                delta_grid,
                kx,
                ky,
                weights,
                d0=d,
            )
            valid_df = (C[:, :2].min(dim=1).values[:, None] + delta_grid[None, :]) > 0
            scores_df = scores_df.masked_fill(~valid_df, float("inf"))
            if not bool(torch.isfinite(scores_df).any(dim=1).all()):
                raise ValueError("No valid defocus candidate")
            delta = delta_grid[scores_df.argmin(dim=1)]
            C = C.clone()
            C[:, :2] += delta[:, None]

        particles.commit(batch["ids"], R, S, C)


def add_initial_reference(reference: torch.Tensor, filename, output_pixel: float, size: int) -> torch.Tensor:
    """Inject <= 1/40 A^-1 low-pass shared seed scaled within this half."""
    data, pixels = read_mrc(filename)
    if (
        data.ndim != 3
        or len(set(data.shape)) != 1
        or min(pixels) <= 0
        or not np.allclose(pixels, pixels[0], atol=1e-6)
    ):
        raise ValueError("Initial reference must be cubic with isotropic pixels")
    device, p = reference.device, reference.shape[0]
    source_size = data.shape[0]
    coordinate = (torch.arange(size, device=device) - size // 2) * output_pixel / pixels[0] + source_size // 2
    normalized = 2.0 * (coordinate + 0.5) / source_size - 1.0
    zz, yy, xx = torch.meshgrid(normalized, normalized, normalized, indexing="ij")
    grid = torch.stack((xx, yy, zz), dim=-1)[None]
    source = torch.as_tensor(data, device=device)[None, None]
    sampled = F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    margin = (p - size) // 2
    sampled = F.pad(sampled, (margin, margin) * 3)
    seed = torch.fft.rfftn(torch.fft.ifftshift(sampled)).contiguous()
    q = torch.fft.fftfreq(p, d=output_pixel, device=device)
    x = torch.fft.rfftfreq(p, d=output_pixel, device=device)
    radius2 = q[:, None, None].square() + q[None, :, None].square() + x[None, None, :].square()
    low = radius2 <= (1.0 / 40.0) ** 2
    energy = seed[low].abs().square().sum()
    if float(energy) <= 0:
        raise ValueError("Initial reference has no low-frequency signal")
    gain = (seed[low].conj() * reference[low]).real.sum() / energy
    result = reference.clone()
    result[low] = gain * seed[low]
    return result


def unfiltered_real_map(spectrum: torch.Tensor, size: int) -> np.ndarray:
    """Crop to native box and apply exact 3D Cartesian trilinear `sinc^2` deapodization."""
    p = spectrum.shape[0]
    volume = torch.fft.fftshift(torch.fft.irfftn(spectrum, s=(p, p, p)), dim=(-3, -2, -1))
    start = (p - size) // 2
    volume = volume[start : start + size, start : start + size, start : start + size]
    coordinate = (torch.arange(size, device=volume.device, dtype=torch.float32) - size // 2) / p
    response = torch.sinc(coordinate).square()
    correction = response[:, None, None] * response[None, :, None] * response[None, None, :]
    volume = volume / correction
    if not bool(torch.isfinite(volume).all()):
        raise ValueError("Nonfinite half-map")
    return volume.cpu().numpy().astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Unmasked FSC & Merged Display Map Post-Processing (half-maps stay unfiltered!)
# ---------------------------------------------------------------------------
def postprocess_half_maps(half1: np.ndarray, half2: np.ndarray, pixel: float):
    n = half1.shape[0]
    f1 = np.fft.rfftn(np.fft.ifftshift(half1))
    f2 = np.fft.rfftn(np.fft.ifftshift(half2))
    q = np.fft.fftfreq(n) * n
    x = np.arange(n // 2 + 1)
    radius = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + x[None, None, :] ** 2)
    shell = np.floor(radius + 0.5).astype(np.int64)
    valid = shell <= n // 2
    multiplicity = np.full(n // 2 + 1, 2.0)
    multiplicity[0] = multiplicity[-1] = 1.0
    weight = np.broadcast_to(multiplicity, shell.shape)

    def shells(values):
        return np.bincount(shell[valid], weights=(values * weight)[valid], minlength=n // 2 + 1)

    count = shells(np.ones_like(radius))
    cross = shells((f1 * f2.conj()).real)
    power1 = shells(np.abs(f1) ** 2)
    power2 = shells(np.abs(f2) ** 2)
    denominator = np.sqrt(power1 * power2)
    fsc = np.divide(cross, denominator, out=np.zeros_like(cross), where=denominator > 0)
    fsc = np.clip(fsc, -1.0, 1.0)
    frequency = np.arange(len(fsc)) / (n * pixel)

    crossings = np.flatnonzero(fsc[1:] < 0.143) + 1
    crossing = int(crossings[0]) if len(crossings) else None
    resolution = None
    if crossing is not None and crossing > 1:
        left = crossing - 1
        fraction = (fsc[left] - 0.143) / (fsc[left] - fsc[crossing])
        interpolated = frequency[left] + fraction * (frequency[crossing] - frequency[left])
        resolution = float(1.0 / interpolated)

    positive_fsc = np.clip(fsc, 0.0, 1.0)
    wiener = 2.0 * positive_fsc / (1.0 + positive_fsc)
    if crossing is not None:
        wiener[crossing + 2 :] = 0.0
        for j in range(crossing, min(crossing + 2, len(wiener))):
            wiener[j] *= 0.5 * (1.0 + math.cos(math.pi * (j - crossing + 1) / 3.0))

    mean = (f1 + f2) / 2.0
    amplitude = np.sqrt(shells(np.abs(mean) ** 2) / np.maximum(count, 1.0)) * wiener
    fit = (frequency >= 0.1) & (fsc >= 0.5) & (amplitude > 0) & (count >= 20)
    bfactor = 0.0
    if np.count_nonzero(fit) >= 5:
        slope, _ = np.polyfit(frequency[fit] ** 2, np.log(amplitude[fit]), 1)
        bfactor = min(0.0, float(4.0 * slope))
    sharpening = np.exp(np.clip(-bfactor * (frequency ** 2) / 4.0, 0.0, math.log(100.0)))
    transfer = wiener * sharpening
    filter3d = np.zeros_like(radius)
    filter3d[valid] = transfer[shell[valid]]
    merged = np.fft.fftshift(np.fft.irfftn(mean * filter3d, s=half1.shape, axes=(0, 1, 2))).astype(np.float32)
    summary = {
        "frequency_inv_A": frequency.tolist(),
        "fsc": fsc.tolist(),
        "fsc_0143_resolution_A": resolution,
        "no_0143_crossing_before_nyquist": crossing is None,
        "nyquist_A": 2.0 * pixel,
        "guinier_B_A2": bfactor,
        "guinier_fit_shells": int(np.count_nonzero(fit)),
        "maximum_sharpening_gain": 100,
        "fsc_mask": None,
        "half_maps_filtered": False,
    }
    return merged, summary


# ---------------------------------------------------------------------------
# Official `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` Hook
# ---------------------------------------------------------------------------
def external_reconstruct_arrays(
    real,
    imag,
    weight,
    tau2,
    *,
    original_size: int,
    current_size: int,
    padding_factor: float,
    tau2_fudge: float = 1.0,
    device="cpu",
) -> np.ndarray:
    n, current = int(original_size), int(current_size)
    pad, fudge = float(padding_factor), float(tau2_fudge)
    if (
        n < 4
        or n % 2
        or current < 2
        or current % 2
        or current > n
        or not math.isfinite(pad)
        or pad < 1
        or not math.isfinite(fudge)
        or fudge <= 0
    ):
        raise ValueError("Invalid reconstruction sizes, padding, or tau fudge")
    p = int(math.floor(n * pad + 0.5))
    if p % 2:
        raise ValueError("Padded size must be even")
    expected = (p, p, p // 2 + 1)
    arrays = [np.asarray(a) for a in (real, imag, weight)]
    if any(a.shape != expected or not np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Expected finite Fourier dumps of shape {expected}")
    if np.any(arrays[2] < 0):
        raise ValueError("Negative reconstruction weights")
    tau2 = np.asarray(tau2, dtype=np.float64)
    if tau2.shape != (n // 2 + 1,) or not np.isfinite(tau2).all() or np.any(tau2 < 0):
        raise ValueError("Invalid tau^2 spectrum")

    target = torch.device(device)
    re, im, den = [torch.as_tensor(a.copy(), dtype=torch.float32, device=target) for a in arrays]
    numerator = torch.complex(re, im)
    tau = torch.as_tensor(tau2, dtype=torch.float32, device=target)
    q = torch.arange(p, dtype=torch.float32, device=target)
    q = torch.where(q < p // 2, q, q - p)
    x = torch.arange(p // 2 + 1, dtype=torch.float32, device=target)
    radius = torch.sqrt(q[:, None, None].square() + q[None, :, None].square() + x[None, None, :].square())
    shell = torch.floor(radius / pad + 0.5).long()
    tau_grid = tau[shell.clamp(max=n // 2)]
    support_radius = int(math.floor((current // 2) * pad + 0.5))
    valid = (radius <= support_radius) & (shell <= n // 2) & (tau_grid > 0)
    prior = torch.full_like(den, float("inf"))
    prior[valid] = 1.0 / ((pad ** 3) * fudge * tau_grid[valid])
    spectrum = torch.zeros_like(numerator)
    spectrum[valid] = numerator[valid] / (den[valid] + prior[valid])

    volume = torch.fft.irfftn(spectrum, s=(p, p, p), norm="forward")
    volume = torch.fft.fftshift(volume)
    begin = (p - n) // 2
    volume = volume[begin : begin + n, begin : begin + n, begin : begin + n] / ((pad ** 3) * n)

    coordinate = torch.arange(n, device=target) - n // 2
    r = torch.sqrt(
        coordinate[:, None, None].float().square()
        + coordinate[None, :, None].float().square()
        + coordinate[None, None, :].float().square()
    )
    volume = volume / torch.sinc(r / (pad * n)).square()
    if not bool(torch.isfinite(volume).all()):
        raise ValueError("External reconstruction produced nonfinite values")
    return volume.cpu().numpy().astype(np.float32, copy=False)


def run_external_reconstruct(path, device) -> Path:
    blocks = {block.name: block for block in read_star(path)}
    try:
        general = blocks["external_reconstruct_general"].values
        tau_block = blocks["external_reconstruct_tau2"]
    except KeyError as exc:
        raise ValueError("Missing official external reconstruction block") from exc
    if integer(general, "_rlnReferenceDimensionality", 3) != 3:
        raise ValueError("Only 3-D SPA references are supported")
    if integer(general, "_rlnDataDimensionality", 2) != 2:
        raise ValueError("Only reconstruction from 2-D particles is supported")
    n = integer(general, "_rlnOriginalImageSize")
    tau_loops = [loop for loop in tau_block.loops if "_rlnReferenceTau2" in loop.columns]
    if len(tau_loops) != 1:
        raise ValueError("Expected one tau^2 spectrum loop")
    tau = np.full(n // 2 + 1, np.nan)
    for row in tau_loops[0].rows:
        index = integer(row, "_rlnSpectralIndex")
        if not 0 <= index < len(tau) or np.isfinite(tau[index]):
            raise ValueError("Duplicate or invalid tau^2 shell")
        tau[index] = number(row, "_rlnReferenceTau2")
    if not np.isfinite(tau).all():
        raise ValueError("Tau^2 spectrum must cover every original-box shell")

    keys = ("_rlnExtReconsDataReal", "_rlnExtReconsDataImag", "_rlnExtReconsWeight")
    try:
        inputs = [Path(general[key]) for key in keys]
        output = Path(general["_rlnExtReconsResult"])
    except KeyError as exc:
        raise ValueError("Missing official external reconstruction filename") from exc
    if output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("Hook output would overwrite an input dump")
    arrays = [read_mrc(filename)[0] for filename in inputs]
    result = external_reconstruct_arrays(
        *arrays,
        tau,
        original_size=n,
        current_size=integer(general, "_rlnCurrentImageSize"),
        padding_factor=number(general, "_rlnPaddingFactor"),
        tau2_fudge=number(general, "_rlnTau2FudgeFactor", 1.0),
        device=device,
    )
    pixel = number(general, "_rlnPixelSize")
    if pixel <= 0:
        raise ValueError("Invalid hook pixel size")
    write_mrc(output, result, pixel)
    return output


# ---------------------------------------------------------------------------
# RELION Pipeline Output Nodes & CLI Entry Point
# ---------------------------------------------------------------------------
def write_output_nodes(directory, *, include_halfmaps: bool = True) -> None:
    directory = Path(directory)
    entries = [
        ("run_data.star", "ParticleGroupMetadata.star.relion", "3"),
        ("run_class001.mrc", "DensityMap.mrc", "6"),
    ]
    if include_halfmaps:
        entries.extend(
            (f"run_half{half}_class001_unfil.mrc", "DensityMap.mrc.halfmap", "10")
            for half in (1, 2)
        )
    columns = ["_rlnPipeLineNodeName", "_rlnPipeLineNodeTypeLabel", "_rlnPipeLineNodeType"]
    rows = [dict(zip(columns, ((directory / name).as_posix(), label, code))) for name, label, code in entries]
    write_star(directory / "RELION_OUTPUT_NODES.star", [Block("output_nodes", loops=[Loop(columns, rows)])])


def abinitio_particle_loader(particles, box_size, device, invert_contrast, abort=None):
    """Return an indexed, bounded-memory Fourier loader and its physical sampling.

    A Fourier crop preserves the physical field of view. Optics groups may have
    different native sampling, but must describe the same physical box width.
    No particle angle or origin enters this image-only preprocessing path.
    """
    native_sizes = np.asarray(particles.sizes, dtype=np.int64)
    field_of_view = native_sizes * particles.pixels
    if not np.allclose(field_of_view, field_of_view[0], rtol=1e-5, atol=1e-4):
        raise ValueError("Ab-initio particles must have a common physical box width (image size times pixel size)")
    if box_size == 0:
        box_size = min(32, int(native_sizes.min()))
    if box_size < 8 or box_size % 2 or box_size > native_sizes.min():
        raise ValueError("Ab-initio box size must be even, at least 8, and no larger than any native particle box")
    pixel_size = float(field_of_view[0] / box_size)
    ctf_params = torch.from_numpy(particles.C.copy())
    ctf_params[:, 6] = pixel_size
    device = torch.device(device)

    def load(indices, coords):
        if abort is not None and abort.exists():
            raise KeyboardInterrupt("RELION requested abort")
        ids = torch.as_tensor(indices, device="cpu", dtype=torch.int64).numpy()
        coordinates = torch.as_tensor(coords, device="cpu")
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= len(particles.rows)):
            raise ValueError("Invalid ab-initio particle indices")
        if (
            coordinates.ndim != 2
            or coordinates.shape[1] != 2
            or not torch.isfinite(coordinates).all()
            or not torch.equal(coordinates, coordinates.round())
        ):
            raise ValueError("Ab-initio coordinates must be integer Fourier pixels [K, 2]")
        coordinates = coordinates.to(torch.int64)
        if (
            torch.any(coordinates[:, 0] < 0)
            or torch.any(coordinates[:, 0] >= box_size // 2)
            or torch.any(coordinates[:, 1].abs() >= box_size // 2)
        ):
            raise ValueError("Ab-initio coordinates exceed the cropped rFFT grid")
        spectra = torch.empty((len(ids), len(coordinates)), dtype=torch.complex64, device=device)
        grouped = {}
        for position, row_id in enumerate(ids.tolist()):
            stack, image_id = particles.identities[row_id]
            grouped.setdefault((stack, int(native_sizes[row_id])), []).append((position, row_id, image_id))
        for (stack, native_size), entries in grouped.items():
            if abort is not None and abort.exists():
                raise KeyboardInterrupt("RELION requested abort")
            positions, row_ids, image_ids = (list(values) for values in zip(*entries))
            try:
                with mrcfile.mmap(stack, permissive=False) as handle:
                    images = handle.data if handle.data.ndim == 3 else handle.data[None]
                    raw = np.array(images[image_ids], dtype=np.float32, copy=True)
                if not np.isfinite(raw).all():
                    raise ValueError(f"{stack}: nonfinite particle")
                raw /= particles.norms[row_ids, None, None]
                if invert_contrast:
                    raw *= -1.0
                image = torch.as_tensor(raw, device=device)
                spectrum = torch.fft.rfft2(torch.fft.ifftshift(image, dim=(-2, -1)))
                rows = coordinates[:, 1].remainder(native_size).to(device)
                columns = coordinates[:, 0].to(device)
                spectra[torch.as_tensor(positions, device=device)] = (
                    spectrum[:, rows, columns] * ((box_size / native_size) ** 2)
                ).to(torch.complex64)
            finally:
                _evict_page_cache(Path(stack))
        return spectra.contiguous()

    return load, ctf_params, box_size, pixel_size


def resolve_devices(devices: str | None, device: str) -> tuple[torch.device, ...]:
    """Resolve the workstation list; an omitted list retains --device."""
    if devices is None:
        names = [device]
    elif devices.strip().lower() == "auto":
        names = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    else:
        names = [name.strip() for name in devices.split(",")]
        if not all(names):
            raise ValueError("--devices must be auto or a nonempty comma-separated device list")
    resolved = tuple(torch.device(name) for name in names)
    if any(d.type not in ("cpu", "cuda") for d in resolved):
        raise ValueError("--devices supports CPU and CUDA/HIP devices")
    return resolved


def run_abinitio_job(args, unknown, device, output, abort, devices=None):
    from .ab_initio import AbInitioConfig, fourier_coordinates, run_ab_initio_reconstruction

    if args.in_3dref:
        raise ValueError("--mode abinitio does not accept --in_3dref; initial reconstruction uses no reference")
    if args.defocus_polish:
        raise ValueError("--defocus_polish is only supported by --mode refine")
    if args.oversample != 1.0:
        raise ValueError("--oversample is not used by --mode abinitio; select --abinitio_box_size instead")
    if (
        args.abinitio_global_rotations < 1
        or args.abinitio_top_b < 1
        or args.abinitio_rotation_chunk_size < 1
        or args.abinitio_shift_range < 0
        or args.abinitio_seed < 0
        or not math.isfinite(args.abinitio_shift_step)
        or args.abinitio_shift_step <= 0
    ):
        raise ValueError("Invalid ab-initio orientation count, top-B, chunk size, translation grid, or seed")
    hypothesis_count = args.abinitio_global_rotations * (2 * args.abinitio_shift_range + 1) ** 2
    if args.abinitio_top_b > hypothesis_count:
        raise ValueError("Ab-initio top-B exceeds the number of orientation/shift candidates")
    particles = Particles(args.in_parts, ignore_pose_priors=True, require_halfsets=False)
    loader, ctf_params, size, output_pixel = abinitio_particle_loader(
        particles, args.abinitio_box_size, device, bool(args.invert_contrast), abort
    )
    config = AbInitioConfig(
        box_size=size,
        iterations=args.iterations,
        batch_size=args.batch_size,
        n_global_rotations=args.abinitio_global_rotations,
        top_b=args.abinitio_top_b,
        symmetry=args.sym,
        seed=args.abinitio_seed,
        device=str(device),
        devices=None if devices is None else tuple(str(d) for d in devices),
        backend="auto",
        rotation_chunk_size=args.abinitio_rotation_chunk_size,
        global_shift_half_width=args.abinitio_shift_range,
        global_shift_step_px=args.abinitio_shift_step,
    )

    def progress(record):
        if abort.exists():
            raise KeyboardInterrupt("RELION requested abort")
        print("Ab-initio update: " + json.dumps(record, allow_nan=False), flush=True)

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext(), torch.no_grad():
        result = run_ab_initio_reconstruction(
            None,
            fourier_coordinates(size),
            ctf_params,
            config=config,
            particle_loader=loader,
            n_particles=len(particles.rows),
            callback=progress,
        )
    particles.R[:] = result.rotations.detach().cpu().numpy()
    # The optimizer reports shifts in coarse-map pixels; STAR origins describe
    # each original image, whose native pixel size must be restored here.
    particles.S[:] = result.shifts.detach().cpu().numpy() * (output_pixel / particles.pixels[:, None])
    blocks = particles.updated_blocks()
    summary = {
        "mode": "abinitio",
        "devices": [str(d) for d in devices] if devices is not None else [str(device)],
        "symmetry": args.sym.upper(),
        "pixel_size_A": output_pixel,
        "output_size": size,
        "particle_count": len(particles.rows),
        "seed": args.abinitio_seed,
        "input_pose_priors_ignored": True,
        "reference_map_used": False,
        "independent_half_processing": False,
        "gold_standard_provenance_certified": False,
        "invert_relion_particle_contrast": bool(args.invert_contrast),
        "unhandled_external_arguments": unknown,
        "trajectory": result.trajectory,
        "diagnostics": result.diagnostics,
    }
    summary_text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    write_mrc(output / "run_class001.mrc", result.volume_real.detach().cpu().numpy(), output_pixel)
    write_star(output / "run_data.star", blocks)
    atomic_text(output / "abinitio_summary.json", summary_text)
    write_output_nodes(output, include_halfmaps=False)


def run_job(args, unknown) -> None:
    devices = resolve_devices(getattr(args, "devices", None), args.device)
    for target in devices:
        if target.type == "cuda" and (not torch.cuda.is_available()
                                     or target.index is not None and target.index >= torch.cuda.device_count()):
            raise RuntimeError(f"Requested CUDA/HIP device is unavailable: {target}")
    device = devices[0]
    if (
        args.batch_size < 1
        or args.j < 1
        or args.iterations < 1
        or not math.isfinite(args.oversample)
        or args.oversample < 1
    ):
        raise ValueError("Invalid batch size, threads, iterations, or oversampling")
    torch.set_num_threads(args.j)
    output = Path(args.o)
    output.mkdir(parents=True, exist_ok=True)
    abort = output / "RELION_JOB_ABORT_NOW"

    if args.mode == "abinitio":
        run_abinitio_job(args, unknown, device, output, abort, devices)
        return

    particles = Particles(args.in_parts)
    output_pixel = float(particles.pixels.min())
    size = even_ceil(max(d * a for d, a in zip(particles.sizes, particles.pixels)) / output_pixel)
    padded = even_ceil(args.oversample * size)
    symmetry = build_point_group_symmetry(args.sym)
    schedule = [float(x) for x in args.resolutions.split(",")]
    if not schedule or any(not math.isfinite(x) or x < 0 for x in schedule):
        raise ValueError("Resolutions must be nonnegative; 0 means native limit")
    if args.angle_step < 0 or args.shift_step < 0:
        raise ValueError("Local search steps must be nonnegative")

    halves = []
    device_context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    pool_context = DevicePool(devices) if len(devices) > 1 else nullcontext()
    with device_context, torch.no_grad(), pool_context as pool:
        if pool is not None:
            device = pool.leader
        for half in (1, 2):
            def batches(shard_index=0, worker_device=device):
                return particles.batches(
                    half, args.batch_size, worker_device, bool(args.invert_contrast), abort,
                    shard_index=shard_index, num_shards=len(pool) if pool is not None else 1,
                )

            def accumulate():
                if pool is None:
                    return accumulate_half(batches, padded, output_pixel, symmetry, device)

                def worker(rank, worker_device):
                    return accumulate_half(
                        partial(batches, rank, worker_device), padded, output_pixel,
                        symmetry, worker_device, concurrent=True,
                    )

                # Only this half's batches contribute to this reduction. The
                # next half receives new accumulators and its own reference.
                parts = pool.map(worker)
                numerator, denominator = parts[0]
                for other_num, other_den in parts[1:]:
                    numerator.add_(other_num.to(device))
                    denominator.add_(other_den.to(device))
                return numerator, denominator

            print(f"Reconstructing half {half}", flush=True)
            numerator, denominator = accumulate()
            if args.mode == "refine":
                reference = refinement_reference(numerator, denominator)
                if args.in_3dref:
                    reference = add_initial_reference(reference, args.in_3dref, output_pixel, size)
                for stage, resolution in enumerate(schedule):
                    for iteration in range(args.iterations):
                        print(f"Half {half}, stage {stage + 1}, iteration {iteration + 1}", flush=True)
                        options = (output_pixel, resolution, args.angle_step / (2 ** stage),
                                   args.shift_step / (2 ** stage), bool(args.defocus_polish))
                        if pool is None:
                            refine_stage(batches, particles, reference, *options)
                        else:
                            # Cross-device reads must wait for the leader's
                            # reference construction, including its native FFTs.
                            if reference.is_cuda:
                                torch.cuda.synchronize(reference.device)

                            def refine_worker(rank, worker_device):
                                refine_stage(
                                    partial(batches, rank, worker_device), particles,
                                    reference.to(worker_device), *options, concurrent=True,
                                )

                            pool.map(refine_worker)
                        numerator, denominator = accumulate()
                        reference = refinement_reference(numerator, denominator)
                del reference

            spectrum = divide_accumulators(numerator, denominator, 0.0)
            real_map = unfiltered_real_map(spectrum, size)
            halves.append(real_map)
            write_mrc(output / f"run_half{half}_class001_unfil.mrc", real_map, output_pixel)
            del numerator, denominator, spectrum

    merged, summary = postprocess_half_maps(*halves, output_pixel)
    summary.update(
        {
            "mode": args.mode,
            "devices": [str(d) for d in devices],
            "symmetry": args.sym.upper(),
            "cubic_lattice_symmetry_collapse": bool(
                len(symmetry) > 1 and is_exact_cubic_lattice_group(torch.from_numpy(symmetry))
            ),
            "pixel_size_A": output_pixel,
            "output_size": size,
            "padded_size": padded,
            "requested_oversampling": args.oversample,
            "effective_oversampling": padded / size,
            "particle_counts": [int(np.count_nonzero(particles.half == h)) for h in (1, 2)],
            "subsets_assigned_by_bridge": particles.assigned_subsets,
            "independent_half_processing": True,
            "gold_standard_provenance_certified": False,
            "invert_relion_particle_contrast": bool(args.invert_contrast),
            "unhandled_external_arguments": unknown,
        }
    )
    write_mrc(output / "run_class001.mrc", merged, output_pixel)
    write_star(output / "run_data.star", particles.updated_blocks())
    atomic_text(output / "fsc_summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_output_nodes(output)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--o")
    parser.add_argument("--in_parts")
    parser.add_argument("--in_3dref")
    parser.add_argument("--mode", choices=("refine", "reconstruct", "abinitio"), default="reconstruct")
    parser.add_argument("--sym", default="C1")
    parser.add_argument("--j", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--iterations", type=int, help="Updates (abinitio default: 30); iterations per stage (refine default: 1)")
    parser.add_argument("--oversample", type=float, default=1.0)
    parser.add_argument("--defocus_polish", type=int, choices=(0, 1), default=0)
    parser.add_argument("--invert_contrast", type=int, choices=(0, 1), default=1)
    parser.add_argument("--resolutions", default="20,10,5,0")
    parser.add_argument("--angle_step", type=float, default=3.0)
    parser.add_argument("--shift_step", type=float, default=1.5, help="Angstroms")
    parser.add_argument("--abinitio_box_size", type=int, default=0, help="Even low-resolution map size; 0 selects min(32, native box size)")
    parser.add_argument("--abinitio_global_rotations", type=int, default=1024, help="Number of global SO(3) orientation candidates")
    parser.add_argument("--abinitio_top_b", type=int, default=4, help="Number of orientation/shift hypotheses retained per particle")
    parser.add_argument("--abinitio_seed", type=int, default=0)
    parser.add_argument("--abinitio_rotation_chunk_size", type=int, default=256, help="Maximum orientations scored in one chunk")
    parser.add_argument("--abinitio_shift_range", type=int, default=1, help="Translation-grid half-width in steps")
    parser.add_argument("--abinitio_shift_step", type=float, default=1.0, help="Translation-grid spacing in low-resolution map pixels")
    default_dev = os.environ.get("TRITON_CRYOEM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--device", default=default_dev)
    parser.add_argument("--devices", help="All GPUs with auto, or a comma-separated list such as cuda:0,cuda:1 or cpu,cpu; overrides --device")

    hook_parser = argparse.ArgumentParser(add_help=False)
    hook_parser.add_argument("hook_star")
    hook_parser.add_argument("--device", default=default_dev)

    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--o")
    output = None
    try:
        preliminary, _ = probe.parse_known_args(argv)
        output = Path(preliminary.o) if preliminary.o else None
        if argv and not argv[0].startswith("-"):
            h_args, h_unknown = hook_parser.parse_known_args(argv)
            if not h_args.hook_star.endswith("_external_reconstruct.star") or output is not None or h_unknown:
                raise ValueError("Invalid external reconstruction invocation")
            run_external_reconstruct(h_args.hook_star, h_args.device)
            return 0

        args, unknown = parser.parse_known_args(argv)
        if args.iterations is None:
            args.iterations = 30 if args.mode == "abinitio" else 1
        if not args.o or not args.in_parts:
            raise ValueError("Mode A requires --o and --in_parts")
        output.mkdir(parents=True, exist_ok=True)
        for name in ("RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE", "RELION_JOB_EXIT_ABORTED"):
            (output / name).unlink(missing_ok=True)
        if unknown:
            warnings.warn("Unrecognized External arguments recorded without effect: " + " ".join(unknown))
        run_job(args, unknown)
        atomic_text(output / "RELION_JOB_EXIT_SUCCESS", "")
        return 0
    except KeyboardInterrupt:
        if output is not None:
            (output / "RELION_JOB_EXIT_SUCCESS").unlink(missing_ok=True)
            (output / "RELION_JOB_ABORT_NOW").unlink(missing_ok=True)
            atomic_text(output / "RELION_JOB_EXIT_ABORTED", "")
        return 130
    except SystemExit as exc:
        if exc.code and output is not None:
            (output / "RELION_JOB_EXIT_SUCCESS").unlink(missing_ok=True)
            atomic_text(output / "RELION_JOB_EXIT_FAILURE", "")
        return int(exc.code or 0)
    except Exception:
        if output is not None:
            (output / "RELION_JOB_EXIT_SUCCESS").unlink(missing_ok=True)
            atomic_text(output / "RELION_JOB_EXIT_FAILURE", "")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

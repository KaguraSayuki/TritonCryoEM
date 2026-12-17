"""Memory-bounded streaming particle dataset, cropped Fourier loaders, and device resolution."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import mrcfile
import numpy as np
import torch

from .._refinement_common import fp64_device

from ..ab_initio import evaluate_ctf, fourier_coordinates
from .star_io import (
    Block,
    Loop,
    _check_axes,
    _check_supported_metadata,
    _evict_page_cache,
    _resolve_input,
    euler_zyz_to_triton_R,
    integer,
    number,
    read_star,
    relion_origins_to_shifts,
    shifts_to_relion_origins,
    triton_R_to_euler_zyz,
    wavelength_A,
)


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
        self.class_numbers: np.ndarray | None = None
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

    def updated_blocks(
        self,
        *,
        write_rotations: bool = True,
        write_defocus: bool = True,
        write_classes: bool = False,
    ) -> list[Block]:
        angles = triton_R_to_euler_zyz(self.R)
        origin_pixels = shifts_to_relion_origins(self.S)
        origin_angstrom = shifts_to_relion_origins(self.S, self.pixels, angstrom=True)
        values: dict[str, np.ndarray] = {}
        if write_rotations:
            values["_rlnAngleRot"] = angles[:, 0]
            values["_rlnAngleTilt"] = angles[:, 1]
            values["_rlnAnglePsi"] = angles[:, 2]
        else:
            values["_rlnAnglePsi"] = angles[:, 2]
        if write_defocus:
            values["_rlnDefocusU"] = self.C[:, 0]
            values["_rlnDefocusV"] = self.C[:, 1]
        values["_rlnRandomSubset"] = self.half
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
        if write_classes and self.class_numbers is not None:
            key = "_rlnClassNumber"
            if key not in self.loop.columns:
                self.loop.columns.append(key)
            for row, cls_id in zip(self.rows, self.class_numbers):
                row[key] = str(int(cls_id))
        return self.blocks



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
        names = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["mps" if torch.backends.mps.is_available() else "cpu"]
    else:
        names = [name.strip() for name in devices.split(",")]
        if not all(names):
            raise ValueError("--devices must be auto or a nonempty comma-separated device list")
    resolved = tuple(torch.device(name) for name in names)
    if any(d.type not in ("cpu", "cuda", "mps") for d in resolved):
        raise ValueError("--devices supports CPU, MPS and CUDA/HIP devices")
    if any(d.type == "mps" for d in resolved) and (len(resolved) != 1 or resolved[0].index not in (None, 0)):
        raise ValueError("MPS requires a single Apple GPU")
    return resolved



def parse_band_pair(text: str) -> tuple[float, float]:
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected two comma-separated Angstrom bounds, got {text!r}")
    lo, hi = float(parts[0]), float(parts[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi):
        raise ValueError(f"Resolution band must satisfy 0 < low < high, got {text!r}")
    return (lo, hi)


def parse_int_list(text: str) -> list[int]:
    items = [int(p.strip()) for p in str(text).split(",") if p.strip()]
    if not items or any(v < 1 for v in items):
        raise ValueError(f"Expected positive comma-separated integers, got {text!r}")
    return items


def parse_float_list(text: str) -> list[float]:
    items = [float(p.strip()) for p in str(text).split(",") if p.strip()]
    if not items or any(not math.isfinite(v) or v < 0 for v in items):
        raise ValueError(f"Expected nonnegative comma-separated numbers, got {text!r}")
    return items



@torch.no_grad()
def estimate_ctf_noise_signal_prior(
    obs: torch.Tensor, ct: torch.Tensor, *, max_shell: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit ``E|Y|^2 = sigma^2 + CTF^2 * tau^2`` per Fourier shell."""
    d = int(obs.shape[-2])
    device = obs.device
    lim = min(d // 2 - 1, 56) if max_shell is None else min(int(max_shell), d // 2 - 1)
    lim = max(2, lim)
    k = fourier_coordinates(d, float(lim), device=device)
    k = k[k.square().sum(1) > 0]
    sh = k.float().norm(dim=1).round().long().clamp(1, lim)
    n_sub = min(4096, len(obs))
    ids = torch.linspace(0, len(obs) - 1, n_sub, device=device).round().long()
    # Accumulate the shell regression in double precision on the host for MPS.
    wide = fp64_device(device)
    x = evaluate_ctf(ct[ids], k, d).square().to(wide).double()
    y = obs[ids[:, None], k[:, 1] % d, k[:, 0]].abs().square().to(wide).double()
    sh = sh.to(wide)

    count = torch.bincount(sh, minlength=lim + 1).double().clamp_min(1.0)

    def avg(a):
        return torch.zeros(lim + 1, dtype=torch.float64, device=wide).scatter_add_(0, sh, a.mean(0)) / count

    mx, my = avg(x), avg(y)
    var_x = (avg(x * x) - mx.square()).clamp_min(1.0e-12)
    slope = (avg(x * y) - mx * my) / var_x
    noise = (my - mx * slope).clamp(0.12 * my, my).clamp_min(1.0e-20)
    signal = ((my - noise) / mx.clamp_min(0.001)).clamp(0.01 * my, 200.0 * my).clamp_min(1.0e-20)
    idx = torch.arange(d // 2 + 1, device=wide).clamp(1, lim)
    return noise[idx].float().to(device).contiguous(), signal[idx].float().to(device).contiguous()


@torch.no_grad()
def load_cropped_spectra(
    particles,
    box_size: int,
    device: torch.device,
    invert_contrast: bool,
    *,
    row_ids: np.ndarray | None = None,
    abort: Path | None = None,
    evict_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """Load selected particles onto an even cropped Fourier box preserving physical FOV."""
    native_sizes = np.asarray(particles.sizes, dtype=np.int64)
    fov = native_sizes * particles.pixels
    if not np.allclose(fov, fov[0], rtol=1e-5, atol=1e-4):
        raise ValueError("Particles must share a common physical box width (image size times pixel size)")
    min_native = int(native_sizes.min())
    if box_size == 0:
        box_size = min(128, min_native)
    if box_size < 8 or box_size % 2 or box_size > min_native:
        raise ValueError("Working box size must be even, at least 8, and no larger than any native particle box")
    pixel_size = float(fov[0] / box_size)

    if row_ids is None:
        selected = np.arange(len(particles.rows), dtype=np.int64)
    else:
        selected = np.asarray(row_ids, dtype=np.int64)

    obs = torch.empty((len(selected), box_size, box_size // 2 + 1), dtype=torch.complex64, device=device)
    ct = torch.from_numpy(particles.C[selected].copy()).to(device=device, dtype=torch.float32)
    ct[:, 6] = pixel_size

    grouped: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    for pos, rid in enumerate(selected.tolist()):
        stack, img_id = particles.identities[rid]
        grouped.setdefault((stack, int(native_sizes[rid])), []).append((pos, rid, img_id))

    ky_dst = torch.arange(box_size, device=device, dtype=torch.long)
    ky_signed = torch.where(ky_dst < box_size // 2, ky_dst, ky_dst - box_size)
    kx_dst = torch.arange(box_size // 2 + 1, device=device, dtype=torch.long)

    for (stack, native_size), entries in grouped.items():
        if abort is not None and abort.exists():
            raise KeyboardInterrupt("RELION requested abort")
        try:
            with mrcfile.mmap(stack, permissive=False) as handle:
                images = handle.data if handle.data.ndim == 3 else handle.data[None]
                ky_src = torch.remainder(ky_signed, native_size)
                scale = (box_size / float(native_size)) ** 2
                for lo in range(0, len(entries), 256):
                    if abort is not None and abort.exists():
                        raise KeyboardInterrupt("RELION requested abort")
                    chunk = entries[lo : lo + 256]
                    positions = [x[0] for x in chunk]
                    rids = [x[1] for x in chunk]
                    img_ids = [x[2] for x in chunk]
                    raw = np.array(images[img_ids], dtype=np.float32, copy=True)
                    if not np.isfinite(raw).all():
                        raise ValueError(f"{stack}: nonfinite particle")
                    raw /= particles.norms[rids, None, None]
                    if invert_contrast:
                        raw *= -1.0
                    img_t = torch.as_tensor(raw, device=device)
                    spec = torch.fft.rfft2(torch.fft.ifftshift(img_t, dim=(-2, -1)))
                    cropped = (spec[:, ky_src][:, :, kx_dst] * scale).to(torch.complex64)
                    obs[torch.as_tensor(positions, device=device, dtype=torch.long)] = cropped
        finally:
            if evict_fn is not None:
                evict_fn(Path(stack))
    return obs.contiguous(), ct.contiguous(), box_size, pixel_size



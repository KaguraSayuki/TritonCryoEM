"""Validate CNN train/validation sources without opening particle arrays."""

import json
from pathlib import Path
import stat


_ARRAYS = ("ctf", "noise", "shifts_yx")
_REQUIRED = {"group", "split", "pixel_size", "sigma_px", "shift_unit", *_ARRAYS}
_INPUTS = {"spectra", "images"}
_SIZES = {"diameter_angstrom", "mass_kda"}
_ALLOWED = _REQUIRED | _INPUTS | _SIZES | {
    "step_px", "extent_px", "score_shell", "fit_radius", "global_extent_px",
}


def read_manifest(path):
    """Resolve array paths relative to the manifest, retaining source order and units."""
    manifest = Path(path).resolve()
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) != {"sources"} or not isinstance(data["sources"], list):
        raise ValueError("expected a JSON object containing only a sources list")

    result, groups, particles = [], {}, set()
    for index, source in enumerate(data["sources"]):
        where = f"sources[{index}]"
        if not isinstance(source, dict):
            raise ValueError(f"{where} must be an object")
        missing, extra = _REQUIRED - source.keys(), source.keys() - _ALLOWED
        if missing or extra:
            raise ValueError(f"{where} missing {sorted(missing)}, unknown {sorted(extra)}")
        inputs = _INPUTS.intersection(source)
        if len(inputs) != 1 or len(_SIZES.intersection(source)) != 1:
            raise ValueError(f"{where} needs one of spectra/images and one of diameter_angstrom/mass_kda")
        group, split = source["group"], source["split"]
        if not isinstance(group, str) or not group.strip() or split not in ("train", "valid"):
            raise ValueError(f"{where} needs a nonempty group and a train or valid split")
        if source["shift_unit"] not in ("px", "angstrom"):
            raise ValueError(f"{where} shift_unit must be px or angstrom")
        group = group.strip()
        if groups.setdefault(group, split) != split:
            raise ValueError(f"{where} group {group!r} spans train and valid")

        primary = inputs.pop()
        entry = dict(source, group=group, file_signature={})
        for key in (primary, *_ARRAYS):
            name = source[key]
            if not isinstance(name, str) or Path(name).suffix.lower() != ".npy":
                raise ValueError(f"{where}.{key} must be a .npy path")
            file = (manifest.parent / name).resolve()
            try:
                info = file.stat()
            except OSError as exc:
                raise ValueError(f"{where}.{key} cannot access {file}") from exc
            if not stat.S_ISREG(info.st_mode) or file.suffix.lower() != ".npy":
                raise ValueError(f"{where}.{key} must resolve to a regular .npy file")
            if key == primary:
                identity = (info.st_dev, info.st_ino) if info.st_ino else file
                if identity in particles:
                    raise ValueError(f"{where} duplicate particle input {file}")
                particles.add(identity)
            entry[key] = str(file)
            entry["file_signature"][key] = {"size": info.st_size, "mtime_ns": info.st_mtime_ns}
        result.append(entry)

    if set(groups.values()) != {"train", "valid"}:
        raise ValueError("manifest requires both train and valid sources")
    return result

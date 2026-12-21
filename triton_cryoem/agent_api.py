"""Standardized machine-readable AI / autonomous-agent interface for TritonCryoEM.

Provides deterministic JSON-in / JSON-out tools for autonomous cryo-EM orchestration
(e.g. CryoAnalysisBench-style workflows, coding agents, and reproducible scripts) so
agents compose TritonCryoEM's verified GPU operators instead of re-implementing ad-hoc
3D Fourier projection, backprojection, CTF, micelle, symmetry, or FSC routines.

All lightweight inspection and auditing calls avoid loading raw particle stacks into
memory or dumping verbose logs, and degrade gracefully when optional GPU packages
(``torch``, ``triton``, ``mrcfile``) are absent.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

__version__ = "0.2.3"

_VALID_MODES = ("class2d", "abinitio", "global", "reconstruct", "refine", "blind")


# ---------------------------------------------------------------------------
# Lightweight zero-Triton STAR metadata parser (mirrors relion/star_io.py)
# ---------------------------------------------------------------------------

def _iter_star_tokens(text: str):
    lines = iter(enumerate(text.splitlines(), 1))
    for line_number, line in lines:
        if line.startswith(";"):
            parts = [line[1:]]
            for _, next_line in lines:
                if next_line.startswith(";"):
                    if next_line[1:].strip():
                        raise ValueError("Text after STAR semicolon delimiter")
                    break
                parts.append(next_line)
            else:
                raise ValueError("Unterminated STAR text field")
            yield "\n".join(parts), True
            continue

        i = 0
        n = len(line)
        while i < n:
            if line[i].isspace():
                i += 1
                continue
            if line[i] == "#":
                break
            if line[i] in "'\"":
                quote, start = line[i], i + 1
                i += 1
                while i < n:
                    if line[i] == quote and (i + 1 == n or line[i + 1].isspace()):
                        yield line[start:i], True
                        i += 1
                        break
                    i += 1
                else:
                    raise ValueError(f"Unclosed STAR quote on line {line_number}")
            else:
                start = i
                while i < n and not line[i].isspace():
                    i += 1
                yield line[start:i], False


def _is_star_control(tok: tuple[str, bool]) -> bool:
    val, quoted = tok
    low = val.lower()
    return not quoted and (
        val.startswith("_")
        or low.startswith("data_")
        or low in {"loop_", "stop_", "global_"}
        or low.startswith("save_")
    )


def _parse_star_blocks(path: str | Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    tokens = list(_iter_star_tokens(text))
    blocks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    i = 0
    n = len(tokens)
    while i < n:
        val, quoted = tokens[i]
        low = val.lower()
        if not quoted and low.startswith("data_"):
            cur = {"name": val[5:], "values": {}, "loops": []}
            blocks.append(cur)
            i += 1
            continue
        if cur is None:
            i += 1
            continue
        if not quoted and low == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and not tokens[i][1] and tokens[i][0].startswith("_"):
                col = tokens[i][0].split("#", 1)[0]
                cols.append(col)
                i += 1
            rows: list[dict[str, str]] = []
            if cols:
                ncol = len(cols)
                while i < n and not _is_star_control(tokens[i]):
                    if i + ncol > n:
                        raise ValueError("Truncated row in STAR loop_")
                    rows.append({cols[j]: tokens[i + j][0] for j in range(ncol)})
                    i += ncol
            cur["loops"].append({"columns": cols, "rows": rows})
            continue
        if not quoted and val.startswith("_") and i + 1 < n:
            cur["values"][val.split("#", 1)[0]] = tokens[i + 1][0]
            i += 2
            continue
        i += 1
    return blocks


def _extract_star_tables(star_path: str | Path) -> tuple[dict[int, dict[str, str]], dict[str, Any], list[str], list[dict[str, str]]]:
    blocks = _parse_star_blocks(star_path)
    optics: dict[int, dict[str, str]] = {}
    for blk in blocks:
        if blk["name"] != "optics":
            continue
        for loop in blk["loops"]:
            if "_rlnOpticsGroup" not in loop["columns"]:
                continue
            for row in loop["rows"]:
                gid = int(float(row["_rlnOpticsGroup"]))
                optics[gid] = dict(blk["values"], **row)

    candidates = [
        (blk, loop)
        for blk in blocks
        for loop in blk["loops"]
        if "_rlnImageName" in loop["columns"]
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one particle loop with _rlnImageName, found {len(candidates)}")
    blk, loop = candidates[0]
    return optics, blk["values"], loop["columns"], loop["rows"]


def _resolve_stack_path(stack_name: str, star_path: Path) -> Path:
    raw = Path(stack_name)
    if raw.is_absolute():
        return raw
    rel_star = star_path.parent / raw
    if rel_star.exists():
        return rel_star
    if raw.exists():
        return raw
    return rel_star


def _safe_float(row: dict[str, str], key: str, default: float | None = None) -> float | None:
    if key not in row:
        return default
    val = float(row[key])
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value for {key}: {row[key]!r}")
    return val


# ---------------------------------------------------------------------------
# 1. probe_hardware
# ---------------------------------------------------------------------------

def probe_hardware() -> dict[str, Any]:
    """Detect available GPU/CPU backends (ROCm, CUDA, Intel XPU, Apple MPS, CPU) and packages."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_triton = importlib.util.find_spec("triton") is not None
    has_mrcfile = importlib.util.find_spec("mrcfile") is not None
    has_scipy = importlib.util.find_spec("scipy") is not None
    has_numpy = importlib.util.find_spec("numpy") is not None

    info: dict[str, Any] = {
        "status": "ok",
        "triton_cryoem_version": __version__,
        "platform": {
            "system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count() or 1,
        },
        "packages": {"torch": None, "triton": None, "numpy": has_numpy, "scipy": has_scipy, "mrcfile": has_mrcfile},
        "backends": {"amd_rocm": False, "nvidia_cuda": False, "intel_xpu": False, "apple_mps": False, "cpu": True},
        "devices": [],
        "recommended_device": "cpu",
        "recommended_batch_size": 16,
        "supports_triton_kernels": False,
        "supports_autograd_fp64_gpu": False,
        "warnings": [],
    }

    if not has_torch:
        info["warnings"].append("PyTorch is not installed; only metadata inspection and STAR auditing are available.")
        return info

    import torch

    info["packages"]["torch"] = torch.__version__
    if has_triton:
        try:
            import triton

            info["packages"]["triton"] = getattr(triton, "__version__", "installed")
        except Exception as exc:
            info["warnings"].append(f"triton package found but failed to import: {exc}")
            has_triton = False

    if torch.cuda.is_available():
        is_hip = torch.version.hip is not None
        info["backends"]["amd_rocm" if is_hip else "nvidia_cuda"] = True
        info["recommended_device"] = "cuda:0"
        info["supports_triton_kernels"] = bool(has_triton)
        info["supports_autograd_fp64_gpu"] = bool(has_triton)
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            vram_gib = round(float(props.total_memory) / (1024 ** 3), 2)
            arch = str(getattr(props, "gcnArchName", "")) if is_hip else f"sm_{props.major}{props.minor}"
            info["devices"].append({
                "id": f"cuda:{idx}", "backend": "rocm" if is_hip else "cuda", "name": props.name,
                "arch": arch, "vram_gib": vram_gib, "multi_processor_count": int(props.multi_processor_count),
            })
        max_vram = max((d["vram_gib"] for d in info["devices"]), default=8.0)
        info["recommended_batch_size"] = 128 if max_vram >= 24.0 else (64 if max_vram >= 12.0 else 32)
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        info["backends"]["intel_xpu"] = True
        info["recommended_device"] = "xpu:0"
        info["supports_triton_kernels"] = bool(has_triton)
        for idx in range(torch.xpu.device_count()):
            props = torch.xpu.get_device_properties(idx)
            vram_gib = round(float(getattr(props, "total_memory", 0)) / (1024 ** 3), 2)
            info["devices"].append({"id": f"xpu:{idx}", "backend": "intel_xpu", "name": torch.xpu.get_device_name(idx), "vram_gib": vram_gib})
        info["recommended_batch_size"] = 64
        info["warnings"].append("Intel XPU supports core Fourier/polar Triton kernels (see docs/INTEL_XPU.md).")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        info["backends"]["apple_mps"] = True
        info["recommended_device"] = "mps"
        name = torch.backends.mps.get_name() if hasattr(torch.backends.mps, "get_name") else "Apple Silicon GPU"
        info["devices"].append({"id": "mps", "backend": "apple_mps", "name": str(name)})
        info["recommended_batch_size"] = 32
        info["warnings"].append("Apple Silicon uses native Metal compute shaders / MPS without Triton (see docs/APPLE_SILICON.md).")
    else:
        info["warnings"].append("No GPU accelerator detected; running in CPU fallback mode (use small box sizes).")
    return info


def list_verified_primitives() -> dict[str, Any]:
    """Return the canonical catalog of verified TritonCryoEM operators and invariants."""
    return {
        "status": "ok",
        "triton_cryoem_version": __version__,
        "golden_rule": (
            "NEVER re-implement 3D Fourier central-slice projection, 2D->3D backprojection, "
            "astigmatic CTF, Friedel-real micelle deflation, cubic point-group symmetrization, "
            "or Chen (2013) phase-randomized half-map FSC in raw PyTorch/NumPy. Compose these verified primitives."
        ),
        "conventions": {
            "volume_layout": "rfftn(fftshift(v_real, dim=(-3,-2,-1))) -> complex [D, D, D//2+1]",
            "particle_layout": "rfft2(ifftshift(img_real, dim=(-2,-1))) -> complex [N, D, D//2+1]",
            "shifts_layout": "(shift_row, shift_col) in pixels; convert RELION origins via relion_origins_to_shifts()",
            "rotations_layout": "[M, 3, 3] proper SO(3) (det=+1); convert RELION ZYZ via euler_zyz_to_triton_R()",
            "ctf_params_layout": "[N, 9] = [dfU_A, dfV_A, angle_rad, lambda_A, Cs_A, amp_contrast, apix_A, B_A2, phase_rad]",
            "parseval_multiplicity": "m_c = 1 on kx in {0, D//2}, m_c = 2 on 0 < kx < D//2 (use parseval_multiplicity(D))",
        },
        "primitives": [
            {"name": "project_3d_to_2d / backproject_2d_to_3d", "import_path": "triton_cryoem.autograd",
             "signature": (
                 "project_3d_to_2d(volume, rotations, *, shifts=None, ctf_params=None, fourier_radius_cutoff=None, interpolation='linear', acc_dtype=None) -> [M,D,D//2+1]; "
                 "backproject_2d_to_3d(particles, rotations, *, ctf_params=None, particle_weights=None, shifts=None, fourier_radius_cutoff=None, interpolation='linear', acc_dtype=None, return_weights=False) -> [D,D,D//2+1]"
             ),
             "helpers": "volume_rfft = torch.fft.rfftn(torch.fft.fftshift(v_real, dim=(-3,-2,-1))); import parseval_multiplicity, parseval_real_inner_2d, parseval_real_inner_3d from triton_cryoem.autograd. See skills/differentiable-cryoem/SKILL.md.",
             "role": "Exact real-inner-product adjoint 3D<->2D Fourier slicing/backprojection with PyTorch autograd (linear, cubic, Op-8 FP64, shifts, CTF, signed weights; rotations.requires_grad unsupported in v0.2.3)."},
            {"name": "triton_project_v2 / triton_estep_pose_search_v2 / triton_mstep_backproject_v2", "import_path": "triton_cryoem",
             "role": "Zero-4D-VRAM fused E-step pose search and lock-free CSR brick-gather M-step (ROCm/CUDA/XPU)."},
            {"name": "PolarRingScorer / score_so3_polar_ring_fft", "import_path": "triton_cryoem",
             "role": "SO(3)/SO(2) polar-ring 1D FFT global pose search (~26x faster than dense Cartesian scoring)."},
            {"name": "AnnularMicelleDeflator / diagnose_micelle_spectrum / micelle_deflated_loss", "import_path": "triton_cryoem & triton_cryoem.autograd",
             "role": "Blind 16-50 A detergent micelle diagnostic and differentiable Rank-5 deflation Pi_n."},
            {"name": "symmetrize_cubic / build_point_group / detect_symmetry_from_c1", "import_path": "triton_cryoem & triton_cryoem.autograd",
             "role": "133 RELION point groups, cross-half symmetry screening, and exact self-adjoint cubic folding."},
            {"name": "postprocess_half_maps / build_half_solvent_mask / compute_gold_standard_wiener_filter", "import_path": "triton_cryoem.postprocess",
             "role": "Leakage-free per-half masking, 1D gold-standard Wiener filtering, and Chen (2013) FSC_true."},
            {"name": "ShiftProposalCNN", "import_path": "triton_cryoem.autograd",
             "role": "16-parameter steerable Fourier CNN (Op-2) for periodic 2D shift proposals."},
            {"name": "read_star / wavelength_A / euler_zyz_to_triton_R / triton_R_to_euler_zyz / relion_origins_to_shifts",
             "import_path": "triton_cryoem.relion.star_io",
             "signature": (
                 "read_star(path) -> list[Block] (blk.name, blk.values, blk.loops[i].columns, blk.loops[i].rows: list[dict[str,str]]); "
                 "wavelength_A(voltage_kV) -> np.ndarray; "
                 "euler_zyz_to_triton_R(rot_deg, tilt_deg, psi_deg) -> np.ndarray [...,3,3]; "
                 "relion_origins_to_shifts(x, y, pixel_size=1.0, *, angstrom=False) -> np.ndarray [...,2]"
             ),
             "role": "Exact RELION 3.0-5.0 STAR parser, relativistic wavelength, Euler angle, and origin coordinate conversions."},
        ],
    }


# ---------------------------------------------------------------------------
# 3. inspect_dataset
# ---------------------------------------------------------------------------

def inspect_dataset(
    star_path: str | Path,
    *,
    max_micelle_samples: int = 512,
    run_micelle_check: bool = True,
    micelle_threshold: float = 2.5,
    invert_contrast: bool = True,
) -> dict[str, Any]:
    """Safely inspect a RELION .star dataset (metadata + bounded-memory micelle check)."""
    path = Path(star_path)
    if not path.exists():
        return {"status": "error", "error": f"STAR file not found: {path}"}

    optics, blk_vals, cols, rows = _extract_star_tables(path)
    n_particles = len(rows)
    if n_particles == 0:
        return {"status": "error", "error": f"No particle rows found in {path}"}

    has_pose_priors = all(k in cols for k in ("_rlnAngleRot", "_rlnAngleTilt", "_rlnAnglePsi"))
    has_shifts_angst = any(k in cols for k in ("_rlnOriginXAngst", "_rlnOriginYAngst"))
    has_shifts_px = any(k in cols for k in ("_rlnOriginX", "_rlnOriginY"))
    has_halfsets = "_rlnRandomSubset" in cols

    pixel_sizes: set[float] = set()
    voltages: set[float] = set()
    box_sizes: set[int] = set()
    defocus_means: list[float] = []
    half_counts: dict[str, int] = {}
    stack_map: dict[Path, list[int]] = {}

    for row in rows:
        meta = dict(blk_vals)
        if optics and "_rlnOpticsGroup" in row:
            gid = int(float(row["_rlnOpticsGroup"]))
            if gid in optics:
                meta.update(optics[gid])
        meta.update(row)

        if "_rlnImagePixelSize" in meta:
            px = float(meta["_rlnImagePixelSize"])
        elif "_rlnDetectorPixelSize" in meta and "_rlnMagnification" in meta:
            px = 1e4 * float(meta["_rlnDetectorPixelSize"]) / float(meta["_rlnMagnification"])
        else:
            px = None
        if px is not None:
            pixel_sizes.add(round(px, 6))

        if "_rlnVoltage" in meta:
            voltages.add(round(float(meta["_rlnVoltage"]), 3))
        if "_rlnImageSize" in meta:
            box_sizes.add(int(float(meta["_rlnImageSize"])))
        if "_rlnDefocusU" in meta and "_rlnDefocusV" in meta:
            defocus_means.append(0.5 * (float(meta["_rlnDefocusU"]) + float(meta["_rlnDefocusV"])))
        if has_halfsets:
            h = str(row["_rlnRandomSubset"]).strip()
            half_counts[h] = half_counts.get(h, 0) + 1

        img_name = row["_rlnImageName"]
        if "@" in img_name:
            idx_s, stack_s = img_name.split("@", 1)
            idx0 = int(idx_s) - 1
        else:
            idx0, stack_s = 0, img_name
        st_path = _resolve_stack_path(stack_s, path)
        stack_map.setdefault(st_path, []).append(idx0)

    missing_stacks = [str(p) for p in stack_map if not p.exists()]
    warnings_list: list[str] = []

    has_mrcfile = importlib.util.find_spec("mrcfile") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    micelle_diag = None

    if has_mrcfile and not missing_stacks:
        import mrcfile

        first_stack = next(iter(stack_map))
        with mrcfile.mmap(first_stack, permissive=False) as handle:
            shape = handle.data.shape
            box_h = int(shape[-1])
            box_sizes.add(box_h)
            if not pixel_sizes and float(handle.voxel_size["x"]) > 0:
                pixel_sizes.add(round(float(handle.voxel_size["x"]), 6))

    if len(pixel_sizes) > 1:
        warnings_list.append(f"Multiple pixel sizes detected across optics groups: {sorted(pixel_sizes)}")
    if len(box_sizes) > 1:
        warnings_list.append(f"Multiple box sizes detected: {sorted(box_sizes)}")
    if missing_stacks:
        warnings_list.append(f"{len(missing_stacks)} referenced particle stack(s) not found on disk.")

    apix = sorted(pixel_sizes)[0] if pixel_sizes else None
    box_size = sorted(box_sizes)[0] if box_sizes else None
    fov_A = round(apix * box_size, 3) if (apix and box_size) else None

    if run_micelle_check and has_mrcfile and has_torch and not missing_stacks and apix and box_size and box_size >= 8:
        import mrcfile
        import numpy as np
        import torch
        from .micelle import diagnose_micelle_spectrum

        n_take = min(int(max_micelle_samples), n_particles)
        flat_refs = [(st, idx) for st, idxs in stack_map.items() for idx in idxs]
        stride = max(1, len(flat_refs) // max(1, n_take))
        chosen = flat_refs[::stride][:n_take]
        grouped: dict[Path, list[int]] = {}
        for st, idx in chosen:
            grouped.setdefault(st, []).append(idx)
        spectra = []
        for st, idxs in grouped.items():
            with mrcfile.mmap(st, permissive=False) as handle:
                arr = handle.data
                if arr.ndim == 2:
                    arr = arr[None]
                raw = np.asarray(arr[idxs], dtype=np.float32)
                if invert_contrast:
                    raw = -raw
                t = torch.from_numpy(raw)
                spectra.append(torch.fft.rfft2(torch.fft.ifftshift(t, dim=(-2, -1))))
        if spectra:
            obs = torch.cat(spectra, dim=0)
            micelle_diag = diagnose_micelle_spectrum(obs, fov=float(apix * box_size), threshold=micelle_threshold)

    micelle_flag = "on" if (micelle_diag and micelle_diag.get("micelle_detected")) else "auto"
    recommended_mode = "refine" if has_pose_priors else "blind"
    next_actions = [
        f"Run audit_star_integrity('{path}') before launching GPU compute.",
        f"Start with run_stage(mode='{recommended_mode}', ..., micelle='{micelle_flag}', dry_run=True) to verify CLI flags.",
    ]
    if not has_pose_priors:
        next_actions.append(
            "Note: for raw uncentered small complexes (<80 kDa), verify Stage 0 2D centering before trusting blind Phase 1."
        )

    defocus_summary = None
    if defocus_means:
        s_def = sorted(defocus_means)
        defocus_summary = {
            "min_A": round(s_def[0], 1),
            "median_A": round(s_def[len(s_def) // 2], 1),
            "max_A": round(s_def[-1], 1),
        }

    return {
        "status": "ok",
        "star_path": str(path),
        "metrics": {
            "n_particles": n_particles,
            "n_optics_groups": len(optics),
            "box_size_px": box_size,
            "pixel_size_A": apix,
            "nyquist_A": round(2.0 * apix, 4) if apix else None,
            "fov_A": fov_A,
            "voltage_kV": sorted(voltages),
            "defocus_mean_A": defocus_summary,
            "has_pose_priors": has_pose_priors,
            "has_shifts": has_shifts_angst or has_shifts_px,
            "has_halfsets": has_halfsets,
            "halfset_counts": half_counts,
            "n_stack_files": len(stack_map),
            "missing_stack_count": len(missing_stacks),
            "micelle_diagnostic": micelle_diag,
        },
        "recommended_workflow": {
            "mode": recommended_mode,
            "micelle": micelle_flag,
            "solvent_mask": "auto",
            "detect_sym": not has_pose_priors,
        },
        "warnings": warnings_list,
        "next_suggested_actions": next_actions,
    }


# ---------------------------------------------------------------------------
# 4. audit_star_integrity
# ---------------------------------------------------------------------------

def audit_star_integrity(star_path: str | Path) -> dict[str, Any]:
    """Audit a RELION .star file for half-set leakage, invalid CTF values, and shift outliers."""
    path = Path(star_path)
    if not path.exists():
        return {"status": "error", "passed": False, "errors": [f"STAR file not found: {path}"], "warnings": []}

    optics, blk_vals, cols, rows = _extract_star_tables(path)
    errors: list[str] = []
    warnings_list: list[str] = []

    if len(rows) < 2:
        errors.append(f"At least 2 particles are required for gold-standard half-sets, got {len(rows)}.")

    has_halfsets = "_rlnRandomSubset" in cols
    seen_half: dict[str, int] = {}
    cross_half_leaks = 0
    invalid_half_vals = 0
    bad_ctf_rows = 0
    bad_ctf_examples: list[dict[str, Any]] = []
    large_shift_rows = 0
    half_counts = {1: 0, 2: 0}

    for row_idx, row in enumerate(rows, 1):
        meta = dict(blk_vals)
        if optics and "_rlnOpticsGroup" in row:
            gid = int(float(row["_rlnOpticsGroup"]))
            if gid not in optics:
                errors.append(f"Unknown _rlnOpticsGroup {gid}")
                break
            meta.update(optics[gid])
        meta.update(row)

        if has_halfsets:
            try:
                h = int(float(row["_rlnRandomSubset"]))
            except ValueError:
                invalid_half_vals += 1
                h = -1
            if h not in (1, 2):
                invalid_half_vals += 1
            else:
                half_counts[h] += 1
                ident = row["_rlnImageName"].strip()
                if ident in seen_half and seen_half[ident] != h:
                    cross_half_leaks += 1
                seen_half[ident] = h

        ctf_invalid = False
        try:
            du = _safe_float(meta, "_rlnDefocusU")
            dv = _safe_float(meta, "_rlnDefocusV")
            volt = _safe_float(meta, "_rlnVoltage")
            cs = _safe_float(meta, "_rlnSphericalAberration")
            amp = _safe_float(meta, "_rlnAmplitudeContrast")
            bf = _safe_float(meta, "_rlnCtfBfactor", 0.0)
            if (
                du is None or dv is None or volt is None or volt <= 0.0
                or cs is None or cs < 0.0 or amp is None or not (0.0 <= amp <= 1.0)
                or (bf is not None and bf < 0.0)
            ):
                ctf_invalid = True
        except ValueError:
            ctf_invalid = True
        if ctf_invalid:
            bad_ctf_rows += 1
            if len(bad_ctf_examples) < 5:
                bad_ctf_examples.append({
                    "row_index": row_idx,
                    "image": row.get("_rlnImageName"),
                    "defocusU": meta.get("_rlnDefocusU"),
                    "defocusV": meta.get("_rlnDefocusV"),
                    "voltage": meta.get("_rlnVoltage"),
                    "amp_contrast": meta.get("_rlnAmplitudeContrast"),
                })

        px = _safe_float(meta, "_rlnImagePixelSize")
        box = _safe_float(meta, "_rlnImageSize")
        if px and box and box > 0:
            sx = _safe_float(meta, "_rlnOriginXAngst", 0.0) / px if "_rlnOriginXAngst" in meta else _safe_float(meta, "_rlnOriginX", 0.0)
            sy = _safe_float(meta, "_rlnOriginYAngst", 0.0) / px if "_rlnOriginYAngst" in meta else _safe_float(meta, "_rlnOriginY", 0.0)
            if sx is not None and sy is not None and math.hypot(sx, sy) > 0.25 * box:
                large_shift_rows += 1

    if cross_half_leaks > 0:
        errors.append(
            f"GOLD-STANDARD LEAKAGE: {cross_half_leaks} duplicate particle(s) appear in both _rlnRandomSubset 1 and 2."
        )
    if invalid_half_vals > 0:
        errors.append(f"{invalid_half_vals} row(s) have invalid _rlnRandomSubset values (expected 1 or 2).")
    if has_halfsets and (half_counts[1] == 0 or half_counts[2] == 0):
        errors.append(f"Empty half-set detected: {half_counts}.")
    elif has_halfsets:
        ratio = min(half_counts[1], half_counts[2]) / max(half_counts[1], half_counts[2])
        if ratio < 0.85:
            warnings_list.append(f"Imbalanced half-sets ({half_counts[1]} vs {half_counts[2]}, ratio={ratio:.3f}).")
    else:
        warnings_list.append(
            "No _rlnRandomSubset column present; TritonCryoEM will assign deterministic SHA-256 half-sets."
        )

    if bad_ctf_rows > 0:
        errors.append(f"{bad_ctf_rows} row(s) have missing or physically invalid CTF parameters.")
    if large_shift_rows > 0:
        warnings_list.append(
            f"{large_shift_rows} row(s) have prior shifts exceeding 25% of box size; consider recentering."
        )

    return {
        "status": "ok" if not errors else "failed",
        "passed": len(errors) == 0,
        "star_path": str(path),
        "summary": {
            "n_particles": len(rows),
            "has_halfsets": has_halfsets,
            "halfset_counts": half_counts if has_halfsets else None,
            "cross_half_leaks": cross_half_leaks,
            "bad_ctf_rows": bad_ctf_rows,
            "bad_ctf_examples": bad_ctf_examples,
            "large_shift_rows": large_shift_rows,
        },
        "errors": errors,
        "warnings": warnings_list,
    }


# ---------------------------------------------------------------------------
# 5. evaluate_halfmaps
# ---------------------------------------------------------------------------

def evaluate_halfmaps(
    half1_path: str | Path,
    half2_path: str | Path,
    pixel_size_A: float | None = None,
    *,
    mask_path: str | Path | None = None,
    auto_mask: bool = True,
    detect_symmetry: bool = True,
    candidate_groups: tuple[str, ...] = ("C2", "C3", "C4", "D2", "D3", "D4", "T", "O", "I"),
    randomize_repeats: int = 16,
    seed: int = 0,
    output_sharpened_mrc: str | Path | None = None,
    include_fsc_curve: bool = False,
) -> dict[str, Any]:
    """Compute gold-standard Chen (2013) FSC, Guinier B-factor, and optional cross-half symmetry."""
    import mrcfile
    import numpy as np
    from .postprocess import postprocess_half_maps

    p1, p2 = Path(half1_path), Path(half2_path)
    if not p1.exists() or not p2.exists():
        return {"status": "error", "error": f"Half-map not found: {p1} or {p2}"}

    with mrcfile.open(p1, permissive=False) as h1:
        a = np.asarray(h1.data, dtype=np.float32).copy()
        vox1 = float(h1.voxel_size["x"])
    with mrcfile.open(p2, permissive=False) as h2:
        b = np.asarray(h2.data, dtype=np.float32).copy()

    apix = float(pixel_size_A) if pixel_size_A is not None else vox1
    if not math.isfinite(apix) or apix <= 0.0:
        return {"status": "error", "error": "Positive pixel_size_A is required (not found in MRC header)."}

    mask_arr = None
    if mask_path is not None:
        with mrcfile.open(mask_path, permissive=False) as hm:
            mask_arr = np.asarray(hm.data, dtype=np.float32).copy()

    merged, summary = postprocess_half_maps(
        a,
        b,
        apix,
        mask=mask_arr,
        auto_mask=(auto_mask and mask_arr is None),
        randomize_repeats=int(randomize_repeats),
        seed=int(seed),
    )

    artifacts: dict[str, str] = {}
    if output_sharpened_mrc is not None:
        out_p = Path(output_sharpened_mrc)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with mrcfile.new(out_p, overwrite=True) as hm:
            hm.set_data(np.ascontiguousarray(merged, dtype=np.float32))
            hm.set_volume()
            hm.voxel_size = apix
        artifacts["sharpened_mrc"] = str(out_p)

    sym_report = None
    if detect_symmetry:
        import torch
        from .symmetry import detect_symmetry_from_c1

        sym_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        raw_sym = detect_symmetry_from_c1(
            torch.from_numpy(a).to(sym_dev),
            torch.from_numpy(b).to(sym_dev),
            candidate_groups=candidate_groups,
        )
        sym_report = {
            "proposed_groups": raw_sym["proposed_groups"],
            "selected_group": raw_sym["selected_group"],
            "evidence": raw_sym["evidence"],
            "collapse_authorized": raw_sym["collapse_authorized"],
            "top_candidates": [
                {
                    "name": c["name"],
                    "order": int(c["order"]),
                    "score": round(float(c["score"]), 4),
                    "min_cross_ratio": round(float(c["min_cross_ratio"]), 4),
                    "pure_noise_p_fwer": c["pure_noise_p_fwer"],
                    "effect_size_pass": bool(c["effect_size_pass"]),
                }
                for c in sorted(raw_sym["candidates"], key=lambda r: -r["score"])[:5]
            ],
        }

    compact_metrics = {
        "box_size_px": int(a.shape[0]),
        "pixel_size_A": round(apix, 5),
        "nyquist_A": round(float(summary["nyquist_A"]), 4),
        "unmasked_fsc0143_A": summary["fsc_0143_resolution_A"],
        "masked_fsc0143_A": summary.get("masked_fsc0143_A"),
        "chen2013_fsc_true_0143_A": summary.get("chen2013_fsc_true_0143_A"),
        "chen2013_fsc_true_05_A": summary.get("chen2013_fsc_true_05_A"),
        "guinier_B_A2": round(float(summary["guinier_B_A2"]), 2),
        "fsc_mask": summary["fsc_mask"],
        "mask_info": summary.get("mask_info"),
        "symmetry": sym_report,
    }
    if include_fsc_curve:
        compact_metrics["frequency_inv_A"] = summary["frequency_inv_A"]
        compact_metrics["fsc_unmasked"] = summary["fsc"]
        if "fsc_true" in summary:
            compact_metrics["fsc_true"] = summary["fsc_true"]

    return {
        "status": "ok",
        "half1_path": str(p1),
        "half2_path": str(p2),
        "metrics": compact_metrics,
        "artifacts": artifacts,
    }


# ---------------------------------------------------------------------------
# 6. run_stage (subprocess-isolated, TQDM-disabled, dry-run default)
# ---------------------------------------------------------------------------

def run_stage(
    mode: str,
    in_parts: str | Path,
    out_dir: str | Path,
    *,
    in_3dref: str | Path | None = None,
    in_mask: str | Path | None = None,
    sym: str = "C1",
    device: str = "auto",
    devices: str | None = None,
    batch_size: int = 64,
    iterations: int | None = None,
    micelle: str = "auto",
    solvent_mask: str = "auto",
    defocus_polish: bool = False,
    detect_sym: bool = False,
    oversample: float = 1.0,
    mass_kda: float | None = None,
    skip_stage0: bool = False,
    extra_args: list[str] | None = None,
    dry_run: bool = True,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Build or run a verified `triton-cryoem-relion` stage with log redirection and JSON output."""
    if mode not in _VALID_MODES:
        return {"status": "error", "error": f"mode must be one of {_VALID_MODES}, got {mode!r}"}
    if micelle not in ("off", "on", "auto"):
        return {"status": "error", "error": f"micelle must be 'off', 'on', or 'auto', got {micelle!r}"}
    if solvent_mask not in ("off", "auto"):
        return {"status": "error", "error": f"solvent_mask must be 'off' or 'auto', got {solvent_mask!r}"}

    parts_p = Path(in_parts)
    out_p = Path(out_dir)
    if not parts_p.exists():
        return {"status": "error", "error": f"Input STAR file not found: {parts_p}"}
    if in_3dref is not None and not Path(in_3dref).exists():
        return {"status": "error", "error": f"Input 3D reference not found: {in_3dref}"}
    if in_mask is not None and not Path(in_mask).exists():
        return {"status": "error", "error": f"Input mask not found: {in_mask}"}

    resolved_device = probe_hardware()["recommended_device"] if device == "auto" else device
    cmd = [
        sys.executable, "-m", "triton_cryoem.relion_bridge",
        "--mode", mode, "--in_parts", str(parts_p), "--o", str(out_p),
        "--sym", sym, "--batch_size", str(int(batch_size)),
        "--oversample", str(float(oversample)), "--micelle", micelle,
        "--solvent_mask", solvent_mask,
        "--defocus_polish", "1" if defocus_polish else "0",
        "--detect_sym", "1" if detect_sym else "0",
        "--device", resolved_device,
    ]
    for flag, val in (
        ("--devices", devices),
        ("--in_3dref", None if in_3dref is None else str(in_3dref)),
        ("--in_mask", None if in_mask is None else str(in_mask)),
        ("--iterations", None if iterations is None else str(int(iterations))),
        ("--mass_kda", None if mass_kda is None else str(float(mass_kda))),
        ("--skip_stage0", "1" if skip_stage0 else None),
    ):
        if val is not None:
            cmd.extend([flag, val])
    if extra_args:
        cmd.extend([str(a) for a in extra_args])

    if dry_run:
        return {
            "status": "dry_run",
            "mode": mode,
            "device": resolved_device,
            "command": cmd,
            "out_dir": str(out_p),
            "note": "Re-run with dry_run=False to execute with TQDM_DISABLE=1 and file logging.",
        }

    out_p.mkdir(parents=True, exist_ok=True)
    log_path = out_p / "agent_stage.log"
    env = dict(os.environ)
    env["TQDM_DISABLE"] = "1"
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.run(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env, timeout=timeout_s, check=False)
    wall_s = round(time.perf_counter() - t0, 3)

    tail_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    artifacts = sorted(
        str(p)
        for p in out_p.iterdir()
        if p.is_file() and p.suffix.lower() in {".mrc", ".mrcs", ".star", ".json"}
    )
    return {
        "status": "ok" if proc.returncode == 0 else "error",
        "exit_code": int(proc.returncode),
        "mode": mode,
        "device": resolved_device,
        "wall_s": wall_s,
        "log_path": str(log_path),
        "log_tail": tail_lines,
        "artifacts": artifacts,
    }


def load_tools_schema() -> dict[str, Any]:
    """Load the repository's canonical OpenAI/MCP-compatible JSON tool schema."""
    candidates = [
        Path(__file__).resolve().parents[1] / "agent_kit" / "tools_schema.json",
        Path.cwd() / "agent_kit" / "tools_schema.json",
    ]
    for cand in candidates:
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    return {"status": "error", "error": "agent_kit/tools_schema.json not found"}


# ---------------------------------------------------------------------------
# CLI Entry Point: `triton-cryoem-agent`
# ---------------------------------------------------------------------------

def _dispatch_json(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    table = {
        "probe": lambda _: probe_hardware(),
        "primitives": lambda _: list_verified_primitives(),
        "inspect": lambda kw: inspect_dataset(**kw),
        "audit": lambda kw: audit_star_integrity(**kw),
        "evaluate": lambda kw: evaluate_halfmaps(**kw),
        "run": lambda kw: run_stage(**kw),
        "schema": lambda _: load_tools_schema(),
    }
    fn = table.get(tool)
    return fn(args) if fn is not None else {"status": "error", "error": f"Unknown tool {tool!r}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="triton-cryoem-agent",
        description="Standardized JSON-only AI agent interface for TritonCryoEM.",
    )
    sub = parser.add_subparsers(dest="tool", required=True)
    for name in ("probe", "primitives", "schema"):
        sub.add_parser(name).add_argument("--args-json", default=None)

    p_ins = sub.add_parser("inspect", help="Inspect .star metadata and optional micelle spectrum")
    p_ins.add_argument("--star-path", dest="star_path")
    p_ins.add_argument("--max-micelle-samples", type=int, default=512)
    p_ins.add_argument("--no-micelle-check", action="store_true")
    p_ins.add_argument("--args-json", default=None)

    p_aud = sub.add_parser("audit", help="Audit .star for half-set leakage and CTF/shift sanity")
    p_aud.add_argument("--star-path", dest="star_path")
    p_aud.add_argument("--args-json", default=None)

    p_eval = sub.add_parser("evaluate", help="Evaluate half-maps (Chen 2013 FSC + cross-half symmetry)")
    p_eval.add_argument("--half1", dest="half1_path")
    p_eval.add_argument("--half2", dest="half2_path")
    p_eval.add_argument("--apix", dest="pixel_size_A", type=float, default=None)
    p_eval.add_argument("--mask", dest="mask_path", default=None)
    p_eval.add_argument("--no-auto-mask", action="store_true")
    p_eval.add_argument("--no-symmetry", action="store_true")
    p_eval.add_argument("--out-mrc", dest="output_sharpened_mrc", default=None)
    p_eval.add_argument("--include-fsc-curve", action="store_true")
    p_eval.add_argument("--args-json", default=None)

    p_run = sub.add_parser("run", help="Dry-run or execute a verified triton-cryoem-relion stage")
    p_run.add_argument("--mode", choices=_VALID_MODES)
    p_run.add_argument("--in-parts", dest="in_parts")
    p_run.add_argument("--out-dir", dest="out_dir")
    p_run.add_argument("--in-3dref", dest="in_3dref", default=None)
    p_run.add_argument("--in-mask", dest="in_mask", default=None)
    p_run.add_argument("--sym", default="C1")
    p_run.add_argument("--device", default="auto")
    p_run.add_argument("--devices", default=None)
    p_run.add_argument("--batch-size", type=int, default=64)
    p_run.add_argument("--iterations", type=int, default=None)
    p_run.add_argument("--micelle", choices=("off", "on", "auto"), default="auto")
    p_run.add_argument("--solvent-mask", choices=("off", "auto"), default="auto")
    p_run.add_argument("--defocus-polish", action="store_true")
    p_run.add_argument("--detect-sym", action="store_true")
    p_run.add_argument("--oversample", type=float, default=1.0)
    p_run.add_argument("--mass-kda", type=float, default=None)
    p_run.add_argument("--skip-stage0", action="store_true")
    p_run.add_argument("--execute", action="store_true", help="Actually execute (default is dry-run)")
    p_run.add_argument("--args-json", default=None)

    ns = parser.parse_args(argv)
    if ns.args_json is not None:
        kwargs = json.loads(ns.args_json)
    elif ns.tool == "inspect":
        kwargs = {"star_path": ns.star_path, "max_micelle_samples": ns.max_micelle_samples, "run_micelle_check": not ns.no_micelle_check}
    elif ns.tool == "audit":
        kwargs = {"star_path": ns.star_path}
    elif ns.tool == "evaluate":
        kwargs = {
            "half1_path": ns.half1_path, "half2_path": ns.half2_path, "pixel_size_A": ns.pixel_size_A,
            "mask_path": ns.mask_path, "auto_mask": not ns.no_auto_mask, "detect_symmetry": not ns.no_symmetry,
            "output_sharpened_mrc": ns.output_sharpened_mrc, "include_fsc_curve": ns.include_fsc_curve,
        }
    elif ns.tool == "run":
        kwargs = {
            "mode": ns.mode, "in_parts": ns.in_parts, "out_dir": ns.out_dir,
            "in_3dref": ns.in_3dref, "in_mask": ns.in_mask, "sym": ns.sym,
            "device": ns.device, "devices": ns.devices, "batch_size": ns.batch_size,
            "iterations": ns.iterations, "micelle": ns.micelle, "solvent_mask": ns.solvent_mask,
            "defocus_polish": ns.defocus_polish, "detect_sym": ns.detect_sym,
            "oversample": ns.oversample, "mass_kda": ns.mass_kda,
            "skip_stage0": ns.skip_stage0, "dry_run": not ns.execute,
        }
    else:
        kwargs = {}

    result = _dispatch_json(ns.tool, kwargs)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("status") != "error" else 1


__all__ = [
    "audit_star_integrity", "evaluate_halfmaps", "inspect_dataset",
    "list_verified_primitives", "load_tools_schema", "main", "probe_hardware", "run_stage",
]


if __name__ == "__main__":
    raise SystemExit(main())

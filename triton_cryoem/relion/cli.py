"""Command-line interface and mode dispatcher for `triton-cryoem-relion`."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import traceback
import warnings

import torch

from ..kernels import __version__
from .abinitio_blind import run_abinitio_job, run_blind_job
from .class2d_mode import run_class2d_job
from .global_mode import run_global_job
from .hook import run_external_reconstruct
from .particles import Particles, resolve_devices
from .refine_job import _run_reconstruct_or_refine_core
from .star_io import atomic_text, build_point_group_symmetry


def run_job(args, unknown) -> None:
    devices = resolve_devices(getattr(args, "devices", None), args.device)
    for target in devices:
        if target.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("Apple GPU unavailable")
        if target.type == "cuda" and (
            not torch.cuda.is_available()
            or (target.index is not None and target.index >= torch.cuda.device_count())
        ):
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
    if args.mode == "class2d":
        run_class2d_job(args, unknown, device, output, abort, devices)
        return
    if args.mode == "global":
        run_global_job(args, unknown, device, output, abort, devices)
        return
    if args.mode == "blind":
        run_blind_job(args, unknown, device, output, abort, devices)
        return

    particles = Particles(args.in_parts)
    symmetry = build_point_group_symmetry(args.sym)
    _run_reconstruct_or_refine_core(args, unknown, particles, symmetry, devices, output, abort)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"triton-cryoem-relion {__version__}")
    parser.add_argument("--o")
    parser.add_argument("--in_parts")
    parser.add_argument("--in_3dref")
    parser.add_argument("--in_mask", help="Optional input 3D soft solvent mask (.mrc)")
    parser.add_argument(
        "--mode",
        choices=("refine", "reconstruct", "abinitio", "class2d", "global", "blind"),
        default="reconstruct",
    )
    parser.add_argument("--sym", default="C1")
    parser.add_argument("--j", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--iterations",
        type=int,
        help="Updates (abinitio default: 30); epochs (class2d default: 10); iterations per stage (refine/blind default: 1)",
    )
    parser.add_argument("--oversample", type=float, default=1.0)
    parser.add_argument("--defocus_polish", type=int, choices=(0, 1), default=0)
    parser.add_argument("--defocus_range", type=float, default=200.0, help="1D defocus search half-range in Angstroms")
    parser.add_argument("--defocus_step", type=float, default=100.0, help="1D defocus grid spacing in Angstroms")
    parser.add_argument(
        "--defocus_method",
        choices=("paired", "paired_shell", "baseline"),
        default="paired",
        help="1D defocus kernel path (default: symmetric paired)",
    )
    parser.add_argument(
        "--cone_rescore",
        type=int,
        choices=(0, 1),
        default=1,
        help="Rescore cached local cone projections after per-particle defocus update",
    )
    parser.add_argument("--invert_contrast", type=int, choices=(0, 1), default=1)
    parser.add_argument("--init_lowpass", type=float, default=40.0, help="Initial reference low-pass filter in Angstroms")
    parser.add_argument("--resolutions", default="20,10,5,0")
    parser.add_argument("--angle_step", type=float, default=3.0)
    parser.add_argument("--shift_step", type=float, default=1.5, help="Angstroms")
    parser.add_argument("--shift_half_width", type=int, default=1, help="Local translation stencil half-width")
    parser.add_argument(
        "--posterior_mode",
        choices=("soft", "map"),
        default="soft",
        help="Bayesian Top-K soft-posterior marginalization (default) or hard MAP updates",
    )
    parser.add_argument("--posterior_mass", type=float, default=0.999, help="Retained posterior mass target for Top-K soft M-step")
    parser.add_argument("--max_rot_keep", type=int, default=8, help="Initial max rotations kept per particle in soft M-step")
    parser.add_argument(
        "--whitening",
        type=int,
        choices=(0, 1),
        default=None,
        help="Per-half colored-noise shell whitening 1/nu_h(r) (default: 1 for refine/blind, 0 for reconstruct)",
    )
    parser.add_argument(
        "--micelle",
        choices=("off", "on"),
        default="off",
        help="Rank-5 Friedel-real annular micelle deflation Pi_n (off/on; enable explicitly for detergent-solubilized samples)",
    )
    parser.add_argument("--micelle_band", default="16,50", help="Micelle deflation band in Angstroms (low,high)")
    parser.add_argument(
        "--solvent_mask",
        choices=("off", "auto"),
        default="off",
        help="Per-half soft solvent mask and Chen (2013) phase-randomized masked FSC postprocessing",
    )
    parser.add_argument(
        "--wiener_filter",
        type=int,
        choices=(0, 1),
        default=None,
        help="Apply 1D gold-standard FSC_true(r) radial Wiener filter between stages (default: 0 for refine, 1 for blind)",
    )
    parser.add_argument(
        "--mstep_method",
        choices=("auto", "factorized", "scatter64", "centered", "legacy"),
        default="auto",
        help="Soft M-step kernel dispatch",
    )
    parser.add_argument("--detect_sym", type=int, choices=(0, 1), default=0, help="Run cross-half point-group symmetry detection on final half-maps")

    # Ab-initio (Phase 1) options
    parser.add_argument("--abinitio_box_size", type=int, default=0, help="Even low-resolution map size; 0 selects min(32, native box size)")
    parser.add_argument("--abinitio_global_rotations", type=int, default=1024, help="Number of global SO(3) orientation candidates")
    parser.add_argument("--abinitio_top_b", type=int, default=4, help="Number of orientation/shift hypotheses retained per particle")
    parser.add_argument("--abinitio_seed", type=int, default=0)
    parser.add_argument("--abinitio_rotation_chunk_size", type=int, default=256, help="Maximum orientations scored in one chunk")
    parser.add_argument("--abinitio_shift_range", type=int, default=1, help="Translation-grid half-width in steps")
    parser.add_argument("--abinitio_shift_step", type=float, default=1.0, help="Translation-grid spacing in low-resolution map pixels")
    parser.add_argument(
        "--abinitio_coarse_method",
        choices=("auto", "exhaustive", "bounded", "fp16_gemm", "polar_fft", "cached_v2", "wmma_v2"),
        default="auto",
        help="Coarse orientation search operator (v0.2.3 Op-3)",
    )
    parser.add_argument("--abinitio_stage_boxes", default=None, help="Optional comma-separated frequency-marching box sizes, e.g. 64,128")
    parser.add_argument("--abinitio_recenter_interval", type=int, default=0, help="Recenter volume every K SGD updates (0 disables)")
    parser.add_argument("--abinitio_support_radius", type=float, default=None, help="Optional spherical support radius in coarse-map pixels")
    parser.add_argument("--abinitio_solvent_clamp", type=float, default=None, help="Optional negative density clamp factor in [0, 1]")
    parser.add_argument("--abinitio_final_rotations", type=int, default=None, help="Optional orientation count for final assignment pass")
    parser.add_argument("--abinitio_final_local_step", type=float, default=None, help="Optional final local angular step in degrees")

    # Stage 0 Class2D options
    parser.add_argument("--class2d_box_size", type=int, default=0, help="Even Stage 0 box size; 0 selects min(128, native box size)")
    parser.add_argument("--class2d_classes", type=int, default=32, help="Number of 2D classes")
    parser.add_argument("--class2d_shift_sigma", type=float, default=3.6, help="Translation prior std in Stage 0 pixels")
    parser.add_argument("--class2d_max_res", type=float, default=0.0, help="Optional max Stage 0 resolution in Angstroms (0 = auto)")
    parser.add_argument("--class2d_auto_freeze", type=int, choices=(1, 2), default=None, help="Freeze stable 2D templates and run 1-2 E-only rounds")
    parser.add_argument("--class2d_per_half", type=int, choices=(0, 1), default=0, help="Run Stage 0 independently per half-set")
    parser.add_argument("--mass_kda", type=float, default=500.0, help="Approximate complex molecular weight in kDa for Stage 0 search taper")

    # Phase 2 Global Polar-Ring options
    parser.add_argument("--global_box_size", type=int, default=0, help="Even Phase 2 box size; 0 selects min(128, native box size)")
    parser.add_argument("--global_views", default="1024,2048,4096", help="Comma-separated S^2 view counts per global round")
    parser.add_argument("--global_resolutions", default=None, help="Optional comma-separated alignment resolutions in Angstroms per global round")
    parser.add_argument("--global_shift_range", type=int, default=2, help="Initial Phase 2 translation stencil half-width")
    parser.add_argument("--global_shift_step", type=float, default=1.0, help="Initial Phase 2 translation step in working-box pixels")
    parser.add_argument("--global_topk", type=int, default=16, help="Posterior Top-K poses retained per particle in Phase 2 M-step")

    # Full Blind Pipeline options
    parser.add_argument("--skip_stage0", type=int, choices=(0, 1), default=0, help="Skip Stage 0 2D centering in --mode blind")
    parser.add_argument("--blind_class2d_epochs", type=int, default=10, help="Stage 0 epochs inside --mode blind")
    parser.add_argument("--blind_abinitio_iterations", type=int, default=30, help="Phase 1 Ab-Initio updates inside --mode blind")

    default_dev = os.environ.get("TRITON_CRYOEM_DEVICE")
    if default_dev is None:
        default_dev = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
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
            if args.mode == "abinitio":
                args.iterations = 30
            elif args.mode == "class2d":
                args.iterations = 10
            else:
                args.iterations = 1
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

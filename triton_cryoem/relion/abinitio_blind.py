"""Phase 1 `--mode abinitio` and end-to-end zero-prior `--mode blind` pipeline drivers."""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
import time

import numpy as np
import torch

from ..bayesian import strict_lowpass
from ..micelle import diagnose_micelle_spectrum
from .class2d_mode import run_class2d_subset
from .global_mode import _build_global_schedule, _resample_real_seed_to_fourier, run_global_half_rounds
from .particles import (
    Particles,
    abinitio_particle_loader,
    estimate_ctf_noise_signal_prior,
    load_cropped_spectra,
    parse_int_list,
)
from .refine_job import _clone_args_for_blind_phase3, _run_reconstruct_or_refine_core
from .star_io import (
    _evict_page_cache,
    atomic_text,
    build_point_group_symmetry,
    write_mrc,
    write_output_nodes,
    write_star,
)


def run_abinitio_job(args, unknown, device, output, abort, devices=None):
    from ..ab_initio import AbInitioConfig, fourier_coordinates, run_ab_initio_reconstruction

    if args.in_3dref:
        raise ValueError("--mode abinitio does not accept --in_3dref; initial reconstruction uses no reference")
    if args.defocus_polish:
        raise ValueError("--defocus_polish is only supported by --mode refine or --mode blind")
    if args.oversample != 1.0:
        raise ValueError("--oversample is not used by --mode abinitio; select --abinitio_box_size instead")
    if (
        args.abinitio_global_rotations < 1
        or args.abinitio_top_b < 1
        or args.abinitio_rotation_chunk_size < 1
        or args.abinitio_shift_range < 0
        or args.abinitio_seed < 0
        or args.abinitio_recenter_interval < 0
        or not math.isfinite(args.abinitio_shift_step)
        or args.abinitio_shift_step <= 0
    ):
        raise ValueError("Invalid ab-initio orientation count, top-B, chunk size, translation grid, or seed")
    if args.abinitio_top_b > args.abinitio_global_rotations:
        raise ValueError("Ab-initio top-B must not exceed --abinitio_global_rotations")

    stage_boxes = tuple(parse_int_list(args.abinitio_stage_boxes)) if args.abinitio_stage_boxes else None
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
        coarse_search_method=args.abinitio_coarse_method,
        rotation_chunk_size=args.abinitio_rotation_chunk_size,
        global_shift_half_width=args.abinitio_shift_range,
        global_shift_step_px=args.abinitio_shift_step,
        stage_box_sizes=stage_boxes,
        recenter_interval=args.abinitio_recenter_interval,
        support_radius=args.abinitio_support_radius,
        solvent_clamp_negative=args.abinitio_solvent_clamp,
        final_n_global_rotations=args.abinitio_final_rotations,
        final_local_step_deg=args.abinitio_final_local_step,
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
        "coarse_search_method": args.abinitio_coarse_method,
        "stage_box_sizes": list(stage_boxes) if stage_boxes is not None else None,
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



def run_blind_job(args, unknown, device, output, abort, devices=None):
    """Mode `blind`: Full v0.2.3 zero-prior blind pipeline (Stage 0 -> Phase 1 -> Phase 2 -> Phase 3 -> PostProcess)."""
    from ..ab_initio import AbInitioConfig, fourier_coordinates, run_ab_initio_reconstruction

    if args.in_3dref:
        raise ValueError("--mode blind forbids --in_3dref; blind reconstruction uses zero external reference")
    particles = Particles(args.in_parts, ignore_pose_priors=True, require_halfsets=True)
    symmetry = build_point_group_symmetry(args.sym)
    row_halves = [np.flatnonzero(particles.half == h) for h in (1, 2)]
    t_start = time.perf_counter()
    timings = {}

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext(), torch.no_grad():
        work_box_req = args.global_box_size if args.global_box_size > 0 else args.class2d_box_size
        obs_halves, ct_halves, noise_halves, tau_halves, mic_diags = [], [], [], [], []
        work_box = None
        work_pixel = None
        for rids in row_halves:
            obs, ct, box, px = load_cropped_spectra(
                particles,
                work_box_req,
                device,
                bool(args.invert_contrast),
                row_ids=rids,
                abort=abort,
                evict_fn=_evict_page_cache,
            )
            noise, tau = estimate_ctf_noise_signal_prior(obs, ct)
            obs_halves.append(obs)
            ct_halves.append(ct)
            noise_halves.append(noise)
            tau_halves.append(tau)
            mic_diags.append(diagnose_micelle_spectrum(obs, box * px))
            work_box, work_pixel = box, px

        # Stage 0: Independent per-half 2D classification & centering.
        centers_halves = [torch.zeros((len(rids), 2), device=device, dtype=torch.float32) for rids in row_halves]
        stage0_info = {"skipped": bool(args.skip_stage0)}
        if not args.skip_stage0:
            t0 = time.perf_counter()
            s0_halves = {}
            for h_idx in (0, 1):
                res = run_class2d_subset(
                    obs_halves[h_idx],
                    ct_halves[h_idx],
                    work_pixel,
                    n_classes=args.class2d_classes,
                    epochs=args.blind_class2d_epochs,
                    batch_size=args.batch_size,
                    mass_kda=args.mass_kda,
                    shift_sigma=args.class2d_shift_sigma,
                    max_res_A=args.class2d_max_res,
                    auto_freeze=args.class2d_auto_freeze,
                    seed=args.abinitio_seed + (h_idx + 1) * 101,
                    abort=abort,
                )
                centers_halves[h_idx] = res["S"].to(device=device, dtype=torch.float32)
                s0_halves[f"half{h_idx + 1}"] = {
                    "reliable_fraction": round(float(res["reliable"].float().mean().item()), 4),
                    "micelle_diag": res["micelle_diag"],
                    "coarse_centering": res["coarse_centering"],
                }
            stage0_info["halves"] = s0_halves
            timings["stage0_sec"] = round(time.perf_counter() - t0, 3)

        # Phase 1: Zero-prior shared low-pass Ab-Initio initial model from white noise.
        t1 = time.perf_counter()
        ab_box = args.abinitio_box_size if args.abinitio_box_size > 0 else min(32, work_box)
        loader, ab_ctfs, ab_size, ab_pixel = abinitio_particle_loader(
            particles, ab_box, device, bool(args.invert_contrast), abort
        )
        base_shifts_ab = torch.zeros((len(particles.rows), 2), device=device, dtype=torch.float32)
        for rids, c_h in zip(row_halves, centers_halves):
            base_shifts_ab[torch.as_tensor(rids, device=device)] = c_h * (work_pixel / ab_pixel)
        ab_cfg = AbInitioConfig(
            box_size=ab_size,
            iterations=args.blind_abinitio_iterations,
            batch_size=min(args.batch_size, len(particles.rows)),
            n_global_rotations=args.abinitio_global_rotations,
            top_b=min(args.abinitio_top_b, args.abinitio_global_rotations),
            symmetry=args.sym,
            seed=args.abinitio_seed,
            device=str(device),
            devices=None if devices is None else tuple(str(d) for d in devices),
            backend="auto",
            coarse_search_method=args.abinitio_coarse_method,
            rotation_chunk_size=args.abinitio_rotation_chunk_size,
            global_shift_half_width=args.abinitio_shift_range,
            global_shift_step_px=args.abinitio_shift_step,
            recenter_interval=args.abinitio_recenter_interval,
            support_radius=args.abinitio_support_radius,
            solvent_clamp_negative=args.abinitio_solvent_clamp,
            final_global_assignment=False,
        )
        ab_res = run_ab_initio_reconstruction(
            None,
            fourier_coordinates(ab_size),
            ab_ctfs,
            config=ab_cfg,
            particle_loader=loader,
            n_particles=len(particles.rows),
            base_shifts=base_shifts_ab,
        )
        fov = float(work_box) * float(work_pixel)
        seed_vol = _resample_real_seed_to_fourier(
            ab_res.volume_real.detach().cpu().numpy(), ab_pixel, work_box, work_pixel, device
        )
        lp_ang = float(args.init_lowpass) if args.init_lowpass > 0 else 30.0
        seed_lp_r = max(2.0, min(float(max(2, ab_size // 2 - 1)), float(max(2, work_box // 2 - 2)), fov / lp_ang))
        seed_vol = strict_lowpass(seed_vol, seed_lp_r).contiguous()
        timings["phase1_sec"] = round(time.perf_counter() - t1, 3)

        # Phase 2: Independent half-set Polar-Ring global search.
        t2 = time.perf_counter()
        mic_active = [
            args.micelle == "on" or (args.micelle == "auto" and bool(d_info["micelle_detected"]))
            for d_info in mic_diags
        ]
        rounds_spec = _build_global_schedule(args, work_box, work_pixel)
        _, rot_halves, shift_halves, round_logs = run_global_half_rounds(
            obs_halves,
            ct_halves,
            noise_halves,
            tau_halves,
            [seed_vol, seed_vol.clone()],
            centers_halves,
            work_pixel,
            rounds_spec,
            symmetry=symmetry,
            batch_size=args.batch_size,
            micelle_active=mic_active,
            use_solvent_mask=(args.solvent_mask != "off"),
            use_wiener_filter=bool(args.wiener_filter) if args.wiener_filter is not None else True,
            topk=args.global_topk,
            abort=abort,
        )
        for rids, rh, sh in zip(row_halves, rot_halves, shift_halves):
            particles.R[rids] = rh.cpu().numpy()
            particles.S[rids] = sh.cpu().numpy() * (work_pixel / particles.pixels[rids, None])
        timings["phase2_sec"] = round(time.perf_counter() - t2, 3)

        # Release Stage 0 / Phase 2 cropped spectra before Phase 3 full-box local refinement.
        del obs_halves, ct_halves, noise_halves, tau_halves, seed_vol

    # Phase 3: Full-box multi-scale local refinement + 1D CtfRefine + Chen (2013) PostProcess.
    t3 = time.perf_counter()
    blind_args = _clone_args_for_blind_phase3(args)
    summary = _run_reconstruct_or_refine_core(
        blind_args,
        unknown,
        particles,
        symmetry,
        devices if devices is not None else (device,),
        output,
        abort,
        mode_override="refine",
        extra_summary={
            "mode": "blind",
            "input_pose_priors_ignored": True,
            "reference_map_used": False,
            "stage0": stage0_info,
            "phase1": {
                "box_size": ab_size,
                "pixel_size_A": ab_pixel,
                "shared_seed_radius": seed_lp_r,
                "shared_seed_lowpass_A": round(fov / seed_lp_r, 2),
                "coarse_search_method": args.abinitio_coarse_method,
            },
            "phase2": {
                "box_size": work_box,
                "pixel_size_A": work_pixel,
                "rounds": round_logs,
            },
            "micelle_mode": args.micelle,
            "micelle_active_halves": mic_active,
            "micelle_diag_halves": mic_diags,
        },
    )
    timings["phase3_and_post_sec"] = round(time.perf_counter() - t3, 3)
    timings["total_sec"] = round(time.perf_counter() - t_start, 3)
    blind_summary = {
        "mode": "blind",
        "timings": timings,
        "fsc_0143_resolution_A": summary.get("fsc_0143_resolution_A"),
        "chen2013_fsc_true_0143_A": summary.get("chen2013_fsc_true_0143_A"),
        "micelle_active_halves": mic_active,
        "input_pose_priors_ignored": True,
        "reference_map_used": False,
    }
    atomic_text(output / "blind_summary.json", json.dumps(blind_summary, indent=2, allow_nan=False) + "\n")

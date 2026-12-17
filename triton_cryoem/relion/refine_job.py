"""Gold-Standard reconstruct and multi-scale local refine job drivers for `triton-cryoem-relion`."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import torch

from .._refinement_common import fp64_device

from ..distributed import DevicePool
from ..micelle import diagnose_micelle_spectrum
from ..postprocess import (
    apply_mask_and_wiener,
    build_half_solvent_mask,
    compute_gold_standard_wiener_filter,
)
from ..symmetry import (
    detect_point_group_cross_half,
    is_exact_cubic_lattice_group,
    symmetrize_halfspace_cubic_exact,
)
from .particles import Particles, parse_band_pair
from .refine_ops import (
    accumulate_half,
    add_initial_reference,
    divide_accumulators,
    estimate_half_shell_noise_variance_parts,
    even_ceil,
    finalize_shell_noise_variance,
    postprocess_half_maps,
    refine_stage,
    refinement_reference,
    unfiltered_real_map,
)
from .star_io import atomic_text, load_user_mask, write_mrc, write_output_nodes, write_star


def _diagnose_half_micelle(batches, max_samples: int = 512) -> dict:
    """Estimate blind 2D radial micelle power strictly inside one half-set."""
    collected = []
    fov = None
    target_d = None
    total = 0
    for batch in batches():
        Y = batch["Y"]
        d, a = int(batch["D"]), float(batch["a"])
        if target_d is None:
            target_d = d
            fov = d * a
        if d != target_d:
            continue
        take = min(len(Y), max_samples - total)
        if take > 0:
            collected.append(Y[:take])
            total += take
        if total >= max_samples:
            break
    if not collected or fov is None:
        return {"micelle_detected": False, "reason": "no_matching_spectra"}
    return diagnose_micelle_spectrum(torch.cat(collected, dim=0), fov)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _clone_args_for_blind_phase3(args):
    cloned = argparse.Namespace(**vars(args))
    cloned.mode = "refine"
    cloned.in_3dref = None
    if cloned.whitening is None:
        cloned.whitening = 1
    if cloned.solvent_mask == "off" and not cloned.in_mask:
        cloned.solvent_mask = "auto"
    if cloned.wiener_filter is None:
        cloned.wiener_filter = 1
    return cloned


def _finalize_halfmap_job(
    args,
    unknown,
    particles: Particles,
    symmetry: np.ndarray,
    devices: tuple[torch.device, ...],
    output: Path,
    abort: Path,
    *,
    extra_summary: dict | None = None,
) -> dict:
    return _run_reconstruct_or_refine_core(
        args,
        unknown,
        particles,
        symmetry,
        devices,
        output,
        abort,
        mode_override="reconstruct",
        extra_summary=extra_summary,
    )


def _run_reconstruct_or_refine_core(
    args,
    unknown,
    particles: Particles,
    symmetry: np.ndarray,
    devices: tuple[torch.device, ...],
    output: Path,
    abort: Path,
    *,
    mode_override: str | None = None,
    extra_summary: dict | None = None,
) -> dict:
    active_mode = args.mode if mode_override is None else mode_override
    device = devices[0]
    output_pixel = float(particles.pixels.min())
    size = even_ceil(max(d * a for d, a in zip(particles.sizes, particles.pixels)) / output_pixel)
    padded = even_ceil(args.oversample * size)
    schedule = [float(x) for x in args.resolutions.split(",")]
    if not schedule or any(not math.isfinite(x) or x < 0 for x in schedule):
        raise ValueError("Resolutions must be nonnegative; 0 means native limit")
    if args.angle_step < 0 or args.shift_step < 0:
        raise ValueError("Local search steps must be nonnegative")
    if args.shift_half_width < 0:
        raise ValueError("--shift_half_width must be nonnegative")
    if not (0.0 < float(args.posterior_mass) <= 1.0) or args.max_rot_keep < 1:
        raise ValueError("--posterior_mass must be in (0, 1] and --max_rot_keep >= 1")

    micelle_band_cfg = parse_band_pair(args.micelle_band)
    use_whitening = bool(args.whitening) if args.whitening is not None else (active_mode == "refine")
    user_mask_native = load_user_mask(args.in_mask, output_pixel, size) if args.in_mask else None
    use_ref_mask = bool(active_mode == "refine" and (user_mask_native is not None or args.solvent_mask == "auto"))
    use_wiener = bool(args.wiener_filter) if args.wiener_filter is not None else False
    if active_mode != "refine":
        use_wiener = False

    def _pad_mask(mask_native: np.ndarray) -> np.ndarray:
        if padded == size:
            return mask_native
        margin = (padded - size) // 2
        return np.pad(mask_native, ((margin, margin),) * 3, mode="constant", constant_values=0.0)

    def _apply_ref_conditioning(ref_c64: torch.Tensor, mask_native: np.ndarray | None, wiener_w: np.ndarray | None):
        if mask_native is None and wiener_w is None:
            return ref_c64
        mask_p = _pad_mask(mask_native) if mask_native is not None else None
        wiener_p = None
        if wiener_w is not None:
            if len(wiener_w) == padded // 2 + 1:
                wiener_p = wiener_w
            else:
                src_x = np.linspace(0.0, 1.0, len(wiener_w))
                dst_x = np.linspace(0.0, 1.0, padded // 2 + 1)
                wiener_p = np.interp(dst_x, src_x, wiener_w).astype(np.float32)
        return apply_mask_and_wiener(ref_c64, mask_p, wiener_p)

    halves: list[np.ndarray] = []
    micelle_diags: list[dict | None] = [None, None]
    micelle_active_halves: list[bool] = [False, False]
    wiener_history: list[dict] = []

    device_context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    pool_context = DevicePool(devices) if len(devices) > 1 else nullcontext()
    with device_context, torch.no_grad(), pool_context as pool:
        if pool is not None:
            device = pool.leader
        wide = fp64_device(device)
        group_f64 = torch.as_tensor(symmetry, dtype=torch.float64, device=wide)
        cubic_collapse = len(group_f64) > 1 and is_exact_cubic_lattice_group(group_f64)

        def make_batches(half_id: int):
            def _batches(shard_index=0, worker_device=device):
                return particles.batches(
                    half_id,
                    args.batch_size,
                    worker_device,
                    bool(args.invert_contrast),
                    abort,
                    shard_index=shard_index,
                    num_shards=len(pool) if pool is not None else 1,
                )

            return _batches

        def accumulate_for_half(half_id: int):
            batches = make_batches(half_id)
            if pool is None:
                return accumulate_half(batches, padded, output_pixel, symmetry, device)

            def worker(rank, worker_device):
                return accumulate_half(
                    partial(batches, rank, worker_device),
                    padded,
                    output_pixel,
                    symmetry,
                    worker_device,
                    concurrent=True,
                )

            parts = pool.map(worker)
            num_acc, den_acc = parts[0]
            for other_num, other_den in parts[1:]:
                num_acc.add_(other_num.to(device))
                den_acc.add_(other_den.to(device))
            return num_acc, den_acc

        def estimate_inv_nu_for_half(half_id: int, ref_vol: torch.Tensor, resolution: float) -> torch.Tensor | None:
            if not use_whitening:
                return None
            batches = make_batches(half_id)
            if pool is None:
                n_sh, d_sh = estimate_half_shell_noise_variance_parts(
                    batches, ref_vol, output_pixel, size, resolution, device
                )
            else:
                if ref_vol.is_cuda:
                    torch.cuda.synchronize(ref_vol.device)

                def noise_worker(rank, worker_device):
                    return estimate_half_shell_noise_variance_parts(
                        partial(batches, rank, worker_device),
                        ref_vol.to(worker_device),
                        output_pixel,
                        size,
                        resolution,
                        worker_device,
                        concurrent=True,
                    )

                parts = pool.map(noise_worker)
                n_sh, d_sh = parts[0]
                for other_n, other_d in parts[1:]:
                    n_sh.add_(other_n.to(device))
                    d_sh.add_(other_d.to(device))
            return finalize_shell_noise_variance(n_sh, d_sh).to(device)

        def run_one_refine_step(half_id: int, ref_vol: torch.Tensor, stage: int, resolution: float):
            batches = make_batches(half_id)
            inv_nu = estimate_inv_nu_for_half(half_id, ref_vol, resolution)
            m_band = micelle_band_cfg if micelle_active_halves[half_id - 1] else None
            use_soft = args.posterior_mode == "soft"
            options = (
                output_pixel,
                resolution,
                args.angle_step / (2 ** stage),
                args.shift_step / (2 ** stage),
                bool(args.defocus_polish),
            )
            kwargs = dict(
                inv_nu_shells=inv_nu,
                posterior_mode=args.posterior_mode,
                posterior_mass=float(args.posterior_mass),
                max_rot_keep=int(args.max_rot_keep),
                shift_half_width=int(args.shift_half_width),
                defocus_range=float(args.defocus_range),
                defocus_step=float(args.defocus_step),
                defocus_method=args.defocus_method,
                cone_rescore=bool(args.cone_rescore),
                micelle_band=m_band,
                symmetry=symmetry,
                size=size,
                mstep_method=args.mstep_method,
                accumulate_soft=use_soft,
            )
            if pool is None:
                num_s, den_s = refine_stage(batches, particles, ref_vol, *options, **kwargs)
            else:
                if ref_vol.is_cuda:
                    torch.cuda.synchronize(ref_vol.device)

                def refine_worker(rank, worker_device):
                    w_kwargs = dict(kwargs)
                    if inv_nu is not None:
                        w_kwargs["inv_nu_shells"] = inv_nu.to(worker_device)
                    return refine_stage(
                        partial(batches, rank, worker_device),
                        particles,
                        ref_vol.to(worker_device),
                        *options,
                        concurrent=True,
                        **w_kwargs,
                    )

                parts = pool.map(refine_worker)
                if use_soft:
                    num_s, den_s = parts[0]
                    for other_n, other_d in parts[1:]:
                        num_s.add_(other_n.to(device))
                        den_s.add_(other_d.to(device))
                else:
                    num_s, den_s = None, None

            if use_soft:
                if cubic_collapse:
                    num_s, den_s = symmetrize_halfspace_cubic_exact(num_s, den_s, group_f64, average=True)
                return num_s, den_s
            return accumulate_for_half(half_id)

        def resolve_micelle_for_half(half_id: int) -> None:
            if active_mode != "refine":
                return
            if args.micelle == "on":
                micelle_active_halves[half_id - 1] = True
            elif args.micelle == "auto":
                diag = _diagnose_half_micelle(
                    lambda: particles.batches(half_id, args.batch_size, device, bool(args.invert_contrast), abort)
                )
                micelle_diags[half_id - 1] = diag
                micelle_active_halves[half_id - 1] = bool(diag.get("micelle_detected", False))

        if active_mode == "refine" and use_wiener:
            # Gold-Standard synchronized stages: halves share ONLY the 1D radial FSC_true(r) Wiener curve.
            nums, dens, refs = [], [], []
            for half in (1, 2):
                resolve_micelle_for_half(half)
                print(f"Reconstructing half {half}", flush=True)
                n_h, d_h = accumulate_for_half(half)
                ref_h = refinement_reference(n_h, d_h).to(device)
                if args.in_3dref:
                    ref_h = add_initial_reference(ref_h, args.in_3dref, output_pixel, size, lowpass_A=args.init_lowpass)
                nums.append(n_h)
                dens.append(d_h)
                refs.append(ref_h)

            wiener_shells = None
            for stage, resolution in enumerate(schedule):
                for iteration in range(args.iterations):
                    half_reals = []
                    for idx, half in enumerate((1, 2)):
                        print(f"Half {half}, stage {stage + 1}, iteration {iteration + 1}", flush=True)
                        ref_in = refs[idx]
                        if use_ref_mask or wiener_shells is not None:
                            if user_mask_native is not None:
                                mask_h = user_mask_native
                            elif use_ref_mask:
                                ref_real = unfiltered_real_map(ref_in, size)
                                mask_h, _ = build_half_solvent_mask(ref_real, output_pixel)
                            else:
                                mask_h = None
                            ref_in = _apply_ref_conditioning(ref_in, mask_h, wiener_shells)
                        n_h, d_h = run_one_refine_step(half, ref_in, stage, resolution)
                        nums[idx], dens[idx] = n_h, d_h
                        refs[idx] = refinement_reference(n_h, d_h).to(device)
                        half_reals.append(unfiltered_real_map(divide_accumulators(n_h, d_h, 0.0), size))

                    if user_mask_native is not None:
                        m1 = m2 = user_mask_native
                    else:
                        m1, _ = build_half_solvent_mask(half_reals[0], output_pixel)
                        m2, _ = build_half_solvent_mask(half_reals[1], output_pixel)
                    wiener_shells, w_stats = compute_gold_standard_wiener_filter(
                        half_reals[0], half_reals[1], m1, m2, output_pixel
                    )
                    wiener_history.append({"stage": stage + 1, "iteration": iteration + 1, **w_stats})

            for idx, half in enumerate((1, 2)):
                spectrum = divide_accumulators(nums[idx], dens[idx], 0.0)
                real_map = unfiltered_real_map(spectrum, size)
                halves.append(real_map)
                write_mrc(output / f"run_half{half}_class001_unfil.mrc", real_map, output_pixel)
            del nums, dens, refs
        else:
            # Strictly isolated per-half execution (zero coupling, bitwise half isolation).
            for half in (1, 2):
                resolve_micelle_for_half(half)
                print(f"Reconstructing half {half}", flush=True)
                numerator, denominator = accumulate_for_half(half)
                if active_mode == "refine":
                    reference = refinement_reference(numerator, denominator).to(device)
                    if args.in_3dref:
                        reference = add_initial_reference(
                            reference, args.in_3dref, output_pixel, size, lowpass_A=args.init_lowpass
                        )
                    for stage, resolution in enumerate(schedule):
                        for iteration in range(args.iterations):
                            print(f"Half {half}, stage {stage + 1}, iteration {iteration + 1}", flush=True)
                            ref_in = reference
                            if use_ref_mask:
                                if user_mask_native is not None:
                                    mask_h = user_mask_native
                                else:
                                    ref_real = unfiltered_real_map(ref_in, size)
                                    mask_h, _ = build_half_solvent_mask(ref_real, output_pixel)
                                ref_in = _apply_ref_conditioning(ref_in, mask_h, None)
                            numerator, denominator = run_one_refine_step(half, ref_in, stage, resolution)
                            reference = refinement_reference(numerator, denominator).to(device)
                    del reference

                spectrum = divide_accumulators(numerator, denominator, 0.0)
                real_map = unfiltered_real_map(spectrum, size)
                halves.append(real_map)
                write_mrc(output / f"run_half{half}_class001_unfil.mrc", real_map, output_pixel)
                del numerator, denominator, spectrum

    use_post_mask = bool(user_mask_native is not None or args.solvent_mask == "auto")
    merged, summary, used_mask = postprocess_half_maps(
        *halves,
        output_pixel,
        mask=user_mask_native,
        auto_mask=(args.solvent_mask == "auto" and user_mask_native is None),
        return_mask=True,
    )
    if used_mask is not None:
        write_mrc(output / "mask.mrc", used_mask, output_pixel)

    sym_report = None
    if getattr(args, "detect_sym", 0):
        f1_t = torch.from_numpy(np.fft.rfftn(np.fft.ifftshift(halves[0]))).to(torch.complex64)
        f2_t = torch.from_numpy(np.fft.rfftn(np.fft.ifftshift(halves[1]))).to(torch.complex64)
        zg, yg, xg = np.meshgrid(
            np.arange(-size // 2, size // 2),
            np.arange(-size // 2, size // 2),
            np.arange(1, size // 2),
            indexing="ij",
        )
        rad_sym = np.sqrt(xg * xg + yg * yg + zg * zg)
        train_max = size / 6.0
        valid_max = min(size / 3.0, size / 2.0 - 2.0)
        n_train = int(np.count_nonzero((rad_sym >= 2.0) & (rad_sym <= train_max)))
        n_valid = int(np.count_nonzero((rad_sym >= train_max + 2.0) & (rad_sym <= valid_max)))
        avail_modes = min(n_train, n_valid)
        if avail_modes < 16:
            sym_report = {
                "skipped": True,
                "reason": "box_too_small_for_cross_half_symmetry_detection",
                "box_size": size,
                "available_modes": avail_modes,
            }
        else:
            n_pts = min(512, avail_modes)
            sym_report = _json_safe(detect_point_group_cross_half(f1_t, f2_t, n_points=n_pts))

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
    if active_mode == "refine":
        summary.update(
            {
                "posterior_mode": args.posterior_mode,
                "whitening": use_whitening,
                "micelle_mode": args.micelle,
                "micelle_band_A": list(micelle_band_cfg),
                "micelle_active_halves": micelle_active_halves,
                "micelle_diag_halves": micelle_diags if args.micelle == "auto" else None,
                "defocus_polish": bool(args.defocus_polish),
                "defocus_method": args.defocus_method,
                "cone_rescore": bool(args.cone_rescore),
                "mstep_method": args.mstep_method,
                "gold_standard_wiener_active": use_wiener,
                "gold_standard_wiener_history": wiener_history if wiener_history else None,
            }
        )
    if sym_report is not None:
        summary["detected_symmetry"] = sym_report
    if extra_summary:
        summary.update(extra_summary)

    write_mrc(output / "run_class001.mrc", merged, output_pixel)
    write_star(output / "run_data.star", particles.updated_blocks())
    atomic_text(output / "fsc_summary.json", json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n")
    write_output_nodes(output, include_halfmaps=True, include_mask=(used_mask is not None))
    return summary


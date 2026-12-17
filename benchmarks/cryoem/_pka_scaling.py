"""Scaling sweep, tiled/sampled Cartesian baselines, prepared Polar measurement, and VRAM residency tables."""
from __future__ import annotations

import gc
import math
import statistics
import sys
import time

import numpy as np
import torch

from triton_cryoem.ab_initio import evaluate_ctf, fourier_coordinates
from triton_cryoem.distributed import PoseShardSummary, merge_pose_shard_topk_lse
from triton_cryoem.polar_ring_fft import PolarRingScorer

APIX = 1.06


def _bench():
    return sys.modules["benchmarks.cryoem.benchmark_polar_pka_synthetic"]


def sync():
    return _bench().sync()


def timed(fn, repeats=11, warmup=1):
    return _bench().timed(fn, repeats=repeats, warmup=warmup)


def density(*args, **kwargs):
    return _bench().density(*args, **kwargs)


def PolarRingGrid(*args, **kwargs):
    return _bench().PolarRingGrid(*args, **kwargs)


def observations(*args, **kwargs):
    return _bench().observations(*args, **kwargs)


def gather_bank(*args, **kwargs):
    return _bench().gather_bank(*args, **kwargs)


def CartesianGemm(*args, **kwargs):
    return _bench().CartesianGemm(*args, **kwargs)


def matrix_dtypes(*args, **kwargs):
    return _bench().matrix_dtypes(*args, **kwargs)


SCALE_POINTS = [(n, v, 3) for n in (256, 1000) for v in (256, 1024, 4096, 16384)]
SCALE_METHODS = ("cartesian_a128_fp16", "polar_a256_fp16", "polar_a256_fp32")
MEASUREMENT_REVISION = "fp32-flash-reduction-sampled-tiles-v3"


def tensor_storage_bytes(value):
    """Count unique persistent tensor storage, including cached packing tuples."""
    seen = set()
    def visit(obj):
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            key = (str(obj.device), storage.data_ptr())
            if key not in seen:
                seen.add(key)
                return storage.nbytes()
        elif isinstance(obj, dict):
            return sum(visit(item) for item in obj.values())
        elif isinstance(obj, (tuple, list)):
            return sum(visit(item) for item in obj)
        return 0
    return visit(value)


def scorer_storage(scorer):
    bank = {name: value for name, value in vars(scorer).items()
            if name in ("_g", "_h", "_h_even", "_gr", "_gi", "_cross_bank", "_energy_bank")}
    return {"harmonic_bank_bytes": tensor_storage_bytes(bank),
            "scorer_tensor_storage_bytes": tensor_storage_bytes({**vars(scorer), "grid": vars(scorer.grid)}),
            "cross_harmonic_source_bytes": tensor_storage_bytes(vars(scorer).get("_g")),
            "energy_harmonic_source_bytes": tensor_storage_bytes(vars(scorer).get("_h_even", vars(scorer).get("_h"))),
            "packed_harmonic_operand_bytes": tensor_storage_bytes(
                (vars(scorer).get("_cross_bank"), vars(scorer).get("_energy_bank")))}


def structural_residency(box=256, radius=108, rings=108, bandlimit=63, angles=256):
    modes = len(fourier_coordinates(box, radius))
    result = []
    for views in (256, 1024, 4096, 16384):
        row = {"views": views, "cartesian_modes": modes,
            "cartesian_a128_complex_fp16_bytes": views*128*modes*4,
            "cartesian_a256_complex_fp16_bytes": views*256*modes*4,
            "cartesian_a128_complex64_bytes": views*128*modes*8,
            "cartesian_a256_complex64_bytes": views*256*modes*8,
            "cartesian_a128_packed_cross_energy_fp16_bytes": views*128*modes*6,
            "cartesian_a128_packed_cross_energy_fp32_bytes": views*128*modes*12,
            "cartesian_a256_packed_cross_energy_fp16_bytes": views*256*modes*6,
            "cartesian_a256_packed_cross_energy_fp32_bytes": views*256*modes*12,
            "polar_active_cross_complex_fp16_bytes": views*rings*(bandlimit+1)*4,
            "polar_active_cross_complex_fp32_bytes": views*rings*(bandlimit+1)*8,
            "polar_active_energy_complex_fp32_bytes": views*rings*(min(2*bandlimit, angles//2)+1)*8,
            "polar_cross_energy_realified_fp16_bytes": views*rings*(4*(bandlimit+1)+2*(2*bandlimit+1))*2,
            "polar_cross_energy_realified_fp32_bytes": views*rings*(4*(bandlimit+1)+2*(2*bandlimit+1))*4}
        result.append(row)
    return {"box": box, "radius": radius, "n_rings": rings, "bandlimit": bandlimit, "rows": result,
        "units": "Bytes, decimal GB=1e9; no allocator/FFT/workspace included.",
        "definitions": "Cartesian complex FP16 slice-equivalent storage is 4 bytes per mode (two FP16 components); the actual complex64 gather uses 8 bytes. Packed scoring templates contain real/imaginary cross operands plus energy, requiring 6/12 bytes per mode in FP16/FP32, 50% above raw slice equivalents, before scaling metadata or particle operands. Polar parity-compressed cross modes count H_cross=L+1 complex harmonics; energy uses H_energy=min(2L,A/2)+1. Cross-only estimates exclude energy/source/packed duplicates and must not be presented as total scorer residency. Measured unique storage and allocator peaks are reported separately."}


def remap_tile_summary(part, *, views_offset, tile_poses, full_poses):
    index = part.top_indices
    return PoseShardSummary(part.top_scores, (index//tile_poses)*full_poses+index%tile_poses+views_offset, part.lse)


def cartesian_tiled_measurement(volume, data, rotations, dtype, args):
    """Each actual tile is scored; pure time excludes gather/packing but includes global merge."""
    if getattr(args, "single_pass_cartesian", False):
        return cartesian_segmented_measurement(volume, data, rotations, dtype, args)
    views, angles = rotations.shape[:2]
    full_poses = views*angles
    tile_views = min(args.cartesian_view_tile, views)
    pure_samples = [0.]*args.repeats
    merged = [None]*args.repeats
    gather_ms, pack_ms = 0., 0.
    backend = None
    measured_operand_bytes = 0
    allocation_before = torch.cuda.memory_allocated() if volume.is_cuda else None
    if volume.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    for lo in range(0, views, tile_views):
        bank_rot = rotations[lo:lo+tile_views].flatten(0, 1)
        sync(); start = time.perf_counter()
        slices = gather_bank(volume, bank_rot, data["coords"], args.rotation_chunk)
        sync(); gather_ms += (time.perf_counter()-start)*1000
        start = time.perf_counter()
        model = CartesianGemm(slices, data, dtype, max(args.rotation_chunk, 1024))
        sync(); pack_ms += (time.perf_counter()-start)*1000
        measured_operand_bytes = max(measured_operand_bytes, tensor_storage_bytes(vars(model)))
        del slices
        backend = model.backend
        warm = remap_tile_summary(model.score(), views_offset=lo*angles,
                                  tile_poses=len(bank_rot), full_poses=full_poses)
        # Warm ID remapping and the global merge as well as GEMM/Top-K/LSE.
        # The synthetic partner is only for compilation; measured shards remain disjoint.
        warmed_merge = merge_pose_shard_topk_lse(warm, warm, 16)
        sync()
        del warm, warmed_merge
        for rep in range(args.repeats):
            sync(); start = time.perf_counter()
            part = remap_tile_summary(model.score(), views_offset=lo*angles,
                                      tile_poses=len(bank_rot), full_poses=full_poses)
            merged[rep] = part if merged[rep] is None else merge_pose_shard_topk_lse(merged[rep], part, 16)
            sync(); pure_samples[rep] += (time.perf_counter()-start)*1000
        del model
    pure = {"median_ms": statistics.median(pure_samples), "samples_ms": pure_samples,
            "min_ms": min(pure_samples), "max_ms": max(pure_samples),
            "measurement": "Sum of synchronized measured scoring+global-merge intervals over every actual view tile; gather and packing excluded."}
    peak = torch.cuda.max_memory_allocated() if volume.is_cuda else None
    def end_to_end():
        result = None
        for lo in range(0, views, tile_views):
            bank_rot = rotations[lo:lo+tile_views].flatten(0, 1)
            slices = gather_bank(volume, bank_rot, data["coords"], args.rotation_chunk)
            model = CartesianGemm(slices, data, dtype, max(args.rotation_chunk, 1024))
            part = remap_tile_summary(model.score(), views_offset=lo*angles,
                                      tile_poses=len(bank_rot), full_poses=full_poses)
            result = part if result is None else merge_pose_shard_topk_lse(result, part, 16)
            del slices, model
        return result
    total = timed(end_to_end, args.repeats, warmup=0)
    return {"scoring_online": pure, "end_to_end": total, "view_tile": tile_views,
        "tile_count": math.ceil(views/tile_views), "backend": backend,
        "reference_gather_ms": gather_ms, "operand_preparation_ms": pack_ms,
        "peak_allocated_bytes": peak, "allocated_bytes_before_measurement": allocation_before,
        "measured_cached_tile_operand_bytes": measured_operand_bytes,
        "full_raw_slice_bank_bytes": full_poses*len(data["coords"])*volume.element_size(),
        "all_views_measured": True,
        "single_pass_cartesian": False,
        "end_to_end_includes_mandatory_reslicing": True}, merged[0]


def cartesian_segmented_measurement(volume, data, rotations, dtype, args):
    """Measure cached scoring segments inside each actual complete re-slicing pass."""
    views, angles = rotations.shape[:2]
    full_poses = views*angles
    tile_views = min(args.cartesian_view_tile, views)
    tile_count = math.ceil(views/tile_views)
    warm_tiles = [(0, tile_views)]
    if views > tile_views and views % tile_views:
        warm_tiles.append((views-views % tile_views, views % tile_views))
    for lo, count in warm_tiles:
        bank_rot = rotations[lo:lo+count].flatten(0, 1)
        slices = gather_bank(volume, bank_rot, data["coords"], args.rotation_chunk)
        model = CartesianGemm(slices, data, dtype, max(args.rotation_chunk, 1024))
        warm = remap_tile_summary(model.score(), views_offset=lo*angles,
                                  tile_poses=len(bank_rot), full_poses=full_poses)
        warmed_merge = merge_pose_shard_topk_lse(warm, warm, 16)
        sync()
        del warm, warmed_merge, model, slices
    allocation_before = torch.cuda.memory_allocated() if volume.is_cuda else None
    if volume.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    pure_samples, total_samples, gather_samples, pack_samples = [], [], [], []
    first_summary = None
    backend, measured_operand_bytes = None, 0
    for rep in range(args.repeats):
        pure_ms, gather_ms, pack_ms = 0., 0., 0.
        merged = None
        sync(); pass_start = time.perf_counter()
        for lo in range(0, views, tile_views):
            bank_rot = rotations[lo:lo+tile_views].flatten(0, 1)
            start = time.perf_counter()
            slices = gather_bank(volume, bank_rot, data["coords"], args.rotation_chunk)
            sync(); gather_ms += (time.perf_counter()-start)*1000
            start = time.perf_counter()
            model = CartesianGemm(slices, data, dtype, max(args.rotation_chunk, 1024))
            sync(); pack_ms += (time.perf_counter()-start)*1000
            measured_operand_bytes = max(measured_operand_bytes, tensor_storage_bytes(vars(model)))
            backend = model.backend
            del slices
            sync(); start = time.perf_counter()
            part = remap_tile_summary(model.score(), views_offset=lo*angles,
                                      tile_poses=len(bank_rot), full_poses=full_poses)
            merged = part if merged is None else merge_pose_shard_topk_lse(merged, part, 16)
            sync(); pure_ms += (time.perf_counter()-start)*1000
            del part, model
        sync(); total_samples.append((time.perf_counter()-pass_start)*1000)
        pure_samples.append(pure_ms)
        gather_samples.append(gather_ms)
        pack_samples.append(pack_ms)
        if rep == 0:
            first_summary = merged
        del merged
    def stats(samples, measurement):
        return {"median_ms": statistics.median(samples), "samples_ms": samples,
                "min_ms": min(samples), "max_ms": max(samples), "measurement": measurement}
    return {"scoring_online": stats(pure_samples,
                "Same-pass segmented timing: sum of synchronized cached-tile scoring, global-ID remapping and merge intervals inside each measured full re-slicing pass; gather/packing excluded."),
        "end_to_end": stats(total_samples,
                "Actual synchronized full pass over every view tile, including mandatory 3D re-slicing, packing, scoring, global-ID remapping and merge, plus segmentation/synchronization overhead. Not a sum or extrapolation of component timings."),
        "timing_phases": {"scoring_online": "same-pass segmented synchronized scoring/remap/merge intervals after representative full-path warmup",
                          "end_to_end": "same-pass segmented actual full re-slicing pass; includes all gather/pack/scoring/merge and measurement synchronization overhead"},
        "single_pass_cartesian": True, "warmup_tile_count": len(warm_tiles),
        "warmup_in_timed_pass": False, "view_tile": tile_views, "tile_count": tile_count,
        "measured_gather_calls": args.repeats*tile_count,
        "measured_scoring_calls": args.repeats*tile_count, "backend": backend,
        "reference_gather_ms": statistics.median(gather_samples),
        "reference_gather_samples_ms": gather_samples,
        "operand_preparation_ms": statistics.median(pack_samples),
        "operand_preparation_samples_ms": pack_samples,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if volume.is_cuda else None,
        "allocated_bytes_before_measurement": allocation_before,
        "measured_cached_tile_operand_bytes": measured_operand_bytes,
        "full_raw_slice_bank_bytes": full_poses*len(data["coords"])*volume.element_size(),
        "all_views_measured": True, "end_to_end_includes_mandatory_reslicing": True}, first_summary


def _retained_scale_rows(existing, args):
    rows = list((existing or {}).get("rows", []))
    if getattr(args, "refresh_polar", False):
        selected = getattr(args, "scale_method", None)
        rows = [row for row in rows if not (row["method"].startswith("polar_")
                and (selected is None or row["method"] == selected))]
    return rows


def sampled_cartesian_measurement(volume, data, rotations, dtype, args):
    """Bounded complete-tile measurements; large banks are never materialized."""
    views, angles = rotations.shape[:2]
    tile_views = min(args.cartesian_view_tile, views)
    tile_count = math.ceil(views/tile_views)
    cuda = volume.is_cuda
    elapsed_start = time.perf_counter()
    merged, backend = None, None
    def tile(lo, merge=False):
        nonlocal merged, backend
        bank_rot = rotations[lo:lo+tile_views].flatten(0, 1)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if cuda else []
        stamps = []
        def mark(index):
            if cuda:
                events[index].record()
            else:
                stamps.append(time.perf_counter())
        mark(0)
        slices = gather_bank(volume, bank_rot, data["coords"], args.rotation_chunk)
        mark(1)
        model = CartesianGemm(slices, data, dtype, max(args.rotation_chunk, 1024))
        mark(2)
        part = remap_tile_summary(model.score(), views_offset=lo*angles,
                                  tile_poses=len(bank_rot), full_poses=views*angles)
        if merge:
            merged = part if merged is None else merge_pose_shard_topk_lse(merged, part, 16)
        else:
            # Also warm the final summary operator outside measured passes.
            merge_pose_shard_topk_lse(part, part, 16)
        mark(3)
        sync()
        backend = model.backend
        values = ([events[i].elapsed_time(events[i+1]) for i in range(3)] if cuda else
                  [(stamps[i+1]-stamps[i])*1000 for i in range(3)])
        return values
    # Two complete tiles, including gather, pack, GEMM and Top16/LSE, untimed.
    for index in range(2):
        tile(min(index, tile_count-1)*tile_views)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    samples = []
    full_pass = views <= 256
    for index in range(tile_count):
        if not full_pass and len(samples) >= min(6, tile_count):
            break
        samples.append(tile(index*tile_views, merge=True))
        if full_pass and sum(samples[-1])*tile_count > 10000:
            full_pass = False
        # Always check the wall clock after every complete measured tile.
        if time.perf_counter()-elapsed_start >= 8.0:
            break
    count = len(samples)
    actual_full = count == tile_count
    totals = [sum(row) for row in samples]
    pure = [row[2] for row in samples]
    def estimate(values, label):
        total = sum(values) if actual_full else statistics.median(values)*tile_count
        return {"median_ms": total, "estimated_total_ms": total,
                "samples_ms": values, "tile_median_ms": statistics.median(values),
                "measurement": label, "clock": "torch.cuda.Event" if cuda else "perf_counter"}
    required = views*angles*len(data["coords"])*3*torch.empty((), dtype=dtype).element_size()/1e9
    mode = "full" if actual_full else f"sampled ({count}/{tile_count} tiles)"
    return {"scoring_online": estimate(pure, "Complete-tile GEMM/Top16/LSE and summary merge; sampled median times K when incomplete."),
        "pure_scoring_prepared": estimate(pure, "Prepared tile scoring; sampled median times K when incomplete."),
        "end_to_end": estimate(totals, "Complete tile 3D slice gather + operand packing + scoring/reduction; sampled median times K when incomplete."),
        "measurement_mode": mode, "view_tile": tile_views, "tile_count": tile_count,
        "k_measured": count, "k_sample_limit": min(6, tile_count), "warmup_tile_count": 2,
        "warmup_in_timed_pass": False, "all_views_measured": actual_full,
        "end_to_end_includes_mandatory_reslicing": True,
        "reference_gather_ms": statistics.median(row[0] for row in samples)*tile_count,
        "operand_preparation_ms": statistics.median(row[1] for row in samples)*tile_count,
        "tile_stage_samples_ms": samples, "point_wall_seconds": time.perf_counter()-elapsed_start,
        "time_cap_seconds": 8., "required_full_bank_gb": required,
        "raw_complex_fp16_full_bank_gb": views*angles*len(data["coords"])*4/1e9,
        "unchunked_status": "VRAM_OVERFLOW" if required > 12. else "WITHIN_12GB",
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "backend": backend, "accuracy_scope": "full bank" if actual_full else "sampled tiles only"}, merged


def scaling_fits(points):
    """OLS with intercept, retaining negative/noisy slopes without fake throughput."""
    fits = []
    for method in SCALE_METHODS:
        for metric in ("pure_scoring_prepared", "end_to_end"):
            rows = [(point, next((row for row in point["rows"] if row["method"] == method), None))
                    for point in points]
            rows = [(point, row) for point, row in rows if row and metric in row]
            if len(rows) < 2:
                continue
            x = np.array([point["N"]*point["V"] for point, row in rows], dtype=float)
            y = np.array([row[metric]["median_ms"] for point, row in rows], dtype=float)
            a, b = np.linalg.lstsq(np.column_stack((np.ones_like(x), x)), y, rcond=None)[0]
            residual = y-(a+b*x)
            angles = 256 if method.startswith("polar_") else 128
            fits.append({"method": method, "metric": metric, "points": len(rows),
                "fixed_overhead_ms": float(a), "slope_ns_per_particle_view": float(b*1e6),
                "asymptotic_mpose_particles_per_second": float(3*angles/(b*1000)) if b > 0 else None,
                "asymptotic_mview_particles_per_second": float(1/(b*1000)) if b > 0 else None,
                "r_squared": float(1-(residual@residual)/((y-y.mean())@(y-y.mean()))) if np.ptp(y) else None,
                "fit": "T_ms = a_ms + b_ms_per_particle_view * (N*V)",
                "contains_sampled_estimates": any(row.get("measurement_mode", "").startswith("sampled") for _, row in rows)})
    return fits


def prepared_polar_measurement(scorer, options, repeats, strict_summary, *, profile=False, lse_ablation=False):
    """Additional matched-operand metric; retain strict API timings independently."""
    prepare_options = {key: value for key, value in options.items() if key != "topk"}
    preparation = timed(lambda: scorer.prepare_observations(None, **prepare_options), repeats)
    preparation["measurement"] = "Warmed weighted/shifted particle-harmonic FFT and operand preparation from already-resampled particle rings and CTF; measured directly, not subtracted from another timing."
    cuda = options["particle_rings"].is_cuda
    before = torch.cuda.memory_allocated() if cuda else None
    prepared = scorer.prepare_observations(None, **prepare_options)
    sync()
    allocated_increment = torch.cuda.memory_allocated()-before if cuda else None
    prepared_bytes = (int(prepared.retained_bytes) if hasattr(prepared, "retained_bytes") else
        tensor_storage_bytes(prepared if isinstance(prepared, dict) else vars(prepared)))
    def score():
        return scorer.score_online_lse(None, prepared_observations=prepared, topk=options["topk"])
    warm = score()
    sync()
    del warm
    baseline = torch.cuda.memory_allocated() if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    pure = timed(score, repeats, warmup=0)
    pure["measurement"] = "Matched prepared-operand scoring: cached particle harmonics and static template banks; radial contractions, angular synthesis, energy correction, FP32 LSE and Top16/global merge. Dynamic input preparation excluded and reported separately."
    extra = {"profile_stages": True} if profile else {}
    actual, diagnostic = scorer.score_online_lse(None, prepared_observations=prepared,
        topk=options["topk"], return_diagnostics=True, **extra)
    peak = torch.cuda.max_memory_allocated() if cuda else None
    agreement = {"top16_indices_equal": bool(torch.equal(actual.top_indices, strict_summary.top_indices)),
        "top16_scores_max_absolute_difference": float((actual.top_scores-strict_summary.top_scores).abs().max()),
        "lse_max_absolute_difference": float((actual.lse-strict_summary.lse).abs().max())}
    torch.testing.assert_close(actual.top_indices, strict_summary.top_indices, rtol=0, atol=0)
    torch.testing.assert_close(actual.top_scores, strict_summary.top_scores, rtol=3e-6, atol=2e-5)
    torch.testing.assert_close(actual.lse, strict_summary.lse, rtol=3e-6, atol=2e-5)
    result = {"pure_scoring_prepared": pure, "particle_harmonic_preparation_warmed": preparation,
        "prepared_observation_storage_bytes": prepared_bytes,
        "prepared_observation_allocated_increment_bytes": allocated_increment,
        "prepared_scoring_baseline_allocated_bytes": baseline,
        "prepared_scoring_peak_allocated_bytes": peak,
        "prepared_scoring_workspace_increment_bytes": peak-baseline if cuda else None,
        "prepared_online_diagnostics": diagnostic,
        "prepared_vs_strict_summary": agreement}
    if profile:
        stages = diagnostic.get("stage_timings_ms", diagnostic.get("stage_timings", diagnostic))
        result["stage_breakdown_ms"] = {key: float(stages[key]) for key in (
            "energy_and_radial_gemm_ms", "dft_stage1_ms", "flash_reduce_stage2_ms")}
        result["stage_breakdown_ms"]["particle_harmonic_prep_ms"] = preparation["median_ms"]
        result["stage_breakdown_measurement"] = "CUDA-event intervals on a separate warmed profiling pass; particle preparation is independent of V."
    if lse_ablation:
        lse = timed(lambda: scorer.score_online_lse(None, prepared_observations=prepared,
            topk=options["topk"], lse_only=True), repeats)
        result["lse_only_no_topk_ms"] = lse["median_ms"]
        result["lse_only_no_topk_timing"] = lse
        result["topk_overhead_ms"] = pure["median_ms"]-lse["median_ms"]
    return result


def _scaling_inputs(xyz, electrons, args, n, q):
    """One reference/grid and one current-N particle batch per sweep.

    Synthetic observations always use the same 256 source frames. Changing
    the scored V bank therefore changes only the scoring workload, not the
    particles, their CTFs, their noise or their translation candidates.
    """
    cache = getattr(args, "_scale_input_cache", None)
    if cache is None:
        volume = density(xyz, electrons, 256, args.device, torch.float32)
        grid = PolarRingGrid(256, bandlimit=63, n_phi=256, n_rings=108,
                             radius=108, device=args.device)
        cache = {"volume": volume, "grid": grid,
                 "source_frames": grid.fibonacci_frames(256), "batch_key": None}
        args._scale_input_cache = cache
    batch_key = (n, q, args.seed+1)
    if cache["batch_key"] != batch_key:
        # Release the previous particle cohort before allocating the next one.
        cache.pop("data", None)
        cache["data"] = observations(cache["volume"], cache["grid"], cache["source_frames"],
                                     n, q, .01, args.seed+1)
        cache["batch_key"] = batch_key
    return cache["volume"], cache["grid"], cache["data"]


def scale_point(xyz, electrons, args, n, v, q, *, existing=None, checkpoint=None):
    d, radius, a, nr = 256, 108, 256, 108
    print(f"Scale N={n}, V={v}, Q={q}", flush=True)
    volume, grid, data = _scaling_inputs(xyz, electrons, args, n, q)
    frames = grid.fibonacci_frames(v)
    rotations = grid.rotations(frames)
    rows = _retained_scale_rows(existing, args)
    result = {"N": n, "V": v, "Q": q, "D": d, "R": radius, "n_rings": nr, "A": a, "L": 63,
              "pixel_size_A": APIX, "rows": rows, "equal_accuracy_comparisons": [],
              "scale_input_sampling_views": 256, "data_reused_across_views": True}
    completed = {row["method"] for row in rows}
    selected = getattr(args, "scale_method", None)
    def save_row(row):
        row["measurement_source_sha256"] = dict(getattr(args, "measurement_source_sha256", {}))
        row["measurement_settings"] = {key: getattr(args, key) for key in
            ("repeats", "seed", "cartesian_view_tile", "rotation_chunk")}
        rows.append(row)
        result["complete"] = set(SCALE_METHODS).issubset({item["method"] for item in rows})
        if checkpoint is not None:
            checkpoint(result)
    method = "cartesian_a128_fp16"
    if method not in completed and (selected is None or selected == method):
        print("  Cartesian A=128 fp16: time-capped complete-tile sampling", flush=True)
        measured, summary = sampled_cartesian_measurement(volume, data, rotations[:, ::2], torch.float16, args)
        save_row({"method": method, "matrix_dtype": "fp16", "angles": 128, **measured})
        del summary
    for name, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        method = f"polar_a256_{name}"
        if method in completed or selected and method != selected:
            continue
        print(f"  Polar A=256 {name}: full resident bank, 11 event samples", flush=True)
        # Reference construction itself gathers/FFTs in fixed 64-view tiles.
        # Warm those operation shapes once, instead of constructing a second
        # full resident bank merely to discard it. Full (N,V) scoring is still
        # warmed separately below before any of its eleven timing samples.
        reference_warmup_views = min(64, v)
        scorer = PolarRingScorer(volume, frames[:reference_warmup_views], grid,
                                 oversample=2, matrix_dtype=dtype)
        sync()
        del scorer
        if volume.is_cuda:
            torch.cuda.reset_peak_memory_stats()
        def build_reference():
            nonlocal scorer
            scorer = PolarRingScorer(volume, frames, grid, oversample=2, matrix_dtype=dtype)
        reference = timed(build_reference, 1, warmup=0)
        reference["warmup_scope"] = (
            f"One untimed {reference_warmup_views}-view preparation tile; the constructor "
            "uses fixed 64-view gather/FFT tiles at every V. The entire requested "
            "resident bank is then constructed once in the measured interval. "
            "Full requested (N,V) scoring receives its own separate untimed warmup.")
        reference["warmup_views"] = reference_warmup_views
        reference["measured_views"] = v
        storage = scorer_storage(scorer)
        rings = scorer.resample_particles(data["images"])
        ctf = evaluate_ctf(data["params"], grid.coords.flatten(0, 1), d).reshape_as(rings.real)
        def prepare_particle_grid():
            return (scorer.resample_particles(data["images"]),
                    evaluate_ctf(data["params"], grid.coords.flatten(0, 1), d))
        particle_resample = timed(prepare_particle_grid, 1, warmup=0)
        options = dict(particle_rings=rings, ctf=ctf, shifts=data["shifts"],
            weights=data["sigma2_fourier"].reciprocal()[:, None, None], topk=16)
        strict, diagnostics = scorer.score_online_lse(None, **options, return_diagnostics=True)
        sync()
        prep_peak = torch.cuda.max_memory_allocated() if volume.is_cuda else None
        prepared = prepared_polar_measurement(scorer, options, 11, strict,
            profile=True, lse_ablation=(n, v, q) == (256, 256, 3))
        prep_ms = prepared["particle_harmonic_preparation_warmed"]["median_ms"]
        def component_sum(extra, description):
            samples = [sample+extra for sample in prepared["pure_scoring_prepared"]["samples_ms"]]
            return {"median_ms": statistics.median(samples), "samples_ms": samples,
                    "min_ms": min(samples), "max_ms": max(samples), "measurement": description,
                    "measurement_mode": "sum of directly measured components"}
        strict_time = component_sum(prep_ms, "Prepared-score samples plus separately measured warmed particle-harmonic preparation; a component sum, not an independent full pass.")
        total = component_sum(reference["median_ms"]+particle_resample["median_ms"]+prep_ms,
            "Full resident 3D template construction + particle resampling/CTF evaluation + harmonic preparation + prepared scoring; sum of directly measured warmed components, not an independently timed full pass.")
        peak = max(prep_peak, prepared["prepared_scoring_peak_allocated_bytes"]) if volume.is_cuda else None
        save_row({"method": method, "matrix_dtype": name, "angles": a,
            "measurement_mode": "full resident (11 CUDA-event repeats)",
            "scoring_online": strict_time, "end_to_end": total,
            "reference_preparation_ms": reference["median_ms"], "reference_preparation_timing": reference,
            "particle_resampling_and_ctf_ms": particle_resample["median_ms"], "online_diagnostics": diagnostics,
            "full_polar_bank_allocated": True, "all_views_measured": True,
            "s2_characteristic_spacing_deg": math.degrees(math.sqrt(4*math.pi/v)),
            "peak_allocated_bytes": peak, "preparation_peak_allocated_bytes": prep_peak,
            "resident_allocated_bytes_after_score": torch.cuda.memory_allocated() if volume.is_cuda else None,
            **storage, **prepared})
        del scorer, rings, ctf, options, strict
    result["complete"] = set(SCALE_METHODS).issubset({row["method"] for row in rows})
    return result


def measure_residency(xyz, electrons, args, *, existing=None, checkpoint=None):
    """Allocate full polar banks; Cartesian uses an explicitly measured view tile."""
    measurements = list(existing or [])
    completed = {(row["views"], row["matrix_dtype"]) for row in measurements}
    volume = density(xyz, electrons, 256, args.device, torch.float32)
    grid = PolarRingGrid(256, bandlimit=63, n_phi=256, n_rings=108, radius=108, device=args.device)
    for views in args.residency_views:
        frames = grid.fibonacci_frames(views)
        for name, dtype in matrix_dtypes(args):
            if (views, name) in completed or args.residency_method and name != args.residency_method:
                continue
            print(f"Residency V={views}, {name}: allocate entire polar harmonic bank", flush=True)
            if volume.is_cuda:
                torch.cuda.empty_cache()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            else:
                before = None
            sync(); start = time.perf_counter()
            scorer = PolarRingScorer(volume, frames, grid, oversample=2, matrix_dtype=dtype)
            sync()
            row = {"views": views, "matrix_dtype": name, **scorer_storage(scorer),
                   "full_polar_bank_allocated": True,
                   "preparation_ms": (time.perf_counter()-start)*1000,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated() if volume.is_cuda else None,
                   "allocated_increment_bytes": torch.cuda.memory_allocated()-before if volume.is_cuda else None,
                   "measurement": "Entire polar bank allocated and synchronized; no theoretical rescaling."}
            del scorer
            tile_views = min(args.cartesian_view_tile, views)
            rotations = grid.rotations(frames[:tile_views])[:, ::2].flatten(0, 1)
            coords = fourier_coordinates(256, 108, device=volume.device)
            slices = gather_bank(volume, rotations, coords, args.rotation_chunk)
            sync()
            row["cartesian_a128_measured_tile_views"] = tile_views
            row["cartesian_a128_measured_slice_tile_bytes"] = slices.untyped_storage().nbytes()
            row["cartesian_a128_full_bank_allocated"] = tile_views == views
            del slices, rotations
            measurements.append(row)
            if checkpoint is not None:
                checkpoint(measurements)
    return measurements


def residency_table(result):
    table = structural_residency()
    measured = list(result.get("residency_measurements", []))
    for point in result.get("scale_sweep", {}).get("points", []):
        for row in point["rows"]:
            if row["method"].startswith("polar_"):
                measured.append({"views": point["V"], "matrix_dtype": row["matrix_dtype"],
                    "harmonic_bank_bytes": row["harmonic_bank_bytes"],
                    "scorer_tensor_storage_bytes": row["scorer_tensor_storage_bytes"],
                    "peak_allocated_bytes": row["peak_allocated_bytes"],
                    "full_polar_bank_allocated": True,
                    "measurement": f"Actual scoring run N={point['N']}, Q={point['Q']}; peak includes particles/workspace."})
    for row in table["rows"]:
        row["measured"] = [item for item in measured if item["views"] == row["views"]]
    return table


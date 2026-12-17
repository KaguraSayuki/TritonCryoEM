"""Compare E-step and M-step dispatch paths on the same closed-loop dataset."""

import argparse
import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch


def save_calibration(path, timings):
    v1 = timings["mstep_v1"]["median_ms"]
    v2 = timings["mstep_v2"]["median_ms"]
    if not all(math.isfinite(t) and t > 0 for t in (v1, v2)):
        raise ValueError("Both median latencies must be positive and finite.")
    choice = "v1" if v1 < v2 else "v2"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write((choice + "\n").encode("ascii"))
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return choice


def time_xpu_callable(fn, *, rep):
    """Match the referee's warmups, upper median and allocator accounting on XPU."""
    import torch

    runtime = torch.xpu
    runtime.synchronize()
    start = time.perf_counter()
    first = fn()
    runtime.synchronize()
    first_ms = (time.perf_counter() - start) * 1000
    for _ in range(2):
        warm = fn()
    runtime.synchronize()
    runtime.empty_cache()
    runtime.synchronize()
    base = runtime.memory_allocated()
    runtime.reset_peak_memory_stats()
    samples = []
    for _ in range(rep):
        a, b = runtime.Event(enable_timing=True), runtime.Event(enable_timing=True)
        a.record()
        result = fn()
        b.record()
        runtime.synchronize()
        samples.append(float(a.elapsed_time(b)))
    peak = runtime.max_memory_allocated()
    # Retain the two warmup outputs until the peak has been read, as in the harness.
    del first, warm
    samples.sort()
    return dict(output=result, compile_autotune_ms=round(first_ms, 3),
                avg_ms=round(sum(samples)/rep, 4), median_ms=round(samples[rep//2], 4),
                min_ms=round(samples[0], 4), p95_ms=round(samples[int(.95*rep)], 4),
                peak_vram_mib=round(peak/2**20, 2),
                working_vram_delta_mib=round(max(0, peak-base)/2**20, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box", type=int, default=192, help="even box side D (default 192)")
    parser.add_argument("--particles", type=int, default=1024, help="particle count N")
    parser.add_argument("--poses", type=int, default=64, help="candidate pose count M")
    parser.add_argument("--repetitions", type=int, default=12, help="timed calls per path")
    parser.add_argument("--calibrate-mstep", action="store_true",
                        help="save the faster accurate M-step for this RTX 5090 environment and shape")
    parser.add_argument("--device", choices=("cuda", "xpu"), default="cuda")
    args = parser.parse_args()
    if args.box < 4 or args.box % 2:
        parser.error("--box must be even and at least 4")
    if min(args.particles, args.poses, args.repetitions) < 1:
        parser.error("counts must be positive")

    import torch

    runtime = getattr(torch, args.device, None)
    if runtime is None or not runtime.is_available():
        parser.exit(1, f"No {args.device} GPU available.\n")
    if args.device == "xpu" and args.calibrate_mstep:
        parser.error("M-step calibration is specific to the RTX 5090")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import triton
    import triton_cryoem_kernels as kernels
    from cryo_bench_harness import (
        build_closed_loop_dataset, rel_l2_error, rel_l2_error_real, time_cuda_callable,
    )

    D, N, M = args.box, args.particles, args.poses
    calibration_path = None
    if args.calibrate_mstep:
        device = torch.device("cuda", torch.cuda.current_device())
        calibration_path = kernels._mstep_calibration_path(device, N, D)
        if calibration_path is None:
            parser.error("calibration supports RTX 5090 with N=1024 and D=192, 256 or 320")
    ds = build_closed_loop_dataset(D, N, M, device=args.device)
    particles = ds["particles"]
    device = particles.device
    props = runtime.get_device_properties(device)
    target = kernels._target_key(device)
    use_split = kernels._estep_use_split_v2(N, M, ds["num_c"], device)
    use_scatter = kernels._prefer_mstep_scatter(device, N, D)
    estep = partial(kernels.triton_estep_pose_search_v2, ds["V_gt"], particles,
                    ds["R_cand_f32"], ds["ctf_params"])
    timer = time_xpu_callable if args.device == "xpu" else time_cuda_callable
    measure = partial(timer, rep=args.repetitions)
    timings = {}
    scores = {}
    for label, split in (("direct", False), ("split", True)):
        with patch.object(kernels, "_estep_use_split_v2", lambda *args: split):
            stats = measure(estep)
        scores[label] = stats.pop("output")
        timings[f"estep_{label}"] = stats
    score_error = rel_l2_error_real(scores["split"], scores["direct"])

    # Use the same predicted poses for all backprojectors.
    rotations = ds["R_cand_f32"][scores["direct"].argmin(dim=1)].contiguous()
    errors = {"split_vs_direct_scores": score_error}
    for label, op in (("v2", kernels.triton_mstep_backproject_v2),
                      ("v1", kernels.triton_mstep_backproject_v1),
                      ("default", kernels.triton_mstep_backproject)):
        stats = measure(partial(op, particles, rotations, ds["ctf_params"]))
        num, den = stats.pop("output")
        timings[f"mstep_{label}"] = stats
        if label == "v2":
            ref_num, ref_den = num, den
        else:
            errors[f"{label}_vs_v2_numerator"] = rel_l2_error(num, ref_num)
            errors[f"{label}_vs_v2_denominator"] = rel_l2_error_real(den, ref_den)
    report = {
        "device": props.name, "target": target, "multiprocessors": getattr(props, "multi_processor_count", None),
        "device_type": device.type,
        "correct_poses": {k: int((v.argmin(1) == ds["gt_idx"]).sum().item()) for k, v in scores.items()},
        "torch": str(torch.__version__), "triton": triton.__version__,
        "D": D, "N": N, "M": M, "K": ds["num_c"], "repetitions": args.repetitions,
        "default_estep": "split" if use_split else "direct",
        "default_mstep": "v1" if use_scatter else "v2",
        "timings": timings, "relative_l2_errors": errors,
    }
    if not (score_error < 1e-4 and all(error < 2e-4 for error in errors.values())):
        print(json.dumps(report, indent=2))
        raise SystemExit("Dispatch paths exceeded the benchmark accuracy tolerances.")

    if calibration_path is not None:
        choice = save_calibration(calibration_path, timings)
        report["saved_mstep"] = choice
        report["calibration_path"] = str(calibration_path)
        kernels._prefer_mstep_scatter.cache_clear()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

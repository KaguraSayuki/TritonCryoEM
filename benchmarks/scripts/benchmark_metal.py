"""Reproducible Metal / PyTorch MPS comparison on the upstream chiral phantom."""

import argparse
import json
import os
import platform
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from triton_cryoem import metal
import cryo_bench_harness as h
from triton_cryoem.metal.ops import _brick_layout, _prefer_bricks, _choose


def timed(fn, warmup, repeat):
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = fn()
        torch.mps.synchronize()
        samples.append(round((time.perf_counter_ns() - start) / 1e6, 4))
        del result
    return {"median_ms": sorted(samples)[repeat // 2], "samples_ms": samples}


def check(x, y, tol):
    fn = h.rel_l2_error if x.is_complex() else h.rel_l2_error_real
    err = fn(x.cpu(), y.cpu())
    if not err < tol:
        raise ArithmeticError(f"relative error {err} exceeds {tol}")
    return err


def cubic_bench(v, p, r, c, assigned, unique, args):
    """Repeat the same data with the cubic stencil, holding poses fixed."""

    def back(rotations, mode="auto"):
        return metal.mstep_backproject(p, rotations, c, interpolation="cubic", mode=mode)

    result = {}
    for name, rotations in (("assigned", assigned), ("unique", unique)):
        direct = back(rotations, "scatter")
        auto = back(rotations)
        result[name + "_relative_l2"] = [check(x, y, 1.0e-5) for x, y in zip(auto, direct)]
        del auto, direct
        result[name + "_auto"] = timed(lambda: back(rotations), args.warmup, args.repeat)
    result["unique_scatter"] = timed(lambda: back(unique, "scatter"), args.warmup, args.repeat)
    result["project"] = timed(
        lambda: metal.project(v, r, interpolation="cubic"), args.warmup, args.repeat
    )
    result["E"] = timed(
        lambda: metal.estep_pose_search(v, p, r, c, interpolation="cubic"), args.warmup, args.repeat
    )
    print(
        "Cubic", {k: d["median_ms"] for k, d in result.items() if isinstance(d, dict)}, flush=True
    )
    return result


def bench(d, args):
    n, m = args.particles, args.poses
    print(f"Building D={d}, N={n}, M={m}", flush=True)
    ds = h.build_closed_loop_dataset(d, n, m, snr=0.2, device="cpu")
    v, p, r, c = (ds[k].to("mps") for k in ("V_gt", "particles", "R_cand_f32", "ctf_params"))
    plan = _choose(n, m, ds["num_c"])
    pairs = {}
    metrics = {}

    def compare(name, native, baseline):
        a, b = native(), baseline()
        if isinstance(a, tuple):
            metrics[name] = [check(x, y, 2e-4) for x, y in zip(a, b)]
        else:
            metrics[name] = check(a, b, 1e-4 if name == "E" else 1e-5)
        del b
        first = timed(native, args.warmup, args.repeat)
        second = timed(baseline, args.warmup, args.repeat)
        ratio = second["median_ms"] / first["median_ms"]
        pairs[name] = {"metal": first, "torch_mps": second, "speedup": round(ratio, 3)}
        print(
            name,
            "Metal",
            first["median_ms"],
            "MPS",
            second["median_ms"],
            "ms",
            "relative L2",
            metrics[name],
            flush=True,
        )
        return a

    compare("project", lambda: metal.project(v, r), lambda: h.pytorch_ref_project(v, r))
    e = compare(
        "E",
        lambda: metal.estep_pose_search(v, p, r, c),
        lambda: h.pytorch_ref_estep_pose_search(v, p, r, c),
    )
    idx = e.argmin(1)
    assigned = r[idx].contiguous()
    pose = h.compute_so3_pose_errors(idx.cpu(), ds["gt_idx"], ds["R_cand_f64"], ds["R_cand_f32"])
    matches = len(idx.cpu().unique())
    use_bricks = _prefer_bricks(d, n, ds["num_c"])
    mode = "grouped" if n >= 128 and matches * 8 <= n else ("bricks" if use_bricks else "scatter")
    num, den = compare(
        "M",
        lambda: metal.mstep_backproject(p, assigned, c),
        lambda: h.pytorch_ref_mstep_backproject(p, assigned, c),
    )
    rec = (num / (den + ds["tau"])).cpu()
    fsc = h.compute_3d_fsc_metrics(rec, ds["V_gt"], ds["r"])
    mirror = h.compute_3d_fsc_metrics(rec, ds["V_mirror"], ds["r"])
    print(
        "pose",
        pose,
        "FSC",
        fsc["fsc_mean"],
        fsc["fsc_q50"],
        fsc["fsc_q75"],
        "mirror",
        mirror["fsc_mean"],
        flush=True,
    )
    if not (
        pose["exact_match_rate"] >= 0.99
        and pose["geodesic_mean_deg"] <= 0.5
        and fsc["fsc_q50"] >= 0.5
        and fsc["fsc_q75"] >= 0.25
        and fsc["fsc_mean"] > mirror["fsc_mean"] + 0.35
    ):
        raise ArithmeticError("pose recovery or chiral FSC check failed")
    del rec, num, den
    unique = h.make_random_so3(n, seed=127 + d).to("mps")
    unique_mode = "bricks" if _prefer_bricks(d, n, ds["num_c"]) else "scatter"
    compare(
        "M_unique",
        lambda: metal.mstep_backproject(p, unique, c),
        lambda: h.pytorch_ref_mstep_backproject(p, unique, c),
    )
    scatter = timed(
        lambda: metal.mstep_backproject(p, assigned, c, mode="scatter"), args.warmup, args.repeat
    )
    print("M same input, forced scatter", scatter["median_ms"], "ms")
    direct_unique = timed(
        lambda: metal.mstep_backproject(p, unique, c, mode="scatter"), args.warmup, args.repeat
    )

    def cycle():
        winner = metal.estep_pose_search(v, p, r, c).argmin(1)
        return metal.mstep_backproject(p, r[winner].contiguous(), c)

    full = timed(cycle, args.warmup, args.repeat)
    print("Metal E + argmin + rotation selection + M", full["median_ms"], "ms")
    return {
        "D": d,
        "N": n,
        "M": m,
        "unique_assigned": matches,
        "pose": pose,
        "E_tile_splits": plan,
        "M_assigned_mode": mode,
        "M_unique_mode": unique_mode,
        "brick_scratch_bytes": _brick_layout(d, n, ds["num_c"])[2],
        "unique_forced_scatter": direct_unique,
        "metal_cycle": full,
        "FSC": {key: fsc[key] for key in ("fsc_mean", "fsc_q50", "fsc_q75")},
        "mirror_FSC_mean": mirror["fsc_mean"],
        "relative_l2": metrics,
        "timings": pairs,
        "assigned_forced_scatter": scatter,
        **({"cubic": cubic_bench(v, p, r, c, assigned, unique, args)} if args.cubic else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", nargs="+", type=int, default=[128, 192])
    parser.add_argument("--particles", type=int, default=1024)
    parser.add_argument("--poses", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--cubic", action="store_true", help="Also time matched Catmull–Rom projections, E and M"
    )
    args = parser.parse_args()
    if not args.boxes or min(args.boxes) < 4 or any(d % 2 for d in args.boxes):
        parser.error("Expected even box sizes of at least four")
    if args.warmup < 0 or min(args.repeat, args.poses, args.particles) < 1:
        parser.error("Expected nonnegative warmup and positive counts")
    if (
        os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
        or not torch.backends.mps.is_available()
    ):
        raise RuntimeError("Need MPS with CPU fallback disabled")
    result = {
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "gpu_cores": torch.backends.mps.get_core_count(),
        "device": torch.backends.mps.get_name(),
        "snr": 0.2,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "clock": "synchronized wall ms, upper median",
        "FP64_CPU": h.verify_fp64_reference_self_consistency(),
        "results": [],
    }
    print(result)
    for d in args.boxes:
        result["results"].append(bench(d, args))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

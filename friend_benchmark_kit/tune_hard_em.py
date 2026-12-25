"""Preview or calibrate hard E/M plans locally. No input files and no uploads."""

import argparse
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "triton_cryoem").is_dir() else HERE.parent


def preview(opt, shapes):
    # Standalone preview must work even on a CPU host without torch or triton.
    module = runpy.run_path(str(ROOT / "triton_cryoem" / "_schedule.py"))
    hw = module["Hardware"](
        opt.preview, opt.units, int(opt.cache_mib * 2**20), opt.lanes, opt.max_threads
    )
    rows = []
    for d, n, m in shapes:
        s = module["Shape"](d, n, m, not opt.no_ctf)
        e, ms = module["candidates"](
            hw,
            s,
            partial_limit=opt.partial_mib << 20,
            preserve_scores=opt.policy == "preserve"
            or (opt.policy == "guarded" and hw.backend == "mps"),
        )
        widths = list(dict.fromkeys(v["width"] for v in e.values() if "width" in v))
        row = {"shape": vars(s), "K": s.k, "widths": widths, "E": list(e), "M": list(ms)}
        rows.append(row)
        print(f"preview only  D={d} N={n} M={m} K={s.k}  widths={widths}  E={len(e)} M={len(ms)}")
        print("  E", *e)
        print("  M", *ms)
    return {"mode": "preview", "policy": opt.policy, "hardware": vars(hw), "results": rows}


def public(args, variant=""):
    import triton_cryoem as tc

    _, particles, r, ctf = args
    table = tc.triton_estep_pose_search(*args)
    labels = table.argmin(1)
    mstep = getattr(tc, "triton_mstep_backproject" + variant)
    return table, labels, *mstep(particles, r[labels].contiguous(), ctf)


def check(actual, expected):
    import torch

    import cryo_bench_harness as h

    table, labels, num, den = actual
    if not torch.equal(labels, expected[1]):
        raise ArithmeticError("changed top-1 labels on the validation batch")
    if not bool((den >= 0).all() and (table >= 0).all()):
        raise ArithmeticError("negative scores or coverage")
    for t in (num, den):
        plane = t[:, :, [0, -1]].cpu()
        rev = (-torch.arange(len(plane))) % len(plane)
        if not torch.equal(plane, plane[rev][:, rev].conj()):
            raise ArithmeticError("broken Hermitian boundary")

    def error(x, y):
        if x.device.type == "mps" or (
            x.device.type == "xpu" and not torch.xpu.get_device_properties(x.device).has_fp64
        ):
            x, y = x.cpu(), y.cpu()
        return (h.rel_l2_error if x.is_complex() else h.rel_l2_error_real)(x, y)

    errors = {
        "scores": error(table, expected[0]),
        "num": error(num, expected[2]),
        "den": error(den, expected[3]),
        "map": error(num / (den + 5), expected[2] / (expected[3] + 5)),
    }
    if not all(v < 1e-5 for v in errors.values()):
        raise ArithmeticError(errors)
    return {
        "identical_scores": torch.equal(table, expected[0]),
        "matching_labels": len(labels),
        "relative_l2": errors,
    }


def measure(opt, d, n, m, device):
    import torch

    import cryo_bench_harness as h
    from triton_cryoem import AutoHardEM, benchmark_operator_steady_state

    api = getattr(torch, device.type)
    ds = h.build_closed_loop_dataset(d, n, m, device="cpu" if device.type == "mps" else device)
    if opt.no_ctf:
        # The canonical noisy images have already been CTF-modulated. Use a
        # clean independent projection when testing an unmodulated forward model.
        ds["particles"] = h.pytorch_ref_project(ds["V_gt"], ds["R_cand_f32"])[ds["gt_idx"]]
    vol, particles, r, ctf, gt = [
        ds[k].to(device) for k in ("V_gt", "particles", "R_cand_f32", "ctf_params", "gt_idx")
    ]
    del ds
    if opt.no_ctf:
        ctf = None
    args = vol, particles, r, ctf
    tune = AutoHardEM(
        cache_dir=opt.cache_dir,
        cache_only=opt.require_hit,
        preserve_scores=opt.policy == "preserve",
        guard_scores=opt.policy != "fast",
        max_partial_bytes=opt.partial_mib << 20,
        workload=opt.workload,
    )
    api.synchronize()
    start = time.perf_counter()
    actual = tune(*args, retune=opt.retune)
    api.synchronize()
    first_ms = (time.perf_counter() - start) * 1000
    report = tune.last_report.copy()
    if opt.require_hit and report["source"] != "disk":
        raise RuntimeError(report.get("cache_disabled", "No compatible cached plan found"))
    correct = int((actual[1] == gt).sum().item())
    del actual
    # Perturb the noisy observations after selection and permute the bank. Keep
    # the same dimensions and allocation layout. This also detects stale results.
    particles.add_(particles.roll(1, dims=0), alpha=0.03)
    held = vol, particles, r.flip(0).contiguous(), ctf
    ref = lambda: public(held)
    run = lambda: tune(*held)
    validation = check(run(), ref())
    if tune.last_report["source"] != "memory":
        raise RuntimeError("Hot dispatch fell back on the validation batch")
    fns = {"public": ref, "auto": run}
    if opt.compare_mstep:
        fns.update(v1=lambda: public(held, "_v1"), v2=lambda: public(held, "_v2"))
    timings = {
        name: benchmark_operator_steady_state(
            fn, device=device, warmup=3, iters=opt.repeats, rounds=2
        )
        for name, fn in fns.items()
    }
    times = {name: t["steady_median_ms"] for name, t in timings.items()}
    a, b = times["public"], times["auto"]
    delta = a - b
    row = {
        "D": d,
        "N": n,
        "M": m,
        "first_call_ms": first_ms,
        "report": report,
        "matched_truth_on_calibration": correct,
        "held_out": validation,
        "public_ms": a,
        "auto_ms": b,
        "speedup": a / b,
        "break_even_calls": math.ceil(max(0, first_ms - b) / delta)
        if delta > 0 and report["plan"] != ("public", "public")
        else None,
        "timings": timings,
    }
    if opt.compare_mstep:
        row["v1_ms"], row["v2_ms"] = times["v1"], times["v2"]
        row["vs_best_existing"] = min(a, row["v1_ms"], row["v2_ms"]) / b
    print(
        f"D={d} N={n} M={m}  {report['source']}  {report['score_policy']}  "
        f"{report['public_reduction']}  E={len(report['e_candidates'])}  {'/'.join(report['plan'])}  "
        f"first={first_ms:.1f} ms  public={a:.4f} ms  auto={b:.4f} ms  "
        f"{a / b:.2f}x  top1={validation['matching_labels']}/{n}",
        flush=True,
    )
    return row


def write(path, data):
    if path is not None:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--shape",
        type=int,
        nargs=3,
        action="append",
        metavar=("D", "N", "M"),
        help="repeat for multiple shapes, default 192 1024 64",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--preview", choices=("cuda", "hip", "xpu", "mps"), help="CPU-only planning, no timings"
    )
    mode.add_argument("--device", help="torch device, e.g. cuda:0 (also ROCm), mps, xpu")
    p.add_argument("--cache-mib", type=float, default=0, help="preview only, 0 if unknown")
    p.add_argument("--units", type=int, default=0, help="preview only, SM or compute unit count")
    p.add_argument("--lanes", type=int, default=0, help="preview only, warp or subgroup width")
    p.add_argument("--max-threads", type=int, default=0, help="preview only, max threads per group")
    p.add_argument("--partial-mib", type=int, default=64, help="cap extra score partials")
    p.add_argument("--no-ctf", action="store_true")
    scoring = p.add_mutually_exclusive_group()
    scoring.add_argument(
        "--preserve-scores",
        action="store_const",
        dest="policy",
        const="preserve",
        help="keep the public E reduction and tune M (default)",
    )
    scoring.add_argument(
        "--guarded",
        action="store_const",
        dest="policy",
        const="guarded",
        help="opt in to Triton E tuning with relative near-tie retries",
    )
    scoring.add_argument(
        "--unguarded",
        action="store_const",
        dest="policy",
        const="fast",
        help="allow FMA and FP32 reordering even for near ties",
    )
    p.set_defaults(policy="preserve")
    p.add_argument(
        "--compare-mstep", action="store_true", help="also time public E with explicit V1 and V2 M"
    )
    p.add_argument("--repeats", type=int, default=12, help="iterations per round (minimum 12)")
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--workload", default="")
    control = p.add_mutually_exclusive_group()
    control.add_argument("--retune", action="store_true")
    control.add_argument(
        "--require-hit", action="store_true", help="require a disk hit in this process"
    )
    p.add_argument("--out", type=Path, help="optional local JSON report")
    opt = p.parse_args()
    shapes = opt.shape or [(192, 1024, 64)]
    if (
        not math.isfinite(opt.cache_mib)
        or min(opt.cache_mib, opt.units, opt.lanes, opt.max_threads, opt.partial_mib) < 0
        or opt.repeats < 12
        or any(d % 2 or d < 4 or min(n, m) < 1 for d, n, m in shapes)
    ):
        p.error(
            "expected nonnegative resources, even D >= 4, positive N,M, and at least 12 repeats"
        )
    if opt.preview:
        write(opt.out, preview(opt, shapes))
        return
    if opt.cache_mib or opt.units or opt.lanes or opt.max_threads:
        p.error("manual hardware properties require --preview")
    os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    sys.path.insert(0, str(ROOT))
    import torch

    if opt.device is None:
        opt.device = next(
            (
                d
                for d in ("cuda", "xpu", "mps")
                if hasattr(torch, d) and getattr(torch, d).is_available()
            ),
            None,
        )
    if not opt.device:
        p.error("No GPU detected. Use --preview for offline proposals.")
    device = torch.device(opt.device)
    if device.type not in ("cuda", "xpu", "mps"):
        p.error("Unsupported device, use --preview for offline proposals")
    api = getattr(torch, device.type)
    if device.index is not None and device.type != "mps":
        api.set_device(device)
    data = {
        "mode": "measured",
        "repeats": opt.repeats,
        "results": [],
    }
    for shape in shapes:
        data["results"].append(measure(opt, *shape, device))
        write(opt.out, data)


if __name__ == "__main__":
    main()

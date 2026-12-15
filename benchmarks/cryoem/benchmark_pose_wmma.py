"""Single synthetic batch. Compare warm V2, reused V2 and screened WMMA."""
import argparse
import statistics
import time

import torch

from triton_cryoem.ab_initio import build_uniform_so3_grid, fourier_coordinates, search_pose_bank
from triton_cryoem.refinement_v2 import build_shift_stencil


def measure(fn, reps):
    warm = fn()
    del warm
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return result, statistics.median(times)


def sample(n, d, m, side, device="cuda"):
    g = torch.Generator().manual_seed(238)
    c = fourier_coordinates(d, d // 2 - 2, device=device)
    v = torch.fft.rfftn(torch.randn((d,)*3, generator=g).to(device), norm="ortho")
    y = torch.randn(n, len(c), dtype=torch.complex64, generator=g).to(device)
    cp = torch.tensor([12000., 14700., .43, .0197, 2.7e7, .1, 1.072, 23., .03],
                      device=device).repeat(n, 1)
    cp[:, 0] += torch.arange(n, device=device) * 83
    offsets = build_shift_stencil(side//2, .5, device=device)
    shifts = torch.randn(n, 1, 2, generator=g).to(device) + offsets
    rotations = build_uniform_so3_grid(m, device=device)
    return v.contiguous(), y, c, cp, rotations, shifts


@torch.no_grad()
def benchmark(args):
    from triton_cryoem._pose_cache import PoseCacheV2

    v, y, c, cp, rot, shifts = sample(args.n, args.d, args.m, args.side)
    print("N D K M Q", len(y), len(v), len(c), len(rot), shifts.size(1), flush=True)
    caches = {name: PoseCacheV2() for name in args.methods if name.endswith("_warm")}
    times = {name: [] for name in args.methods}
    outputs = {}
    for i in range(-1, args.reps):
        # Warm every backend, then rotate the order to limit clock drift.
        names = args.methods[i % len(args.methods):] + args.methods[:i % len(args.methods)]
        for name in names:
            # A new parameter tensor avoids a persistent CTF validation-cache hit.
            params = cp.clone()
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = search_pose_bank(v, y, c, params, rotations=rot, shifts=shifts, top_b=4,
                                   d0=args.d0 or args.d, method=name.removesuffix("_warm"),
                                   rotation_chunk_size=args.chunk, pose_cache=caches.get(name))
            torch.cuda.synchronize()
            if i >= 0:
                times[name].append((time.perf_counter() - start) * 1000)
                outputs[name] = out
    for name in args.methods:
        method = name.removesuffix("_warm")
        out, ms = outputs[name], statistics.median(times[name])
        if name == args.methods[0]:
            reference, ref_ms = out, ms
        ds = (out["scores"] - reference["scores"]).abs()
        err = (ds / reference["scores"].abs().clamp_min(1e-20)).max().item()
        same = ((out["indices"] == reference["indices"]) &
                (out["shifts"] == reference["shifts"]).all(-1)).sum().item()
        diag = out["diagnostics"]
        if method in ("cached_v2", "wmma_v2") and diag["backend"] != method:
            raise RuntimeError(f"Requested {method} but got {diag}")
        print(f"{name}: {ms:.3f} ms {ref_ms/ms:.2f}x matches={same}/{ds.numel()} "
              f"abs={ds.max().item():.3g} rel={err:.3g} "
              f"rescore={diag.get('rescored_count')} cache_hits={diag.get('cache_hits')}",
              flush=True)
        assert same == ds.numel() and err < 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--d0", type=int)
    parser.add_argument("--side", type=int, choices=(3, 5), default=3)
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--methods", nargs="+", default=[
        "exhaustive", "cached_v2", "wmma_v2", "cached_v2_warm", "wmma_v2_warm",
    ])
    benchmark(parser.parse_args())

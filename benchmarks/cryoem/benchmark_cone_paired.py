"""One synthetic batch, measuring complete local-cone scoring after warm-up."""

import argparse
from statistics import median
from time import perf_counter

import torch

from triton_cryoem.refinement_v2 import (
    build_bcc_so3_cone_grid, build_shift_stencil, triton_estep_local_cone,
)


def make_batch(n=16, d=64, half_width=1):
    device = torch.device("cuda")
    rng = torch.Generator().manual_seed(8013)
    disk = torch.arange(-d // 2 + 2, d // 2 - 1, dtype=torch.int32)
    y, x = torch.meshgrid(disk, disk[d // 2 - 2:], indexing="ij")
    keep = (x.square() + y.square() <= (d // 2 - 2) ** 2) & ((x > 0) | (y >= 0))
    x, y = x[keep], y[keep]
    w = torch.linspace(0.2, 2., len(x)) * ((x != 0) | (y != 0))
    vol = torch.fft.rfftn(torch.randn(d, d, d, generator=rng), norm="ortho")
    particles = torch.randn(n, len(x), dtype=torch.complex64, generator=rng)
    ctf = torch.tensor([[14000., 15200., 0.4, 0.019687, 2e7, 0.10, 1.34, 15., 0.]]).repeat(n, 1)
    ctf[:, 0] += torch.linspace(0., 3000., n)
    shifts = torch.randn(n, 2, generator=rng)
    cone, _ = build_bcc_so3_cone_grid(3., 7.)
    base = cone[torch.arange(n) % len(cone)]
    offsets = build_shift_stencil(half_width, 0.75)
    return tuple(t.to(device) for t in (vol, particles, base, shifts, ctf, cone, offsets, x, y, w))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=16)
    parser.add_argument("--box", type=int, default=64)
    parser.add_argument("--half-width", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.box < 8 or args.box % 2 or min(args.particles, args.repeats, args.half_width) < 1:
        parser.error("use an even box >= 8 and positive counts")
    batch = make_batch(args.particles, args.box, args.half_width)

    def run(paired):
        return triton_estep_local_cone(*batch, d0=args.box, paired_shifts=paired)

    ref, result = run(False), run(True)
    err = (ref - result).abs().max() / ref.abs().max().clamp_min(1e-12)
    if not err.item() < 2e-5:
        raise AssertionError(f"relative score error {err.item():.4g}")
    times = {False: [], True: []}
    for rep in range(args.repeats):
        for paired in ((False, True) if rep % 2 == 0 else (True, False)):
            torch.cuda.synchronize()
            start = perf_counter()
            run(paired)
            torch.cuda.synchronize()
            times[paired].append((perf_counter() - start) * 1e3)
    direct, paired = (median(times[p]) for p in (False, True))
    print(f"D={args.box} N,M,Q={tuple(ref.shape)} K={batch[7].numel()} "
          f"direct_ms={direct:.4f} paired_ms={paired:.4f} speedup={direct/paired:.3f} "
          f"max_abs={float((ref-result).abs().max()):.4g} rel_inf={float(err):.4g}")


if __name__ == "__main__":
    main()

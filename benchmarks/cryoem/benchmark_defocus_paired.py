"""One synthetic batch, synchronized wall time, and an FP64 direct-residual check.

Run with python -m benchmarks.cryoem.benchmark_defocus_paired from the repo root.
"""

import argparse
import math
import statistics
import time

import torch

from triton_cryoem import evaluate_ctf, triton_refine_defocus_1d


def make_case(n=32, d=64, *, mixed=False, offsets=None):
    """Identity rotations give a reference slice without calling an interpolator."""
    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(413)
    volume = torch.fft.rfftn(torch.randn(d, d, d, device=dev, generator=rng), norm="ortho")
    ky, kx = torch.meshgrid(torch.arange(-d // 2, d // 2, device=dev),
                            torch.arange(d // 2, device=dev), indexing="ij")
    mask = (kx.square() + ky.square() <= (d // 2 - 2)**2) & ((kx > 0) | (ky >= 0))
    kx, ky = kx[mask].int(), ky[mask].int()
    coords = torch.stack((kx, ky), -1).double()
    projection = volume[0, ky % d, kx].to(torch.complex128)
    rotations = torch.eye(3, device=dev).repeat(n, 1, 1)
    shifts = torch.randn(n, 2, device=dev, generator=rng)
    phase = (2 * math.pi / d) * (shifts.double().flip(1) @ coords.T)
    ctf = torch.tensor([15000., 15750., .29, .0197, 2.7e7, .1, 1.25, 5., .1],
                       device=dev).repeat(n, 1)
    ctf[:, 0] += 75 * torch.arange(n, device=dev)
    if mixed:
        ctf[1::2, 3] = .0251
        ctf[1::2, 6] = 1.4
    delta = (torch.arange(-400., 401., 50., device=dev) if offsets is None
             else torch.tensor(offsets, device=dev, dtype=torch.float32))
    params = ctf.double()[:, None, :].repeat(1, len(delta), 1)
    params[..., :2] += delta[None, :, None]
    c = evaluate_ctf(params.flatten(0, 1), coords, d).view(n, len(delta), -1)
    chosen = torch.arange(n, device=dev)
    target = c[chosen, chosen % len(delta)] * projection
    noise = torch.randn(n, kx.numel(), device=dev, dtype=torch.complex64, generator=rng)
    y = ((target + .35 * noise) * torch.exp(-1j * phase)).to(torch.complex64)
    w = .25 + torch.rand(n, kx.numel(), device=dev, generator=rng)
    corrected = y.to(torch.complex128) * torch.exp(1j * phase)
    reference = ((corrected[:, None] - c * projection).abs().square() * w[:, None]).sum(-1)
    return (volume, y, rotations, shifts, ctf, delta, kx, ky, w, d), reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=32)
    parser.add_argument("--box", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.particles <= 32 and args.repeat >= 1 and 8 <= args.box <= 192
            and args.box % 2 == 0):
        parser.error("use 1–32 particles, a positive repeat count and an even box in [8,192]")
    inputs, ref = make_case(args.particles, args.box, mixed=args.mixed)
    kx, ky = inputs[6:8]
    shells = (kx.square() + ky.square()).unique().numel()
    print(f"N={len(ref)} D={args.box} K={kx.numel()} S={shells} M={ref.shape[1]}")
    times = {name: [] for name in ("baseline", "paired", "paired_shell")}
    outputs = {}
    for name in times:
        outputs[name] = triton_refine_defocus_1d(*inputs, method=name)
    torch.cuda.synchronize()
    for _ in range(args.repeat):
        for name in times:
            start = time.perf_counter()
            triton_refine_defocus_1d(*inputs, method=name)
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - start) * 1e3)
    for name, samples in times.items():
        ms = statistics.median(samples)
        out = outputs[name]
        err = (ref - out).abs().max().item()
        diff = (outputs["baseline"] - out).abs().max().item()
        hit = (out.argmin(1) == ref.argmin(1)).sum().item()
        print(f"{name} {ms:.3f} ms {statistics.median(times['baseline'])/ms:.3f}x "
              f"max_abs_fp64={err:.4g} max_abs_baseline={diff:.4g} argmin={hit}/{len(ref)}")
        torch.testing.assert_close(out.double(), ref, rtol=3e-5, atol=3e-4)
        torch.testing.assert_close(out.argmin(1), ref.argmin(1))


if __name__ == "__main__":
    main()

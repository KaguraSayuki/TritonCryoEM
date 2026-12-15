"""One synthetic batch, including Cartesian-corrected WMMA translation and FFT."""
import math

import torch

from benchmarks.cryoem.benchmark_pose_wmma import measure
from triton_cryoem import _polar_shift_wmma as wm
from triton_cryoem.polar_ring_fft import PolarRingGrid
from triton_cryoem.refinement_v2 import build_shift_stencil


@torch.no_grad()
def run():
    rng = torch.Generator().manual_seed(932)
    raw = torch.fft.rfft2(torch.randn(32, 128, 128, generator=rng).cuda())
    for res in (6., 2.5):
        radius = 128 * 1.072 / res
        g = PolarRingGrid(128, radius=radius, n_rings=math.ceil(2*radius), bandlimit=63,
                          n_phi=256, device="cuda")
        weight = torch.randn(32, g.n_rings, g.n_phi, generator=rng).cuda()
        if res == 6.:
            axis = torch.arange(-16, 17, device="cuda") * 1.5
            shifts = torch.cartesian_prod(axis, axis)
        else:
            centers = torch.randn(32, 1, 2, generator=rng).cuda()
            shifts = centers + build_shift_stencil(2, .5, device="cuda")
        def prepare(tiled):
            return wm.prepare_shifted_cross(raw, weight, g, shifts, 25, tiled=tiled)
        old, t0 = measure(lambda: prepare(False), 5)
        new, t1 = measure(lambda: prepare(True), 5)
        assert old and len(old) == len(new)
        for (lo, hi, src), (a, b, dst) in zip(old, new):
            assert (lo, hi) == (a, b)
            for key in ("packed", "scale"):
                assert torch.equal(src[key].view(torch.uint8), dst[key].view(torch.uint8))
        print(f"Q={shifts.size(-2)} tiles={len(old)} bitwise=True "
              f"old={t0:.3f} ms tiled={t1:.3f} ms {t0/t1:.2f}x", flush=True)
        del old, new


if __name__ == "__main__":
    run()

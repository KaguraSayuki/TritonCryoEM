"""Direct FP64, tie, fallback and packing tests for the V2 operators."""
from types import SimpleNamespace

import pytest
import torch

from triton_cryoem import ab_initio as ab


gfx = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available() or
    getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx1201",
    reason="requires gfx1201 with ROCm",
)


def test_default_bank_method_only_reuses_eligible_shifts(monkeypatch):
    shifts = torch.zeros(2, 9, 2)
    dev = torch.device("cuda")
    monkeypatch.setattr(torch.version, "hip", "7.13")
    props = SimpleNamespace(gcnArchName="gfx1201:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    assert ab.AbInitioConfig(box_size=16).coarse_search_method == "auto"
    assert ab._default_bank_method(dev, "auto", None, shifts) == "cached_v2"
    assert ab._default_bank_method(dev, "triton", None, shifts[0]) == "cached_v2"
    assert ab._default_bank_method(dev, "torch", None, shifts) == "exhaustive"
    assert ab._default_bank_method(dev, "auto", (dev, dev), shifts) == "exhaustive"
    assert ab._default_bank_method(dev, "auto", None, shifts[:, :1]) == "exhaustive"
    props.gcnArchName = "gfx1100"
    assert ab._default_bank_method(dev, "auto", None, shifts) == "exhaustive"


def test_default_cpu_bank_matches_explicit_exhaustive():
    c = ab.fourier_coordinates(16, 5)
    v = torch.zeros(16, 16, 9, dtype=torch.complex64)
    y = torch.ones(2, len(c), dtype=v.dtype)
    options = dict(rotations=ab.super_fibonacci_so3(5), shifts=torch.tensor([[1., 2.], [0., 0.]]), top_b=3)
    default = ab.search_pose_bank(v, y, c, **options)
    old = ab.search_pose_bank(v, y, c, method="exhaustive", **options)
    assert default["diagnostics"] == old["diagnostics"]
    for key in ("scores", "indices", "rotations", "shifts"):
        assert torch.equal(default[key], old[key])


@pytest.mark.parametrize("mode", ["cached_v2", "wmma_v2"])
def test_sparse_disk_uses_existing_exhaustive_backend(mode):
    grid = ab.fourier_coordinates(16, 5)[::2]
    v = torch.zeros(16, 16, 9, dtype=torch.complex64)
    y = torch.ones(2, len(grid), dtype=v.dtype)
    r = ab.super_fibonacci_so3(3)
    out = ab.search_pose_bank(v, y, grid, rotations=r, method=mode)
    assert out["diagnostics"]["method"] == "exhaustive"
    assert out["diagnostics"]["requested_method"] == mode
    assert (out["scores"] == ab._beta(grid).sum()).all()


@gfx
@pytest.mark.parametrize("mode", ["auto", "cached_v2", "wmma_v2"])
@torch.no_grad()
def test_mixed_box_nonuniform_shifts_and_chunk_tail(mode):
    rng = torch.Generator().manual_seed(908)
    d, d0, n = 16, 20, 3
    c = ab.fourier_coordinates(d, 6, device="cuda").flip(0)
    v = torch.fft.rfftn(torch.randn(d, d, d, generator=rng).cuda(), norm="ortho")
    r = ab.super_fibonacci_so3(23, device="cuda").contiguous()
    s = torch.randn(n, 5, 2, generator=rng).cuda()
    y = torch.randn(n, len(c), generator=rng, dtype=torch.complex64).cuda()
    y[:, -1] += 50 + 70j
    cp = torch.tensor([13000., 17000., .37, .0197, 2.7e7, .10, 1.4, 12., .23],
                      device="cuda").repeat(n, 1)
    cp[:, 0] += torch.arange(n, device="cuda") * 200.
    out = ab.search_pose_bank(v, y, c, cp, rotations=r, shifts=s, method=mode,
                              top_b=3, rotation_chunk_size=11, d0=d0)
    assert out["diagnostics"]["backend"] == ("cached_v2" if mode == "auto" else mode)
    # Evaluate every candidate with FP64 phases and direct complex residuals.
    pred = ab.project_fourier(v.to(torch.complex128), r.double(), c)
    ctf = ab.evaluate_ctf(cp.double(), c, d0)
    angle = (2 * torch.pi / d0) * (s.double() @ c.flip(-1).double().T)
    err = y[:, None, None, :] * torch.exp(1j * angle[:, :, None, :])
    err = err - ctf[:, None, None, :] * pred[None, None, :, :]
    direct, best = (err.abs().square() * ab._beta(c)).sum(-1).min(1)
    scores, ids = direct.topk(3, largest=False)
    assert torch.equal(out["indices"], ids)
    assert torch.equal(out["shifts"], s[torch.arange(n, device="cuda")[:, None], best.gather(1, ids)])
    torch.testing.assert_close(out["scores"].double(), scores, rtol=6e-5, atol=2e-4)


@gfx
@torch.no_grad()
def test_wmma_all_ties_preserve_original_shift_and_rotation_order():
    c = ab.fourier_coordinates(16, 6, device="cuda")
    v = torch.zeros(16, 16, 9, device="cuda", dtype=torch.complex64)
    y = v.new_zeros((3, len(c)))
    r = ab.super_fibonacci_so3(23, device="cuda")
    s = torch.tensor([[.25, .125], [.13, -.2], [0., 0.]], device="cuda")
    result = ab.search_pose_bank(v, y, c, rotations=r, shifts=s, method="wmma_v2",
                                 top_b=3, rotation_chunk_size=11)
    assert result["diagnostics"]["rescored_count"] == 3 * len(r) * len(s)
    assert not result["scores"].count_nonzero()
    assert (result["shifts"] == s[0]).all()
    ref = ab.search_pose_bank(v, y, c, rotations=r, shifts=s, method="cached_v2",
                              top_b=3, rotation_chunk_size=11)
    assert torch.equal(result["indices"], ref["indices"])


@gfx
@torch.no_grad()
def test_screen_keeps_direct_winners_at_different_scales():
    from triton_cryoem._pose_cache import PoseCacheV2
    from triton_cryoem._pose_wmma import _pack, _screen

    rng = torch.Generator().manual_seed(304)
    v = torch.zeros(64, 64, 33, device="cuda", dtype=torch.complex64)
    r = ab.super_fibonacci_so3(37, device="cuda")
    grid = PoseCacheV2().bind(v, r, 30)
    active = grid.flat != 0
    n, q, m = 4, 9, len(r)
    f = torch.randn(n, q, 3, grid.KP, generator=rng)
    f[:, :, 2] = f[:, :1, 2].clone()
    f[:, :, :2] *= torch.tensor([1.e-6, 1., 1.e4, 0.])[:, None, None, None]
    f = f.cuda().flatten(0, 1)
    p = torch.randn(m, 2, grid.KP, generator=rng).cuda()
    for t in (p, f):
        t[..., grid.K:] = 0
        t[..., :grid.K] *= active
    p[1] = p[0] + 1.e-6 * p[1]
    # Force a near-tied pair at the optimum of the last particle.
    p[:2] *= 1.e-6
    scores, _ = _screen(grid, _pack(grid, f, q, True), f, p, q, 4)
    err = f[:, None, 2:].double() * p[None].double() - f[:, None, :2].double()
    ref = (2 * err.square().sum((-1, -2))).view(n, q, m)
    truth = ref.amin(1).topk(4, largest=False).values
    got = scores.amin(1).topk(4, largest=False).values
    torch.testing.assert_close(got.double(), truth, rtol=2e-6, atol=1e-20)
    assert torch.isfinite(scores[-1, :, :2]).all()


@gfx
@pytest.mark.parametrize("q,m,top_b", [(25, 1001, 4), (25, 1001, 9), (137, 33, 4)])
@torch.no_grad()
def test_wide_screen_partial_shift_tiles_and_ties(q, m, top_b):
    from triton_cryoem._pose_cache import PoseCacheV2
    from triton_cryoem._pose_wmma import _pack, _screen

    # The winning shift lies in the final partial tile, including when Q
    # exceeds the interval reduction tile. All rotations tie for particle 1.
    n = 2
    v = torch.zeros(16, 16, 9, device="cuda", dtype=torch.complex64)
    g = PoseCacheV2().bind(v, ab.super_fibonacci_so3(m, device="cuda"), 6)
    rng = torch.Generator().manual_seed(6502)
    p = torch.randn(m, 2, g.KP, generator=rng).cuda()
    f = torch.randn(n, q, 3, g.KP, generator=rng).cuda()
    f[0, :, 2] = 1
    f[0, -1, :2] = p[-1]
    f[1] = 0
    f = f.flatten(0, 1)
    for t in (p, f):
        t[..., g.K:] = 0
        t[..., :g.K] *= g.flat != 0
    got, count = _screen(g, _pack(g, f, q, True), f, p, q, top_b)
    assert count == torch.isfinite(got).sum().item()
    assert got[0, -1, -1] == 0 and (got[1] == 0).all()
    direct = (f[:q, None, :2].double() - p[None].double()).square().sum((-1, -2)) * 2
    ref, moves = direct.min(0)
    ids = ref.topk(top_b, largest=False).indices
    torch.testing.assert_close(got[0, moves[ids], ids].double(), ref[ids], rtol=2e-6, atol=0)


@gfx
@torch.no_grad()
def test_tiled_polar_fold_packed_bits_across_short_chunks():
    from triton_cryoem import _polar_shift_wmma as wm
    from triton_cryoem.polar_ring_fft import PolarRingGrid

    g = PolarRingGrid(128, radius=23, bandlimit=17, n_phi=128, n_rings=35, device="cuda")
    rng = torch.Generator().manual_seed(18)
    raw = torch.fft.rfft2(torch.randn(3, 128, 128, generator=rng).cuda())
    a = torch.randn(3, 35, 128, generator=rng).cuda()
    axis = torch.arange(-2., 3., device="cuda") * .5
    s = torch.cartesian_prod(axis, axis)
    old = wm.prepare_shifted_cross(raw, a, g, s, 7, tiled=False)
    new = wm.prepare_shifted_cross(raw, a, g, s, 7, tiled=True)
    assert len(old) == len(new) == 4
    for (lo, hi, lhs), (start, stop, rhs) in zip(old, new):
        assert (lo, hi) == (start, stop)
        for key in ("packed", "scale"):
            assert torch.equal(lhs[key].view(torch.uint8), rhs[key].view(torch.uint8))

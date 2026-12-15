"""CPU checks for the EMPIAR-10335 Q49 and D2 handoff, using synthetic inputs."""

import numpy as np
import pytest
import torch

from benchmarks.cryoem.repro10335 import p1
from benchmarks.cryoem.repro10335.p1 import early_d2 as ed
from benchmarks.cryoem.repro10335.p1.__main__ import main


def test_phase1_preflight_and_overwrite_guard(tmp_path_factory, monkeypatch):
    tmp_path = tmp_path_factory.mktemp("p1")
    source = tmp_path / p1.JITTER / "jittered"
    output = tmp_path / p1.RUN
    calls = []

    def load(path, *, mmap_mode, allow_pickle):
        assert mmap_mode == "c" and not allow_pickle
        name = path.relative_to(source).as_posix()
        calls.append(name)
        shape, dtype = p1.INPUTS[name]
        return np.broadcast_to(np.array(1, dtype=dtype), shape)

    monkeypatch.setattr(np, "load", load)
    main(["--data", str(tmp_path), "--check-only"])
    assert calls == ["spectra.npy", "ctf.npy", "math_v3/noise_regression.npy",
                     "math_v3/signal_prior_regression.npy"]
    assert not output.exists()
    output.mkdir(parents=True)
    with pytest.raises(SystemExit, match="2"):
        main(["--data", str(tmp_path)])
    assert len(calls) == 4


def test_d2_projection_matches_rotating_real_volume():
    n = 10
    generator = torch.Generator().manual_seed(421)
    real = torch.randn(n, n, n, generator=generator)
    neg = (-torch.arange(n)) % n
    expected = real.clone()
    for i, j in ((0, 1), (0, 2), (1, 2)):
        expected += real.index_select(i, neg).index_select(j, neg)
    actual = ed.project_d2(torch.fft.rfftn(real), neg)
    torch.testing.assert_close(torch.fft.irfftn(actual), expected/4, atol=1e-6, rtol=1e-5)


def test_d2_preserves_paired_rotation_shift_posterior():
    # Compare the compressed axis marginals with the complete Q49 distribution.
    gen = torch.Generator().manual_seed(42)
    n, k = 2, 3
    ids = torch.arange(n)
    frame = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    center = torch.tensor([1., -2., .5])
    rotations = torch.stack([torch.eye(3), frame, frame.T]).repeat(n, 1, 1, 1)
    nodes = torch.linspace(-3., 3., 7)
    shifts = torch.cartesian_prod(nodes, nodes).repeat(n, 1, 1)
    post = torch.randn((n, k, 49), generator=gen).softmax(-1)
    normal = torch.randn((n, k), generator=gen).softmax(-1)
    weighted = normal[:, :, None, None]*post[..., None]
    estimate = (weighted*shifts[:, None]).sum((1, 2))
    old_r = rotations[:, 0].clone()
    old_s = torch.bmm(post[:, :1], shifts).squeeze(1)
    expected_s = old_s + center[[1, 0]]
    axis = torch.arange(-9.75, 10., .5)
    mass = torch.zeros(n, 2, len(axis))
    cache = ed.CachedPoses(n, k, "cpu")
    with pytest.raises(ValueError, match="cached rotation"):
        cache.transport(frame, center, old_r, old_s, estimate, mass, axis)
    cache.put(ids, rotations, shifts, normal, post)
    cache.transport(frame, center, old_r, old_s, estimate, mass, axis)
    offsets = (rotations.transpose(-1, -2) @ center)[..., [1, 0]]
    paired = shifts[:, None] + offsets[:, :, None]
    density = torch.exp(-.5*((paired[..., None]-axis)/1.35)**2)
    torch.testing.assert_close(mass, (weighted[..., None]*density).sum((1, 2)))
    torch.testing.assert_close(estimate, (weighted*paired).sum((1, 2)))
    torch.testing.assert_close(old_s, expected_s)
    torch.testing.assert_close(old_r, frame.expand(n, 3, 3))


def test_d2_screen_and_axis_ambiguity():
    assert not ed.accepted({"selected_group": "C1"})
    d2 = dict(name="D2", U_align=np.eye(3), score=.8, min_cross_ratio=.65)
    q = dict(selected_group="D2", candidates=[d2])
    assert ed.accepted(q)
    rotated = dict(d2, U_align=[[0, 1, 0], [1, 0, 0], [0, 0, -1]], min_cross_ratio=.49)
    p = dict(q, candidates=[rotated])
    assert not ed.accepted(p)
    assert ed.angle(p, q) == 0


def test_d2_heldout_band_distinguishes_random_and_symmetric_maps():
    n = 48
    real = torch.randn((n,)*3, generator=torch.Generator().manual_seed(421))
    raw = torch.fft.rfftn(real)
    projected = ed.project_d2(raw, (-torch.arange(n)) % n)
    fit = dict(name="D2", U_align=np.eye(3), center_xyz_px=np.zeros(3))
    q = dict(candidates=[fit], translation=np.zeros(3))
    assert not ed.evidence(raw, torch.zeros(3), q)["passed"]
    report = ed.evidence(projected, torch.zeros(3), q)
    assert report["passed"] and report["n"] == 6328

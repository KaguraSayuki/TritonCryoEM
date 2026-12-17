"""Replay the polar E step and the conditional adjoint with a shared CPU random stream."""
import pytest
import torch

from benchmarks.cryoem.jitter4 import conditional
from benchmarks.cryoem.repro10335.p1 import metal
from triton_cryoem.ab_initio import fourier_coordinates
from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")


def example():
    gen = torch.Generator().manual_seed(412)
    volume = torch.fft.rfftn(torch.randn(128, 128, 128, generator=gen), norm="ortho") * .09
    raw = torch.fft.rfft2(torch.randn(2, 128, 128, generator=gen), norm="ortho")
    ct = torch.tensor([13155., 16400., .27, .01969, 2.7e7, .07, 1.072, 0., 0.]).repeat(2, 1)
    noise = torch.rand(65, generator=gen) + .7
    axis = torch.arange(-9.75, 10., .5)
    sh, lp = conditional.make_grid(torch.rand(2, 2, len(axis), generator=gen), axis)
    grid = PolarRingGrid(128, radius=8, n_rings=16, bandlimit=63, n_phi=256)
    frames = grid.fibonacci_frames(256)
    return (volume, raw, ct, sh, lp, noise, frames), grid


def on_mps(args):
    return tuple(x.contiguous().to("mps") for x in args)


@pytest.mark.parametrize("precision,atol", [(torch.float32, 2e-5), (torch.float16, 2e-3)])
def test_marginal_replay_across_two_view_tiles(precision, atol):
    args, grid = example()
    volume, raw, ct, shifts, logp, noise, frames = args
    scorer = PolarRingScorer(volume, frames, grid, matrix_dtype=precision)
    rng = torch.Generator().manual_seed(823)
    expected = conditional.marginal_draw(scorer, raw, ct, shifts, logp, noise, rng)
    state = rng.get_state()
    rot, post, ht = metal.sample(*on_mps(args), grid, rng.manual_seed(823))
    assert torch.equal(state, rng.get_state())
    torch.testing.assert_close(rot, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(post, expected[1], rtol=atol, atol=atol)
    torch.testing.assert_close(ht, expected[2], rtol=atol, atol=atol)
    torch.testing.assert_close(post.sum(-1), torch.ones(2, 15))
    assert torch.isfinite(ht).all() and (ht > 0).all()


def test_conditional_gradient_keeps_translation_variance_and_ht_scale():
    (v, raw, ct, shifts, lp, noise, frames), _ = example()
    coords = fourier_coordinates(128, 8)
    shells = coords.float().norm(dim=-1).round().long()
    rot = frames[:30].view(2, 15, 3, 3)
    post = lp[:, None].softmax(-1).expand(-1, 15, -1).contiguous()
    ht = torch.linspace(.01, .21, 30).reshape(2, 15)
    args = (v, raw, ct, coords, shells, noise, rot, post, ht, shifts)
    expected = conditional.accumulate(*args)
    result = metal.accumulate(*on_mps(args))
    for ref, gpu in zip(expected, result):
        assert (gpu.cpu() - ref).norm() < 5e-5 * ref.norm()


def test_invalid_view_tile_rejected_before_launch():
    args, grid = example()
    with pytest.raises(ValueError, match="tiles"):
        metal.sample(*on_mps((*args[:-1], args[-1][:17])), grid, torch.Generator())


def test_screen_and_mps_rng_survive_weights_only_checkpoint(tmp_path):
    import sys
    import numpy as np
    active = getattr(sys, "_fused_blind_guard", False)
    from benchmarks.cryoem.repro10335.p1 import run_metal
    assert getattr(sys, "_fused_blind_guard", False) == active

    rng = torch.Generator(device="mps").manual_seed(64)
    torch.rand(99, generator=rng, device="mps")
    report = {"translation": np.array([1., -2., .3]), "candidates": [{"score": np.float64(.6)}]}
    path = tmp_path / "resume.pt"
    run_metal._checkpoint(path, screen=run_metal._portable_screen(report), rng=rng.get_state())
    expected = torch.rand(59, generator=rng, device="mps")
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["screen"] == {"translation": [1., -2., .3], "candidates": [{"score": .6}]}
    rng.set_state(data["rng"])
    assert torch.equal(torch.rand(59, generator=rng, device="mps"), expected)


@pytest.mark.parametrize("seed", [None, 901])
def test_mps_polar_summary_matches_fp64_host_reduction(seed):
    (v, raw, ct, sh, lp, noise, frames), grid = example()

    def score(device):
        g = PolarRingGrid(128, radius=8, n_rings=16, bandlimit=63, n_phi=256, device=device)
        model = PolarRingScorer(v.to(device), frames[:8].to(device), g)
        weight = noise[g.coords.cpu().norm(dim=-1).round().long()].reciprocal()
        return model.score_online_lse(
            raw.to(device), ct.to(device), shifts=sh[:, :9].to(device),
            weights=weight.to(device), topk=7, shift_chunk_size=5,
            view_chunk_size=4, shift_log_prior=lp[:, :9].to(device), gumbel_seed=seed,
            return_pose_marginals=True, fold_energy=True, real_fft=True)

    ref, ref_rows = score("cpu")
    actual, rows = score("mps")
    assert actual.top_scores.device.type == "cpu"
    assert rows.device.type == "mps"
    assert torch.equal(actual.top_indices, ref.top_indices)
    torch.testing.assert_close(actual.lse, ref.lse, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual.top_scores, ref.top_scores, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(rows.cpu(), ref_rows, atol=2e-5, rtol=2e-5)
    if seed is not None:
        torch.testing.assert_close(actual.ht_weights, ref.ht_weights, atol=2e-5, rtol=2e-5)

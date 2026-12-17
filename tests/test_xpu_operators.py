"""XPU routing and comparisons against the locked PyTorch reference."""
from unittest.mock import Mock

import pytest
import torch

import cryo_bench_harness as harness
import triton_cryoem as operators
import triton_cryoem_kernels as kernels


@pytest.mark.skipif(not hasattr(kernels, "triton"), reason="Triton dispatch tables")
def test_xpu_does_not_query_cuda_or_use_cuda_calibration(monkeypatch):
    device = torch.device("xpu:0")
    unavailable = Mock(side_effect=AssertionError("unexpected CUDA query"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", unavailable)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", unavailable)
    monkeypatch.setitem(kernels._target_cache, ("xpu", 0), "xpu:Intel(R) Arc(TM) B580 Graphics")
    assert kernels._mstep_calibration_path(device, 1024, 320) is None
    dispatch = kernels._prefer_mstep_scatter.__wrapped__
    for box in (64, 128, 192):
        assert dispatch(device, 1024, box)
    for box in (32, 96, 256, 320):
        assert not dispatch(device, 1024, box)
    assert not dispatch(device, 512, 64)
    monkeypatch.setitem(kernels._target_cache, ("xpu", 0), "xpu:unmeasured")
    assert not dispatch(device, 1024, 64)
    assert not kernels._estep_use_split_v2(128, 16, 2560, device)
    unavailable.assert_not_called()


@pytest.mark.skipif(not getattr(torch, "xpu", None) or not torch.xpu.is_available(),
                    reason="Intel XPU required")
@pytest.mark.parametrize("box", [16, 32, 64])
def test_xpu_fourier_operators_vs_reference(box):
    # The independent reference runs on CPU. Inputs include astigmatism,
    # a nonzero B factor, phase shift and nonuniform particle weights.
    n, m = 16, 12
    ds = harness.build_closed_loop_dataset(box, n, m, device="cpu")
    v, y, r, c = (ds[name] for name in ("V_gt", "particles", "R_cand_f32", "ctf_params"))
    chosen = r[ds["gt_idx"]].contiguous()
    w = torch.linspace(.25, 1.75, n)
    expected_p = harness.pytorch_ref_project(v, r)
    expected_e = harness.pytorch_ref_estep_pose_search(v, y, r, c)
    expected_n, expected_d = harness.pytorch_ref_mstep_backproject(y, chosen, c, particle_weights=w)
    v, y, r, c, chosen, w = (a.to("xpu") for a in (v, y, r, c, chosen, w))
    p = operators.triton_project_v2(v, r)
    e = operators.triton_estep_pose_search_v2(v, y, r, c)
    num, den = operators.triton_mstep_backproject_v2(y, chosen, c, particle_weights=w)
    torch.xpu.synchronize()
    errors = (
        harness.rel_l2_error(p.cpu(), expected_p),
        harness.rel_l2_error_real(e.cpu(), expected_e),
        harness.rel_l2_error(num.cpu(), expected_n),
        harness.rel_l2_error_real(den.cpu(), expected_d),
    )
    print(f"XPU D={box} relative L2 (projection, scores, numerator, denominator) {errors}")
    assert torch.equal(e.cpu().argmin(1), expected_e.argmin(1))
    assert all(error < 2e-4 for error in errors)


@pytest.mark.skipif(not getattr(torch, "xpu", None) or not torch.xpu.is_available(),
                    reason="Intel XPU required")
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_fused_xpu_polar_gather_at_hermitian_seams(ndim, interpolation):
    from triton_cryoem._polar_grid import _gather_half, _gather_half_triton

    gen = torch.Generator().manual_seed(91)
    x = torch.randn((2,) + (16,) * ndim, generator=gen)
    spectrum = torch.fft.rfftn(x, dim=tuple(range(1, ndim+1)))
    points = torch.randn(1031, ndim, generator=gen) * 10
    points[:6, 0] = torch.tensor([-.125, .125, 7.875, 8.125, -8.125, 16.])
    exact = _gather_half(spectrum, points, ndim, interpolation)
    actual = _gather_half_triton(spectrum.to("xpu"), points.to("xpu"), ndim, interpolation)
    assert actual is not None
    torch.testing.assert_close(actual.cpu(), exact, atol=4e-5, rtol=5e-6)


@pytest.mark.skipif(not getattr(torch, "xpu", None) or not torch.xpu.is_available(),
                    reason="Intel XPU required")
def test_xpu_q49_sampler_and_gradient_against_common_cpu_uniforms(monkeypatch):
    from benchmarks.cryoem.jitter4 import conditional
    from triton_cryoem.ab_initio import fourier_coordinates
    from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer

    g = torch.Generator().manual_seed(412)
    volume = torch.fft.rfftn(torch.randn(128, 128, 128, generator=g), norm="ortho") * .09
    raw = torch.fft.rfft2(torch.randn(2, 128, 128, generator=g), norm="ortho")
    ct = torch.tensor([13155., 16400., .27, .01969, 2.7e7, .07, 1.072, 0., 0.]).repeat(2, 1)
    noise = torch.rand(65, generator=g) + .7
    axis = torch.arange(-9.75, 10., .5)
    sh, lp = conditional.make_grid(torch.rand(2, 2, len(axis), generator=g), axis)
    grid_opts = dict(radius=8, n_rings=16, bandlimit=63, n_phi=256)
    frames = PolarRingGrid(128, **grid_opts).fibonacci_frames(256)
    original_rand = torch.rand

    def common_draw(*args, device=None, **kwargs):
        return original_rand(*args, **kwargs).to(device)

    def run(device):
        inputs = (volume, raw, ct, sh, lp, noise, frames)
        v, y, c, shifts, prior, var, views = (x.to(device) for x in inputs)
        grid = PolarRingGrid(128, device=device, **grid_opts)
        scorer = PolarRingScorer(v, views, grid, matrix_dtype=torch.float32)
        # Match random inputs across backends without changing the scores or sampler.
        with monkeypatch.context() as ctx:
            ctx.setattr(torch, "rand", common_draw)
            rot, post, ht = conditional.marginal_draw(
                scorer, y, c, shifts, prior, var, torch.Generator().manual_seed(823))
        coords = fourier_coordinates(128, 8, device=device)
        shells = coords.float().norm(dim=-1).round().long()
        result = conditional.accumulate(v, y, c, coords, shells, var, rot, post, ht, shifts)
        return tuple(x.cpu() for x in (rot, post, ht, *result))

    for expected, actual in zip(run("cpu"), run("xpu")):
        assert (expected - actual).norm() < 5e-5 * expected.norm().clamp_min(1e-12)

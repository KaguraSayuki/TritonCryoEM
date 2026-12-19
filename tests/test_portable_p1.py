"""Portable Q49 checkpoint compatibility, mode isolation and common-uniform replay."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.cryoem.repro10335.p1 import run_metal, run_portable as worker


def test_original_metal_checkpoint_and_device_isolation(tmp_path):
    p1 = SimpleNamespace(BATCH=128, SCHEDULE=((8, 512),), STEPS=600)
    common = dict(seed=10335061, source=str(tmp_path.resolve()), method="polar-q49-ht15",
                  batch=128, n=11402, views=((8, 512),), steps=600)
    path = tmp_path / "resume.pt"
    run_metal._checkpoint(path, config=common, step=480)

    def config(device):
        return worker._config(p1, tmp_path, common["seed"], 11402, device)

    assert worker._read_checkpoint(path, config("mps"), 600)["step"] == 480
    with pytest.raises(ValueError, match="completed"):
        worker._read_checkpoint(path, config("mps"), 480)
    with pytest.raises(ValueError, match="Mismatched"):
        worker._read_checkpoint(path, config("xpu"), 600)
    assert config("cuda")["split_synthesis"] is True
    xpu = config("xpu")
    worker._checkpoint(path, config=xpu, step=480)
    assert worker._read_checkpoint(path, config("xpu"), 600)["step"] == 480
    changed_mode = dict(xpu, deterministic_mode=0 if xpu["deterministic_mode"] else 2)
    for invalid in (config("cuda"), dict(xpu, seed=2), changed_mode):
        with pytest.raises(ValueError, match="Mismatched"):
            worker._read_checkpoint(path, invalid, 600)


def test_xpu_algorithm_setting_is_scoped_even_on_failure(monkeypatch):
    if not hasattr(torch, "xpu"):
        pytest.skip("This version of PyTorch has no XPU module")

    def fail(source, out, seed, device, stop, resume):
        assert device == "xpu"
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        raise ArithmeticError("fit aborted")

    monkeypatch.setattr(worker, "_fit", fail)
    before = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
        with pytest.raises(ArithmeticError, match="fit aborted"):
            worker.run(None, None, 12, device="xpu", deterministic=True)
        assert torch.get_deterministic_debug_mode() == 1
    finally:
        torch.set_deterministic_debug_mode(before)


def test_invalid_gpu_settings_fail_before_loading_inputs():
    with pytest.raises(ValueError, match="Expected"):
        worker.run(None, None, 12, device="cpu")
    for device in ("cuda", "mps"):
        with pytest.raises(ValueError, match="requires XPU"):
            worker.run(None, None, 12, device=device, deterministic=True)


@pytest.mark.parametrize("accelerator", ["xpu", "cuda"])
@pytest.mark.parametrize("radius", [8, 24])
def test_q49_sampler_and_gradient_against_common_cpu_uniforms(monkeypatch, accelerator, radius):
    if not getattr(torch, accelerator, None) or not getattr(torch, accelerator).is_available():
        pytest.skip(f"{accelerator} required")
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
    grid_opts = dict(radius=radius, n_rings=2*radius, bandlimit=63, n_phi=256)
    frames = PolarRingGrid(128, **grid_opts).fibonacci_frames(256)
    original_rand = torch.rand

    def common_draw(*args, device=None, **kwargs):
        return original_rand(*args, **kwargs).to(device)

    def run(device):
        inputs = (volume, raw, ct, sh, lp, noise, frames)
        v, y, c, shifts, prior, var, views = (x.to(device) for x in inputs)
        grid = PolarRingGrid(128, device=device, **grid_opts)
        rng = torch.Generator().manual_seed(823)
        # Match random inputs across backends without changing the scores or sampler.
        with monkeypatch.context() as ctx:
            ctx.setattr(torch, "rand", common_draw)
            if device == "cpu":
                scorer = PolarRingScorer(v, views, grid, matrix_dtype=torch.float32)
                draw = conditional.marginal_draw(scorer, y, c, shifts, prior, var, rng)
            else:
                draw = worker._sample(v, y, c, shifts, prior, var, views, grid, rng)
                assert all(a.device.type == "cpu" for a in draw)
        rot, post, ht = (t.to(device) for t in draw)
        coords = fourier_coordinates(128, radius, device=device)
        shells = coords.float().norm(dim=-1).round().long()
        adjoint = conditional.accumulate if device == "cpu" else worker._accumulate
        result = adjoint(v, y, c, coords, shells, var, rot, post, ht, shifts)
        return tuple(x.cpu() for x in (rot, post, ht, *result))

    for expected, actual in zip(run("cpu"), run(accelerator)):
        assert (expected - actual).norm() < 5e-5 * expected.norm().clamp_min(1e-12)

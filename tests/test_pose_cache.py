"""Small-batch checks for the compact V2 projection and particle layouts."""

import pytest
import torch

from triton_cryoem._pose_cache import PoseCacheV2
from triton_cryoem.ab_initio import _phase, evaluate_ctf, project_fourier, super_fibonacci_so3


GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton GPU")


def test_negative_projection_budget():
    with pytest.raises(ValueError, match="max_bytes"):
        PoseCacheV2(max_bytes=-1)


def _bank():
    generator = torch.Generator().manual_seed(17)
    volume = torch.randn(16, 16, 9, generator=generator, dtype=torch.complex64)
    return volume.cuda(), super_fibonacci_so3(4, device="cuda").contiguous()


@GPU
def test_compact_features_match_cartesian_ctf_and_center_shifts():
    volume, rotations = _bank()
    grid = PoseCacheV2().bind(volume, rotations, 6)
    particles = volume[:2]
    params = torch.tensor([[10500, 9100, .31, .0197, 2.7e7, .1, 1.8, 5, .02],
                           [8700, 10200, -.2, .0197, 2.7e7, .08, 1.4, 0, -.4]], device="cuda")
    shifts = torch.tensor([[.375, -.5], [-1.125, 2.]], device="cuda")
    coords = torch.stack((grid.kx, grid.ky), dim=-1)
    assert grid.KP == 128 and grid.K == 57
    torch.testing.assert_close(grid.flat, (grid.ky % grid.D) * 9 + grid.kx)
    packed = grid.pack(particles, params, shifts)
    observed = torch.complex(packed[:, 0, :grid.K], packed[:, 1, :grid.K])
    expected = particles.flatten(1)[:, grid.flat.long()] * _phase(coords, shifts, grid.D)
    torch.testing.assert_close(observed, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(packed[:, 2, :grid.K], evaluate_ctf(params.double(), coords, 16).float(),
                               atol=3e-5, rtol=3e-5)
    assert not packed[..., grid.K:].count_nonzero()
    plain = grid.pack(particles)
    assert (plain[:, 2, :grid.K] == 1).all()
    assert not plain[..., grid.K:].count_nonzero()


@GPU
@pytest.mark.parametrize("column,value", [(3, 0.), (4, -1.), (5, 1.1), (6, 1e-30),
                                          (7, -1.), (8, float("nan"))])
def test_ctf_guard_rejects_invalid_or_overflowing_parameters(column, value):
    volume, rotations = _bank()
    grid = PoseCacheV2().bind(volume, rotations, 6)
    params = torch.tensor([12000., 12500., .1, .0197, 2.7e7, .08, 1.34, 0., 0.],
                          device="cuda").repeat(3, 1)
    params[2, column] = value
    with pytest.raises(ValueError, match="CTF"):
        grid.pack(volume[:3], params)


@GPU
def test_projection_cache_is_bounded_and_invalidates_on_mutation():
    volume, rotations = _bank()
    grid = PoseCacheV2(max_bytes=2 * 2 * 128 * 4).bind(volume, rotations, 6)
    coords = torch.stack((grid.kx, grid.ky), dim=-1)
    first = grid.project(0, 2)
    actual = torch.complex(first[:, 0, :grid.K], first[:, 1, :grid.K])
    torch.testing.assert_close(actual, project_fourier(volume, rotations[:2], coords),
                               rtol=3e-6, atol=3e-6)
    assert not first[..., grid.K:].count_nonzero()
    second = grid.project(2, 4)
    assert grid.project(2, 4) is not second
    assert grid.bind(volume, rotations, 6).project(0, 2) is first
    assert grid.cached_bytes == grid.max_bytes
    assert (grid.hits, grid.misses) == (1, 3)
    volume.mul_(2)
    updated = grid.project(0, 2)
    torch.testing.assert_close(updated, first * 2)
    rotations[:2].copy_(rotations[2:])
    torch.testing.assert_close(grid.project(0, 2), second * 2)
    assert grid.bind(volume.clone(), rotations, 6).cached_bytes == 0
    with torch.inference_mode():
        grid.bind(volume.clone(), rotations, 6).project(0, 2)
        assert grid.cached_bytes == 0
    grid.bind(volume, rotations, 6)
    volume.resize_(8, 8, 5)
    with pytest.raises(ValueError, match="bind"):
        grid.project(0, 2)

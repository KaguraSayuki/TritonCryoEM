"""Check CSR gather against the independent CPU adjoint on one small disk."""
from functools import partial

import pytest
import torch

from triton_cryoem import refinement_v2 as ref
from triton_cryoem.ab_initio import (
    _backproject_torch, _unit_ctf, fourier_coordinates, super_fibonacci_so3,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GPU required")
@pytest.mark.parametrize("wide,centered", [(False, False), (True, False), (True, True)])
def test_mstep_precision(monkeypatch, wide, centered):
    d, r, n = 32, 14, 19
    coords = fourier_coordinates(d, r)
    x, y = coords.T
    flat = (y % d)*(d//2+1) + x
    rng = torch.Generator().manual_seed(481)
    obs = torch.randn(n, d, d//2+1, dtype=torch.complex64, generator=rng)
    rotations = super_fibonacci_so3(n)
    rotations[0] = torch.eye(3)
    mass = torch.linspace(0., 1., n)
    precision = torch.rand(d*(d//2+1), generator=rng)
    precision[0] = 0.
    root = (mass.double()[:, None]*precision[flat].double()).sqrt()
    target = _backproject_torch(obs.flatten(1)[:, flat].to(torch.complex128)*root,
                                root, rotations.double(), coords, d)
    if wide or centered:
        original = ref._brick_gather_v2

        class Configured:
            def __getitem__(self, grid):
                return partial(original[grid], WIDE_ACC=wide, LOCAL_TENT=centered)

        monkeypatch.setattr(ref, "_brick_gather_v2", Configured())

    result = ref._backproject_source_whitened_v2(
        obs.cuda(), precision.cuda(), rotations.cuda(), _unit_ctf(n, "cuda"), mass.cuda(), r)
    for actual, reference in zip(result, target):
        error = (actual.cpu()-reference).norm()/reference.norm()
        assert error < (4e-7 if centered else 2e-6)
        opposite = (-torch.arange(d, device=actual.device)) % d
        plane = actual[..., 0]
        torch.testing.assert_close(plane, plane[opposite][:, opposite].conj(), atol=0., rtol=0.)
    assert result[1].min() >= 0.

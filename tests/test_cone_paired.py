"""Paired local-cone scores preserve the order and value of every hypothesis."""

import math

import pytest
import torch

from benchmarks.cryoem.benchmark_cone_paired import make_batch
from triton_cryoem.ab_initio import evaluate_ctf, project_fourier
from triton_cryoem.refinement_v2 import (
    _cone_shift_pairs, build_shift_stencil, triton_estep_local_cone,
)


def test_pair_ids_cover_shuffled_stencil_once():
    offsets = build_shift_stencil(2, 0.75).roll(7, dims=0)
    plan = _cone_shift_pairs(offsets)
    pos, neg = plan[:-1].chunk(2)
    assert len(pos) == 16
    assert torch.equal(plan[plan >= 0].sort().values, torch.arange(len(offsets)))
    assert torch.equal(offsets[pos[pos >= 0]], -offsets[neg[neg >= 0]])
    assert not offsets[plan[-1]].any()


def test_non_pairable_stencils_use_direct_path():
    offsets = build_shift_stencil(1, 0.5)
    assert _cone_shift_pairs(offsets[:1]) is None
    assert _cone_shift_pairs(offsets[1:]) is None
    offsets[1] = offsets[2]
    assert _cone_shift_pairs(offsets) is None
    offsets[1] = torch.tensor([0.5, 1e-7])
    assert _cone_shift_pairs(offsets) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("half_width", [1, 2])
def test_cone_paired_against_direct_and_fp64(half_width):
    d0 = 128
    vol, y, base, shifts, params, cone, offsets, kx, ky, w = make_batch(2, 64, half_width)
    cone, offsets = cone[:5], offsets.roll(3, dims=0)
    args = (vol, y, base, shifts, params, cone, offsets, kx, ky, w)
    direct = triton_estep_local_cone(*args, d0=d0, paired_shifts=False)
    paired = triton_estep_local_cone(*args, d0=d0)
    torch.testing.assert_close(paired, direct, atol=1e-5, rtol=2e-6)
    assert paired.shape == (len(y), len(cone), len(offsets))

    # Form the residual independently before squaring, with FP64 trilinear
    # sampling, FP64 CTF, and one phase for the sum of both translations.
    coords = torch.stack((kx, ky), dim=1).double()
    ctf = evaluate_ctf(params.double(), coords, d0)
    rotations = (base.double()[:, None] @ cone.double()).flatten(0, 1)
    sampled = project_fourier(vol.to(torch.complex128), rotations, coords)
    sampled = sampled.view(len(y), len(cone), len(kx))
    total = shifts.double()[:, None, :] + offsets.double()
    phase = (total.flip(-1) @ coords.T) * (-2 * math.pi / d0)
    pred = sampled[:, :, None] * (ctf[:, None, :] * torch.exp(1j * phase))[:, None]
    reference = ((y[:, None, None] - pred).abs().square() * w).sum(-1)
    torch.testing.assert_close(paired.double(), reference, atol=1e-5, rtol=2e-5)

    # In-place changes must invalidate any earlier pairing.
    offsets[0, 0] += 0.01
    fallback = triton_estep_local_cone(*args, d0=d0, paired_shifts=True)
    assert torch.equal(fallback, triton_estep_local_cone(*args, d0=d0, paired_shifts=False))

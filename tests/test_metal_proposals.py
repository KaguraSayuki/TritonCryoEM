"""Packed translations, posterior reduction, point-group NMS and protocol checks."""
import itertools
import math

import numpy as np
import pytest
import torch

from triton_cryoem import ab_initio as ab
from triton_cryoem.metal.pose import ShiftProposals, diverse_indices
from triton_cryoem.symmetry import build_point_group

gpu = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")


def test_packing_does_not_rescale_prior_or_pad():
    pos = torch.arange(24.).reshape(3, 4, 2)
    pack = ShiftProposals(pos, [2, 4, 1], marginal=True)
    rows, ptr, offsets, logp = pack.pack(torch.tensor([2, 0, 2]), .375)
    assert ptr.tolist() == [0, 1, 3, 4] and rows.tolist() == [0, 1, 1, 2]
    torch.testing.assert_close(offsets, pos[[2, 0, 0, 2], [0, 0, 1, 0]] * .375)
    torch.testing.assert_close(logp[1:3], (-pos[0, :2].square().sum(1) / 200).log_softmax(0))
    assert logp[0] == logp[-1] == 0
    for bad in ([1, 1, 0], [1, 1, 5], [1., 1., 1.]):
        with pytest.raises(ValueError):
            ShiftProposals(pos, bad)


@gpu
@pytest.mark.parametrize("marginal", [False, True])
@pytest.mark.parametrize("chunk", [2, 40])
def test_packed_energy_against_explicit_double_residuals(marginal, chunk):
    g = torch.Generator().manual_seed(373)
    d, n = 24, 5
    v = torch.fft.rfftn(torch.randn(d, d, d, generator=g), norm="ortho")
    c = ab.fourier_coordinates(d, 9)[1::2]
    r = ab.super_fibonacci_so3(21)
    y = torch.randn(n, len(c), generator=g, dtype=torch.complex64)
    ct = torch.randn(n, len(c), generator=g)
    w = torch.rand(len(c), generator=g)
    pos = torch.randn(n, 9, 2, generator=g) * 7.
    counts = [1, 4, 7, 8, 9]
    ids = torch.tensor([2, 0, 3, 4, 1])
    bank = ShiftProposals(pos, counts, marginal=marginal)
    gpu_in = [z.contiguous().to("mps") for z in (v, y, c, ct, r)]
    scale, temp = .375, .93
    out = bank.search(*gpu_in, ids, d, 4, chunk, w.to("mps"), scale=scale, temperature=temp)
    assert out["diagnostics"]["translation_count"] == sum(counts)
    proj = ab.project_fourier(v.cdouble(), r.double(), c)
    for i, j in enumerate(ids.tolist()):
        raw = pos[j, :counts[j]].double()
        shifts = raw * scale
        argument = (2 * math.pi / d) * (shifts @ c.double().flip(-1).T)
        obs = y[i].cdouble() * torch.exp(1j * argument)
        residual = (obs[:, None] - proj * ct[i]).abs().square()
        cost = (residual * w).sum(-1)
        if marginal:
            t = (y[i].cdouble().abs().square() * w).mean() * temp
            prior = (-raw.square().sum(1) / 200).log_softmax(0)
            logits = prior[:, None] - cost / t
            val, sel = -t * torch.logsumexp(logits, 0), logits.argmax(0)
        else:
            val, sel = cost.min(0)
        expected, idx = val.topk(4, largest=False)
        torch.testing.assert_close(out["scores"][i].cpu(), expected.float(), atol=.0001, rtol=2.e-6)
        torch.testing.assert_close(out["indices"][i].cpu(), idx)
        torch.testing.assert_close(out["shifts"][i].cpu(), shifts[sel[idx]].float())


@gpu
def test_diversity_respects_group_and_backfills():
    angles = torch.deg2rad(torch.tensor([0., 5., 180., 33., 98., 145.]))
    z = torch.zeros_like(angles)
    c, s = angles.cos(), angles.sin()
    r = torch.stack((c, -s, z, s, c, z, z, z, z+1), 1).view(1, -1, 3, 3).to("mps")
    assert diverse_indices(r, 3, 15.).tolist() == [[0, 2, 3]]
    assert diverse_indices(r, 3, 15., build_point_group("D2")).tolist() == [[0, 3, 4]]
    assert diverse_indices(r[:, :2], 2, 15.).tolist() == [[0, 1]]


@gpu
def test_hard_bank_matches_rectangular_search_and_clean_match():
    from triton_cryoem.metal.refine import bank_search
    g = torch.Generator().manual_seed(911)
    d, n = 20, 4
    v = torch.fft.rfftn(torch.randn(d, d, d, generator=g), norm="ortho")
    c = ab.fourier_coordinates(d, 8)
    c = c[c.square().sum(1) > 0]
    r = ab.super_fibonacci_so3(9)
    pos = torch.randn(n, 8, 2, generator=g) * 3.
    ct = torch.randn(n, len(c), generator=g)
    y = ab.project_fourier(v, r[:n], c) * ct * ab._phase(c, pos[:, 2], d).conj()
    inp = [z.contiguous().to("mps") for z in (v, y, c, ct, r)]
    w = torch.ones(len(c), device="mps")
    got = ShiftProposals(pos, [8] * n).search(*inp, torch.arange(n), d, 3, 5, w)
    ref = bank_search(*inp, pos.to("mps"), d, 3, 5, w)
    torch.testing.assert_close(got["scores"], ref["scores"], atol=5.e-5, rtol=1.e-6)
    torch.testing.assert_close(got["indices"], ref["indices"])
    torch.testing.assert_close(got["shifts"], ref["shifts"])
    assert got["scores"][:, 0].min() >= 0 and got["scores"][:, 0].max() < 1.e-7
    assert got["indices"][:, 0].tolist() == list(range(n))

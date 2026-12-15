"""CPU-only checks for the Stage0 proposal and the global E-step."""

import json
import math

import pytest
import torch

from triton_cryoem.class2d import PolarClass2D, adaptive_shift_grid
from triton_cryoem.cnn_center import ShiftProposalCNN
from triton_cryoem.coarse_center import sphere_projection, translation_proposals
from triton_cryoem.polar_ring_fft import PolarRingGrid


def _particles():
    d = 128
    ky, kx = torch.meshgrid(torch.fft.fftfreq(d) * d, torch.arange(65).float(), indexing="ij")
    r = torch.hypot(kx, ky)
    offsets = torch.tensor([[0., 0.], [0., 0.], [-12., 12.], [8., -12.]])
    refs = sphere_projection(math.pi * r * torch.tensor([44., 24.])[:, None, None] / d)
    phase = (-2 * math.pi / d) * (offsets[:, 0, None, None] * ky + offsets[:, 1, None, None] * kx)
    observations = -refs[0] * torch.polar(torch.ones_like(phase), phase)
    band = (r > 0) & (r <= 9)
    coord = torch.stack((kx[band], ky[band]), 1)
    return observations, refs.to(torch.complex64), band, coord, offsets


def _propose(y, coord, cnn):
    axis = torch.arange(-32., 33., 4.)
    return translation_proposals(y, -torch.ones_like(y.real), coord, torch.full((65,), .001),
                                 box_size=128, pixel_size=1., diameter_angstrom=44.,
                                 sigma_px=10., grid=torch.cartesian_prod(axis, axis), cnn=cnn)


@torch.no_grad()
def test_cnn_anchor_and_wrong_anchor_in_full_global_search():
    obs, refs, band, coord, truth = _particles()
    info, diag = _propose(obs[:, band], coord, ShiftProposalCNN())
    assert diag["cnn_side"] == 32 and diag["scored_samples"] == 53
    assert info["proposed"].all()
    torch.testing.assert_close(info["anchor"], truth, rtol=0, atol=.1)
    # Deliberately place one fine block on the wrong side of the detector.
    centers = info["anchor"][2:].clone()
    centers[0] *= -1
    shifts, lp, _ = adaptive_shift_grid(centers, torch.zeros(2, dtype=torch.bool), refine=True)
    assert shifts.shape == (2, 361, 2)
    torch.testing.assert_close(lp.exp().sum(1), torch.ones(2))
    assert ((shifts[:, -81:] == truth[2:, None]).all(-1).any(1)).tolist() == [False, True]
    grid = PolarRingGrid(128, radius=9, n_rings=18, n_phi=64, bandlimit=15,
                         device="cpu", dtype=torch.float32)
    model = PolarClass2D(refs, grid=grid, matrix_dtype=torch.float32)
    _, rows = model.score_online_lse(obs[2:], shifts=shifts, shift_log_prior=lp,
                                    weights=1000., ctf=-torch.ones(2, 18, 64),
                                    shift_chunk_size=64, topk=1, return_pose_marginals=True)
    assert rows.logsumexp(1).argmax(1).tolist() == [0, 0]
    best = rows.logsumexp(2).argmax(1)
    torch.testing.assert_close(shifts[torch.arange(2), best], truth[2:])


@torch.no_grad()
def test_cnn_flat_fallback_and_matched_filter_limit():
    obs, _, band, coord, _ = _particles()
    net = ShiftProposalCNN()
    zero, _ = _propose(torch.zeros_like(obs[:, band]), coord, net)
    assert not zero["proposed"].any() and not zero["anchor"].any()
    net.radial[1].zero_()
    # A weaker signal also checks the probability scale away from saturation.
    y = obs[:, band] * .06
    baseline, _ = _propose(y, coord, None)
    actual, _ = _propose(y, coord, net)
    for key in baseline:
        torch.testing.assert_close(actual[key], baseline[key], rtol=1e-4, atol=2e-5)
    net.readout.zero_()
    flat, _ = _propose(obs[:, band], coord, net)
    assert not flat["anchor"].any() and not flat["proposed"].any()


def test_cnn_weight_roundtrip_and_backward():
    obs, refs, band, coord, _ = _particles()
    use = coord.norm(dim=1).round() <= 5
    y, target = obs[:, band][:, use], refs[0, band].real[use]
    state = torch.random.get_rng_state()
    net = ShiftProposalCNN()
    assert torch.equal(state, torch.random.get_rng_state())
    assert sum(p.numel() for p in net.parameters()) == 16
    logits = net(y, -torch.ones_like(y.real), coord[use], target, torch.ones_like(y.real))
    logits.square().mean().backward()
    for p in net.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    payload = json.loads(json.dumps(net.export_weights()))
    assert ShiftProposalCNN(payload).export_weights() == payload
    for invalid in ({}, dict(payload, radial=[[1.]]),
                    dict(payload, readout=[[float("nan")] * 3] * 2)):
        with pytest.raises(ValueError):
            ShiftProposalCNN(invalid)

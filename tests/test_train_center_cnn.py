"""One tiny CPU training batch, with an independently sampled validation stack."""
import json
import math

import numpy as np
import pytest
import torch

from triton_cryoem.cnn_center import ShiftProposalCNN
from triton_cryoem.coarse_center import sphere_projection
from triton_cryoem.legacy.train_center_cnn import (
    CenterGeometry, blind_center_step, center_batches, center_step, main, prepare_source, read_manifest,
)


def _source(path, split, d, pixel, diameter_px, real):
    truth = torch.tensor([[0., 0.], [0., 0.], [1.5, -2.], [-3., 1.]])
    y, x = torch.meshgrid(torch.fft.fftfreq(d)*d, torch.arange(d//2+1).float(), indexing="ij")
    signal = sphere_projection(math.pi * diameter_px * torch.hypot(y, x) / d)
    phase = (-2j*math.pi/d) * (truth[:, 0, None, None]*y + truth[:, 1, None, None]*x)
    spectra = -signal * torch.exp(phase)
    if real:
        images = torch.fft.fftshift(torch.fft.irfft2(spectra), dim=(-2, -1))
        arrays = dict(images=images, ctf=-torch.ones_like(spectra.real))
    else:
        params = torch.tensor([[0., 0., 0., .02, 0., 1., pixel, 0., 0.]])
        arrays = dict(spectra=spectra, ctf=params.expand(len(truth), -1))
    arrays.update(noise=torch.full((d//2+1,), .01), shifts_yx=truth*pixel if real else truth)
    source = dict(group=split, split=split, pixel_size=pixel, diameter_angstrom=diameter_px*pixel,
                  sigma_px=3., shift_unit="angstrom" if real else "px")
    for key, value in arrays.items():
        source[key] = f"{split}_{key}.npy"
        np.save(path / source[key], value.numpy())
    return source


def test_cross_geometry_training_and_export(tmp_path):
    sources = [_source(tmp_path, "train", 64, 1.25, 32, False),
               _source(tmp_path, "valid", 96, 1.4, 20, True)]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(sources=sources)))
    out = tmp_path / "checkpoints"
    args = ["--manifest", str(path), "--output", str(out), "--epochs", "1", "--batch-size", "4"]
    main(args)
    payload = json.loads((out/"weights.json").read_text())
    assert payload != ShiftProposalCNN().export_weights()
    net = ShiftProposalCNN(payload)
    train, valid = map(prepare_source, read_manifest(path))
    assert train[0].score_shell < 5 < valid[0].score_shell
    torch.testing.assert_close(train[-1], valid[-1])
    batches = list(center_batches([train, valid], 4, shuffle=True, seed=7)(0))
    assert {batch[0].box_size for batch in batches} == {64, 96}
    with torch.no_grad():
        loss, n, metrics = center_step(net, valid)
    assert loss.isfinite() and n == 4 and 0 <= metrics["coverage"] <= 1
    main(args + ["--resume"])  # No additional optimizer steps.
    assert json.loads((out/"weights.json").read_text()) == payload


def test_blind_crop_likelihood_is_normalized_and_uses_full_period():
    geo = CenterGeometry.from_source(32, dict(
        pixel_size=1., diameter_angstrom=16., sigma_px=3., step_px=4,
        extent_px=8, score_shell=2, fit_radius=3.))
    coord = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    target = torch.tensor([1., .8, .4])
    ctf = torch.ones(1, 3)
    model = ShiftProposalCNN()
    obs = torch.tensor([[1.+.1j, .8-.1j, .2+.1j]])

    def evaluate(y):
        return blind_center_step(model, (geo, coord, target, y, ctf, ctf))

    flat, _, metrics = evaluate(obs * 0.)
    assert flat.item() == pytest.approx(math.log(64))
    assert metrics["gain_nats"].item() == pytest.approx(0., abs=1e-6)
    loss, n, _ = evaluate(obs)
    assert n == 1 and loss < flat
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    # Sum the probability of the zero crop over every cyclic shift of the image.
    axis = torch.arange(8).float() * 4
    xy = torch.cartesian_prod(axis, axis)
    phase = torch.exp((-2j*math.pi/32) * (xy @ coord.T))
    with torch.no_grad():
        probs = torch.stack([(-evaluate(obs*p)[0]).exp() for p in phase])
    torch.testing.assert_close(probs.sum(), torch.tensor(1.))


def test_physical_interpolation_and_fourier_scale_invariance():
    net = ShiftProposalCNN().double()
    with torch.no_grad():
        net.radial[0].copy_(torch.linspace(.65, 1.35, net.knots))
    k = torch.tensor([[1., 1.], [2., -1.], [3., 1.]], dtype=torch.float64)
    y = torch.tensor([[1+.2j, -2-.7j, .4+1j]], dtype=torch.complex128)
    ctf = torch.tensor([[-1., .5, -.8]], dtype=torch.float64)
    target = torch.tensor([.7, .4, .2], dtype=torch.float64)
    p = torch.ones_like(ctf)
    a = net(y, ctf, k, target, p, side=16, diameter_fraction=.4)
    b = net(y*3, ctf, k*2, target*3, p/9, side=32, diameter_fraction=.2)
    torch.testing.assert_close(a, b[:, :16, :16], rtol=1e-10, atol=1e-10)


def test_reject_incompatible_grids_and_label_range(tmp_path):
    source = _source(tmp_path, "train", 64, 1.25, 32, False)
    with pytest.raises(ValueError, match="grid"):
        CenterGeometry.from_source(64, dict(source, step_px=7))
    for key in ("spectra", "ctf", "noise", "shifts_yx"):
        source[key] = str(tmp_path / source[key])
    with pytest.raises(ValueError, match="extent"):
        prepare_source(dict(source, extent_px=2, step_px=1))

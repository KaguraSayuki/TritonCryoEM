"""CPU regression tests for the Stage0 centroid feedback loop."""

import torch

from triton_cryoem.class2d import (
    box_outer_window, centroid_probe_kernels, class_center_shift, stable_class_center_shift,
)


def _wide(d=128, dtype=torch.float32):
    return box_outer_window(d, inner_fraction=.55, outer_fraction=.70, dtype=dtype)


def test_shifted_double_peak_contracts_instead_of_drifting():
    rho = torch.zeros(1, 128, 128)
    rho[0, 64, [47, 83]] = 1.  # Symmetric pair at +/-18 shifted right by 1.
    local = box_outer_window(128, inner_fraction=17.5 / 64, outer_fraction=25 / 64)
    old = class_center_shift(rho, local, positive_centroid=True)
    assert 1.38 < 1 + old[0, 1] < 1.40
    kernels = centroid_probe_kernels(_wide())
    delta, info = stable_class_center_shift(rho, kernels)
    torch.testing.assert_close(delta, torch.tensor([[0., -1.]]))
    assert info["applied"].all() and info["gain_bound"].item() == 0.
    again, _ = stable_class_center_shift(rho.roll(-1, -1), kernels)
    assert not again.any()


def test_unstable_edge_flat_and_empty_are_rejected_before_clipping():
    rho = torch.zeros(3, 128, 128)
    rho[0, 64, [26, 104]] = 1.  # +/-39 shifted right into the taper.
    rho[1].fill_(1.)
    delta, info = stable_class_center_shift(rho, centroid_probe_kernels(_wide()))
    assert info["raw_px"][0].norm() > 4 and info["gain_bound"][0] > 1
    assert torch.isfinite(info["raw_px"]).all() and torch.isfinite(info["gain_bound"]).all()
    assert not info["trusted"].any() and not info["applied"].any() and not delta.any()


def test_linear_positive_mass_deadband_and_vector_clip():
    rho = torch.zeros(3, 128, 128)
    rho[0, 64, [54, 84, 70]] = torch.tensor([2., 1., -50.])
    rho[1, 64, 64:66] = 1.
    rho[2, 70, 72] = 1.
    delta, info = stable_class_center_shift(rho, centroid_probe_kernels(_wide()))
    assert info["trusted"].all() and info["applied"].tolist() == [False, False, True]
    torch.testing.assert_close(info["raw_px"], torch.tensor([[0., 0.], [0., -.5], [-6., -8.]]))
    torch.testing.assert_close(delta, torch.tensor([[0., 0.], [0., 0.], [-2.4, -3.2]]))


def test_reversed_probe_kernels_match_explicit_density_rolls():
    rho = torch.randn(3, 64, 64, generator=torch.Generator().manual_seed(43), dtype=torch.float64)
    window = _wide(64, rho.dtype)
    axis = torch.arange(64, dtype=rho.dtype) - 32
    reference = []
    for step in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        mass = rho.roll(step, (-2, -1)).clamp_min(0) * window
        reference.append(torch.stack((mass.sum((1, 2)), mass.sum(2) @ axis, mass.sum(1) @ axis), 1))
    kernels = centroid_probe_kernels(window)
    actual = rho.clamp_min(0).flatten(1) @ kernels.T
    torch.testing.assert_close(actual, torch.cat(reference, 1), rtol=1e-11, atol=1e-10)

"""Detector frame consistency after a signed template translation."""

import math

import torch

from triton_cryoem.class2d import adaptive_shift_grid, transport_class_centers
from triton_cryoem.polar_ring_fft import PolarRingGrid


def test_translated_class_preserves_the_forward_phase():
    dtype = torch.float64
    g = PolarRingGrid(128, radius=9, n_phi=256, n_rings=6, bandlimit=63,
                      dtype=dtype, device="cpu")
    alpha = torch.tensor([0, 19, 64, 117, 128, 192, 235])
    samples = torch.stack((torch.zeros_like(alpha), alpha, torch.ones_like(alpha)), 1)
    shifts = torch.tensor([[7., -4.]], dtype=dtype).expand(len(alpha), 2)
    delta = torch.tensor([[1.25, 3.5]], dtype=dtype)
    shifted = transport_class_centers(shifts, delta, samples[:, None].double(), g.n_phi)

    def phase(yx):
        return torch.exp((-2j * math.pi / 128) * (g.coords @ yx.flip(0)))

    template = phase(delta.new_tensor([2., -5.])) + .68 * phase(delta.new_tensor([4.5, 8.]))
    moved = template * phase(delta[0])
    for angle, s0, s1 in zip(alpha, shifts, shifted):
        expected = template.roll(-int(angle), -1) * phase(s0)
        actual = moved.roll(-int(angle), -1) * phase(s1)
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)


def test_joint_pose_expectation_and_fine_grid_transport():
    means = torch.tensor([[1., 0.], [0., 0.], [4., -5.]])
    # Class 0 translates right, class 1 down. The second particle mixes two
    # classes and the third has a 180-degree ambiguity within class 0.
    translations = torch.tensor([[0., 4.], [2., 0.]])
    samples = torch.tensor([[[0, 64, .5], [0, 64, .5]],
                            [[0, 0, .25], [1, 0, .75]],
                            [[0, 0, .5], [0, 128, .5]]])
    original = means.clone()
    centers = transport_class_centers(means, translations, samples, 256)
    torch.testing.assert_close(means, original)
    torch.testing.assert_close(centers, torch.tensor([[5., 0.], [-1.5, -1.], [4., -5.]]))
    offsets = torch.zeros(len(means), dtype=torch.bool)
    old, _, _ = adaptive_shift_grid(means, offsets, refine=True)
    new, lp, _ = adaptive_shift_grid(centers, offsets, refine=True)
    assert old[0, -81:, 0].max() == 4 and new[0, -81:, 0].max() == 10
    assert new.shape[1] == 361
    # The analytic prior stays centered at zero even as the fine grid moves.
    expected = -new.square().sum(-1) / 200
    expected[:, -81:] -= math.log(9)
    torch.testing.assert_close(lp, expected.log_softmax(1))

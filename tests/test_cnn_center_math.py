"""Independent CPU checks of the variable-CTF CNN before priors or cropping."""

import math

import torch

from triton_cryoem.cnn_center import ShiftProposalCNN


def _inputs():
    axis = torch.arange(-5, 6, dtype=torch.float64)
    coord = torch.cartesian_prod(axis[5:], axis)
    shell = coord.norm(dim=1).round()
    coord = coord[(shell > 0) & (shell <= 5)]
    x, y = coord.T
    r2 = x.square() + y.square()
    a = x.new_tensor([[0.17], [0.28]])
    ctf = (a * r2 + 0.035 * (x.square() - y.square()) + 0.061 * x * y).sin()
    precision = 1 / (1 + a * r2)
    target = (-0.065 * r2).exp()
    obs = torch.exp(-1j * (a * x + 0.37 * y)) + 0.3 * torch.exp(1j * (x - a * y))
    return obs, ctf, coord, target, precision


def test_logits_match_direct_phase_and_dense_solve():
    obs, ctf, coord, target, precision = _inputs()
    x, y = coord.T
    shapes = 0.2 * target[:, None] * torch.stack((x*x - y*y, 2*x*y), 1) / (x*x + y*y)[:, None]
    weight = precision * torch.where(x == 0, 1., 2.)
    exposure = weight * ctf.square()
    b = (exposure * target) @ shapes
    gram = torch.eye(2, dtype=x.dtype) + shapes.T @ (exposure[..., None] * shapes)
    assert b.abs().min() > 1e-4 and gram[:, 0, 1].abs().min() > 1e-4
    axis = torch.arange(32, dtype=x.dtype)
    shifts = torch.cartesian_prod(axis, axis)
    phase = torch.exp((2j * math.pi / 32) * (shifts.flip(1) @ coord.T))
    terms = (obs[:, None] * phase).real * (weight * ctf)[:, None]
    residual = terms @ shapes - b[:, None]
    solved = torch.linalg.solve(gram, residual.transpose(1, 2)).transpose(1, 2)
    expected = terms @ target + 0.5 * (residual * solved).sum(-1)
    actual = ShiftProposalCNN().double()(obs, ctf, coord, target, precision, side=32)
    torch.testing.assert_close(actual, expected.reshape(-1, 32, 32), rtol=1e-7, atol=1e-7)


@torch.no_grad()
def test_periodic_translation_before_and_after_weight_perturbation():
    obs, ctf, coord, target, precision = _inputs()
    net = ShiftProposalCNN().double()
    dy, dx = -7, 11
    shifted = obs * torch.exp((-2j * math.pi / 32) * (coord @ coord.new_tensor([dx, dy])))
    generator = torch.Generator().manual_seed(712)
    for perturb in (False, True):
        if perturb:
            for param in net.parameters():
                param.add_(torch.randn(param.shape, dtype=param.dtype, generator=generator), alpha=0.03)
        reference = net(obs, ctf, coord, target, precision, side=32)
        actual = net(shifted, ctf, coord, target, precision, side=32)
        expected = reference.roll((dy, dx), dims=(-2, -1))
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

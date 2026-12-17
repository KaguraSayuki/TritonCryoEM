"""Numerical checks for the optional radial translation refinement."""
import math

import pytest
import torch

from triton_cryoem.ab_initio import fourier_coordinates
from triton_cryoem.coarse_center import fit_coarse_filter, sphere_projection
from triton_cryoem.protein_size import size_search_weight
from triton_cryoem.radial_center import refine_radial_centers

GEOMETRY = dict(box_size=64, pixel_size=1., diameter_angstrom=16., sigma_px=5.)


def particles():
    c = fourier_coordinates(64, 9)
    c = c[c.square().sum(1) > 0]
    r = c.float().norm(dim=-1)
    offsets = torch.tensor([[0., 0.], [0., 0.], [4., -8.], [-8., 4.], [2., 6.], [-2., -6.]])
    ct = torch.cos(.18 * r.square() + torch.arange(len(offsets))[:, None] / 8)
    amp = sphere_projection(math.pi * 16 * r / 64)
    phases = (-2 * math.pi / 64) * offsets.flip(1) @ c.float().T
    return ct * amp * torch.exp(1j * phases), ct, c, torch.full((33,), .0001), offsets


def test_independent_complex_e_and_m_steps():
    y, ctf, c, noise, _ = particles()
    # Keep the distribution broad enough to distinguish E[phase] from
    # phase(E[shift]). No real-pair packing or one-hot pooling in this check.
    noise.fill_(.04)
    y = y * .8
    fit = refine_radial_centers(y, ctf, c, noise, iterations=2,
                                return_posterior=True, **GEOMETRY)
    target, weights, _ = fit_coarse_filter(y, ctf, c, noise, **GEOMETRY)
    grid = fit["grid"].double()
    angle = (2 * math.pi / 64) * grid.flip(1) @ c.double().T
    align = torch.exp(1j * angle)
    prior = -grid.square().sum(1) / 50
    radius = c.double().norm(dim=1)
    nu = noise[radius.round().long()].double()
    images = y.to(torch.complex128)
    ct = ctf.double()

    def posterior(active, precision):
        value = (images * ct * active * precision) @ align.T
        return (2 * value.real + prior).softmax(1)

    p = posterior(target * (radius <= 6), weights)
    translated = (images * (p.to(align.dtype) @ align)).real
    bins = (2 * radius).round()
    updated = torch.zeros_like(radius)
    signal = torch.zeros_like(radius)
    for b in bins.unique():
        j = bins == b
        exposure = ct[:, j].square()
        power = (images[:, j].abs().square() - nu[j]).sum() / exposure.sum()
        signal[j] = power.clamp_min(0)
        value = (weights[:, j] * ct[:, j] * translated[:, j]).sum()
        value /= (weights[:, j] * exposure).sum() + 1.e-8
        limit = power.clamp_min(0).sqrt()
        updated[j] = value.clamp(-limit, limit)
    residual = torch.maximum(signal - updated.square(), .1 * signal)
    taper = size_search_weight(radius, diameter_angstrom=16., box_angstrom=64.)
    final = posterior(updated * (radius <= 7), taper / (nu + ct.square() * residual))
    torch.testing.assert_close(fit["profile"].double(), updated * (radius <= 7), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fit["posterior"].double(), final, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(fit["mean"].double(), final @ grid, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda", "xpu"])
def test_recover_yx_offsets_and_normalization(device):
    backend = torch.backends.mps if device == "mps" else getattr(torch, device, None)
    if device != "cpu" and (backend is None or not backend.is_available()):
        pytest.skip(f"{device} is unavailable")
    y, ct, c, noise, true = particles()
    fit = refine_radial_centers(y, ct, c, noise, iterations=5, device=device,
                                return_posterior=True, **GEOMETRY)
    p, grid = fit["posterior"], fit["grid"]
    assert len(grid) == len(grid.unique(dim=0))
    assert (grid.square().sum(1) <= 350).all()
    torch.testing.assert_close(p.sum(1), torch.ones(len(y)), rtol=0., atol=2.e-6)
    torch.testing.assert_close(fit["mean"], p @ grid, rtol=0., atol=2.e-5)
    torch.testing.assert_close(fit["mean"], true, rtol=0., atol=.1)


def test_zero_ctf_retains_prior():
    y, ct, c, noise, _ = particles()
    out = refine_radial_centers(y, ct.zero_(), c, noise, iterations=3,
                                return_posterior=True, **GEOMETRY)
    prior = (-out["grid"].square().sum(1) / 50).softmax(0)
    torch.testing.assert_close(out["posterior"], prior.expand(len(y), -1))
    torch.testing.assert_close(out["mean"], torch.zeros_like(out["mean"]), atol=1e-6, rtol=0.)
    assert "posterior" not in refine_radial_centers(y, ct, c, noise, iterations=1, **GEOMETRY)


@pytest.mark.parametrize("case", ["noise", "missing", "dc", "conjugate", "duplicate", "nan", "count"])
def test_invalid_inputs(case):
    y, ct, c, noise, _ = particles()
    if case == "noise":
        noise[2] = 0.
    elif case == "missing":
        noise = noise[:5]
    elif case == "dc":
        c[0] = 0
    elif case == "conjugate":
        c[0] = torch.tensor([0, -1])
    elif case == "duplicate":
        c[0] = c[1]
    elif case == "nan":
        y[0, 1] = float("nan")
    with pytest.raises(ValueError):
        refine_radial_centers(y, ct, c, noise, iterations=0 if case == "count" else 1, **GEOMETRY)


@pytest.mark.parametrize("sigma", [1.e-300, .25, 20., 1.e300])
def test_symmetric_grid_on_box_not_divisible_by_four(sigma):
    c = fourier_coordinates(34, 5)
    c = c[c.square().sum(1) > 0]
    zeros = torch.zeros(1, len(c))
    result = refine_radial_centers(zeros.to(torch.complex64), zeros, c, torch.ones(18),
                                   box_size=34, pixel_size=1., diameter_angstrom=16.,
                                   sigma_px=sigma, iterations=2)
    assert (result["grid"].abs() < 17).all()
    torch.testing.assert_close(result["mean"], torch.zeros(1, 2), atol=1e-6, rtol=0.)

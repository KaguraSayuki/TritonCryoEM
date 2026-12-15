"""Parity folding for arbitrary angular weights, including nonsymmetric CTF."""
import pytest
import torch

from triton_cryoem.class2d import PolarClass2DNormal, scorer_from_2d_templates
from triton_cryoem.polar_ring_fft import PolarRingGrid, _cartesian_polar_products


def _case(device, d, angles):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU required")
    dtype = torch.float64 if device == "cpu" else torch.float32
    grid = PolarRingGrid(d, bandlimit=7, n_phi=angles, n_rings=6,
                         radius=d/2-.1, dtype=dtype, device=device)
    gen = torch.Generator(device=device).manual_seed(31)
    t = torch.fft.rfft2(torch.randn(3, d, d, dtype=dtype, device=device, generator=gen))
    y = torch.randn(3, 6, angles, dtype=t.dtype, device=device, generator=gen)
    w = torch.rand(y.shape, dtype=dtype, device=device, generator=gen)
    tol = 3e-12 if device == "cpu" else 4e-5
    return grid, t, y, w, dict(atol=tol, rtol=tol)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("d,angles,factor,mode", [
    (17, 30, 1, "cubic"), (20, 32, 2, "linear"), (20, 32, 1, "cubic")])
def test_half_normal(device, d, angles, factor, mode):
    g, x, b, w, tol = _case(device, d, angles)
    a, f = [PolarClass2DNormal(g, len(x), oversample=factor, interpolation=mode,
                               half_angle=flag) for flag in (False, True)]
    torch.testing.assert_close(f.forward(x), a.forward(x), **tol)
    torch.testing.assert_close(f.adjoint(b), a.adjoint(b), **tol)
    torch.testing.assert_close(f._weighted_normal(x, w), a.adjoint(w*a.forward(x)), **tol)
    mult = x.real.new_full((x.size(-1),), 2.)
    mult[0] = 1.
    if d % 2 == 0:
        mult[-1] = 1.
    lhs = (f.forward(x).conj()*b).real.sum((1, 2))
    rhs = ((x.conj()*f.adjoint(b)).real*mult).sum((1, 2))
    torch.testing.assert_close(lhs, rhs, **tol)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("complex_ctf", [False, True])
def test_half_energy(device, complex_ctf):
    grid, x, y, w, tol = _case(device, 20, 30)
    c = y if complex_ctf else y.real.contiguous()
    w = w[:1].expand_as(c)
    old, full = _cartesian_polar_products(c, w, False)
    a, folded = _cartesian_polar_products(c, w, True)
    torch.testing.assert_close(a, old, atol=0., rtol=0.)
    torch.testing.assert_close(torch.fft.rfft(folded), torch.fft.rfft(full.to(folded.dtype))[..., ::2], **tol)
    scorer = scorer_from_2d_templates(x, grid=grid, matrix_dtype=x.real.dtype)
    for rings in (None, y):
        first, second = [scorer.prepare_observations(
            x, ctf=c, weights=w, particle_rings=rings, shifts=w.new_zeros(1, 2),
            fold_energy=flag) for flag in (False, True)]

        def unpack(bank):
            if bank["scale"] is None:
                return bank["packed"]
            return bank["packed"]*bank["scale"][..., None]

        torch.testing.assert_close(unpack(first.energy_harmonics),
                                   unpack(second.energy_harmonics), **tol)
        torch.testing.assert_close(unpack(first.cross_harmonics[0][2]),
                                   unpack(second.cross_harmonics[0][2]), atol=0., rtol=0.)

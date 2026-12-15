"""Float64 checks for small-shift planar EM and conserved rigid transport."""
import math

import numpy as np
import pytest
import torch

from triton_cryoem.bayesian import planar_em_statistics
from triton_cryoem.math_tools_nextgen import rigid_transport_tangents


@pytest.mark.parametrize("d", [7, 8])
@pytest.mark.parametrize("real_dtype", [torch.float32, torch.float64])
def test_planar_direct_fp64(d, real_dtype):
    gen = torch.Generator().manual_seed(11)
    b, m, a = 3, 6, 2
    y = torch.fft.fft2(torch.randn(b, d, d, generator=gen, dtype=real_dtype), norm="ortho")
    t = torch.fft.fft2(torch.randn(m, d, d, generator=gen, dtype=real_dtype), norm="ortho").conj()
    c = torch.randn(b, d, d, generator=gen, dtype=real_dtype)
    w = torch.rand(d, d, generator=gen, dtype=real_dtype)
    w[:2] = 0
    shift = torch.tensor([[1, 0], [-2, 1], [d+2, -1], [0, 0]])
    prior = torch.randn(b, len(shift), generator=gen, dtype=real_dtype).log_softmax(-1)
    cp = torch.randn(m//a, generator=gen, dtype=real_dtype).log_softmax(-1)
    args = dict(template_chunk=4, n_angles=a)
    reference = planar_em_statistics(y.cdouble(), c.double(), t.cdouble(), w.double(),
                                     shift, prior.double(), **args, class_log_prior=cp.double())
    got = planar_em_statistics(y, c, t, w, shift, prior, method="direct_fp64",
                               **args, class_log_prior=cp)
    for key, expected in reference.items():
        if key.startswith("map_"):
            assert torch.equal(got[key], expected)
        else:
            assert got[key].real.dtype == real_dtype
            tol = 2e-12 if real_dtype == torch.float64 else 2e-7
            torch.testing.assert_close(got[key].to(expected.dtype), expected, rtol=tol, atol=tol)
    assert got["residual_power_sum"][0].sum() > 0


def test_planar_power_zero_precision():
    y = torch.zeros((2, 4, 4), dtype=torch.complex64)
    t = torch.ones_like(y)
    got = planar_em_statistics(y, torch.ones_like(y.real), t, torch.zeros(4, 4),
                               torch.tensor([[0, 0], [0, 1]]),
                               torch.full((2,), -math.log(2)), method="direct_fp64")
    torch.testing.assert_close(got["residual_power_sum"], torch.full((4, 4), 2.))
    torch.testing.assert_close(got["entropy"], torch.full((2,), math.log(4)))
    assert got["normal"].count_nonzero() == got["numerator"].count_nonzero() == 0


def test_planar_blocked_products():
    gen = torch.Generator().manual_seed(943)
    y = torch.fft.fft2(torch.randn(5, 32, 32, generator=gen), norm="ortho")
    t = torch.fft.fft2(torch.randn(7, 32, 32, generator=gen), norm="ortho")
    c = torch.randn(5, 32, 32, generator=gen)
    w = torch.rand(32, 32, generator=gen) * .05
    shift = torch.tensor([[1, 0], [0, 2], [-1, -1]])
    lp = torch.zeros(len(shift))
    args = y, c, t, w, shift, lp
    ref = planar_em_statistics(*args, method="direct_fp64", template_chunk=4)
    got = planar_em_statistics(*args, method="direct", template_chunk=4)
    for key, expected in ref.items():
        torch.testing.assert_close(got[key], expected, rtol=5e-6, atol=5e-6)


@pytest.mark.parametrize("shape", [(8, 7, 10), (7, 8, 9), (6, 8, 10)])
def test_rigid_rfft(shape):
    rho = np.random.default_rng(8).standard_normal(shape).astype(np.float32)
    spacing = np.array([.5, 1.3, 1.1])
    expected, vel = rigid_transport_tangents(rho, spacing, method="full")
    tau, vel_new = rigid_transport_tangents(rho, spacing, method="rfft")
    np.testing.assert_array_equal(vel_new, vel)
    np.testing.assert_allclose(tau, expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(tau.sum(0), np.zeros(6), atol=2e-12)

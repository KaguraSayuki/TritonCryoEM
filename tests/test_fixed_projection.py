"""CPU checks for common-frame projections and marginalized amplitude."""
import pytest
import torch

from triton_cryoem.legacy.fixed_projection import central_planes, marginal_scale


def test_fixed_projection_slices_and_band_consistency():
    v = torch.randn(24, 24, 24, generator=torch.Generator().manual_seed(55))
    spectrum = torch.fft.rfftn(v)
    frames = torch.stack((torch.eye(3), torch.eye(3)[:, [1, 2, 0]]))
    hi, radius = central_planes(spectrum, frames, 10.)
    low, _ = central_planes(spectrum, frames, 6.)
    expected = torch.fft.rfft2(torch.stack((v.sum(0), v.sum(2))))
    band = (radius > 0) & (radius <= 10)
    torch.testing.assert_close(hi, expected * band, rtol=2e-5, atol=3e-4)
    torch.testing.assert_close(low, hi * (radius <= 6), rtol=0, atol=0)
    assert torch.count_nonzero(low[:, 0, 0]) == 0
    with pytest.raises(ValueError):
        central_planes(spectrum, -frames, 10.)


@pytest.mark.parametrize("amplitude", [.028, .375, .84, 1.92, 3.7])
def test_shared_gain_keeps_relative_energy(amplitude):
    e = torch.tensor([[[1., 7.], [10., 42.]], [[6., 8.], [11., 15.]]], dtype=torch.float64)
    c = amplitude * e[:, None].expand(-1, 2, -1, -1)
    lp = torch.tensor([[-1., 0.], [1., 3.]], dtype=e.dtype).log_softmax(1)
    fit, report = marginal_scale(c, e, lp)
    assert fit == pytest.approx(amplitude, abs=.005)
    assert report["gain_vs_zero"] > 0
    assert report["gain_vs_unit"] >= 0


def test_prior_not_rescaled_with_amplitude():
    c = torch.tensor([[[[13.]], [[2.]]]], dtype=torch.float64)
    e = torch.tensor([[[10.]]], dtype=c.dtype)
    lp = torch.tensor([[-10., 0.]], dtype=c.dtype).log_softmax(1)
    a, _ = marginal_scale(c, e, lp)
    scan = torch.linspace(0, 2, 2001, dtype=c.dtype)
    reference = (scan[:, None] * c.flatten() - 5 * scan[:, None]**2 + lp).logsumexp(1)
    assert a == pytest.approx(float(scan[reference.argmax()]), abs=.002)
    with pytest.raises(ValueError):
        marginal_scale(torch.zeros_like(c), e, lp)

"""Fourier shifts must be periodic, including mixed-precision adjoints."""
import pytest
import torch

import cryo_bench_harness as h
from triton_cryoem import autograd as ag


@pytest.fixture(params=["cpu", "xpu", "cuda"])
def device(request):
    dev = request.param
    if dev != "cpu" and not (getattr(torch, dev, None) and getattr(torch, dev).is_available()):
        pytest.skip(f"{dev} required")
    return dev


@pytest.mark.parametrize("device", ["cpu", "xpu", "cuda", "mps"], indirect=True)
def test_fp64_shifts_at_box_boundaries(device):
    d, eps = 4096, 2.0**-14
    # Only metadata is needed. Do not allocate a full 4096-square spectrum.
    data = torch.empty(1, dtype=torch.complex64, device=device).expand(3, d, d // 2 + 1)
    shifts = torch.tensor([[-eps, eps], [d - eps, -d + eps], [d / 2, -d / 2]], dtype=torch.float64)
    expected = torch.tensor([[-eps, eps], [-eps, eps], [-d / 2, -d / 2]], dtype=torch.float64)

    if device != "cpu":  # The CPU reference keeps fixed shifts in FP64.
        fixed, _ = ag._split_shifts(data, shifts)
        torch.testing.assert_close(fixed.cpu(), expected.float(), rtol=0, atol=0)

    _, live = ag._split_shifts(data, shifts.requires_grad_())
    torch.testing.assert_close(live.cpu().double(), expected, rtol=0, atol=0)
    grad, = torch.autograd.grad(live.sum(), shifts)
    torch.testing.assert_close(grad, torch.ones_like(shifts), rtol=0, atol=0)


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_mixed_precision_shift_periodicity(device, interpolation):
    d = 16
    gen = torch.Generator().manual_seed(814)
    v = torch.fft.rfftn(torch.randn(d, d, d, generator=gen))
    y = torch.fft.rfft2(torch.randn(4, d, d, generator=gen))
    kw = dict(
        rotations=h.make_random_so3(4, seed=78).to(device),
        interpolation=interpolation,
        acc_dtype=torch.float64,
    )
    # Each large shift differs from its small representative by exact box periods.
    small = torch.tensor([[0.25, -0.375], [0., 0.], [13.5, -11.25], [0.125, -0.5]])
    turns = torch.tensor([[65536, -65536], [-65536, 65536], [298, -135], [4096, -2048]])
    large = small + d * turns
    assert torch.equal(large.fmod(d), small)

    def project(s):
        return ag.project_3d_to_2d(v.to(device), shifts=s.to(device), **kw).cpu()

    def backproject(z, s):
        return ag.backproject_2d_to_3d(z.to(device), shifts=s.to(device), **kw).cpu()

    # An adjoint test alone misses the case where both directions lose the same phase.
    p0, b0 = project(small), backproject(y, small)
    # FP64 metadata can carry fractions that an early FP32 cast would erase.
    for s in (large, small.double() + d * turns.double() * 1024):
        p = project(s)
        assert h.rel_l2_error(p, p0) < 1e-5
        assert h.rel_l2_error(backproject(y, s), b0) < 1e-5
        lhs = h.real_inner_2d(p, p)
        rhs = h.real_inner_3d(v, backproject(p, s))
        assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) < 1e-6


def test_learnable_shift_periodicity(device):
    gen = torch.Generator().manual_seed(709)
    v = torch.fft.rfftn(torch.randn(16, 16, 16, generator=gen)).to(device)
    y = torch.fft.rfft2(torch.randn(2, 16, 16, generator=gen)).to(device)
    r = h.make_random_so3(2, seed=119).to(device)

    def evaluate(offsets):
        shifts = offsets.requires_grad_()
        p = ag.project_3d_to_2d(v, r, shifts=shifts)
        b = ag.backproject_2d_to_3d(y, r, shifts=shifts)
        loss = ag.parseval_real_inner_2d(p, y) + ag.parseval_real_inner_3d(v, b)
        grad, = torch.autograd.grad(loss, shifts)
        return p.detach().cpu(), b.detach().cpu(), grad

    small = torch.tensor([[0.125, -0.25], [-0.5, 1.5]], dtype=torch.float64)
    large = small + (2.0**40) * small.sign()
    for got, ref in zip(evaluate(large), evaluate(small), strict=True):
        assert (got - ref).norm() < 1e-5 * ref.norm()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
def test_fp64_host_shift_gradient_survives_mps_transfer():
    # Exercise the metadata handoff independently of the native Fourier backend.
    data = torch.empty(1, 16, 9, device="mps", dtype=torch.complex64)
    offsets = torch.tensor([[2.0**40 + 0.125, -(2.0**40) - 0.25]],
                           dtype=torch.float64, requires_grad=True)
    fixed, bounded = ag._split_shifts(data, offsets)
    assert fixed is None and bounded.device == data.device
    assert bounded.dtype == torch.float32
    torch.testing.assert_close(bounded.cpu(), offsets.detach().fmod(16).float())
    grad, = torch.autograd.grad(bounded.square().sum(), offsets)
    torch.testing.assert_close(grad, 2 * offsets.detach().fmod(16))

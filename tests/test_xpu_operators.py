"""XPU routing and comparisons against the locked PyTorch reference."""
from unittest.mock import Mock

import pytest
import torch

import cryo_bench_harness as harness
import triton_cryoem as operators
import triton_cryoem_kernels as kernels


@pytest.mark.skipif(not hasattr(kernels, "triton"), reason="Triton dispatch tables")
def test_xpu_does_not_query_cuda_or_use_cuda_calibration(monkeypatch):
    device = torch.device("xpu:0")
    unavailable = Mock(side_effect=AssertionError("unexpected CUDA query"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", unavailable)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", unavailable)
    monkeypatch.setitem(kernels._target_cache, ("xpu", 0), "xpu:Intel(R) Arc(TM) B580 Graphics")
    assert kernels._mstep_calibration_path(device, 1024, 320) is None
    dispatch = kernels._prefer_mstep_scatter.__wrapped__
    for box in (64, 128, 192):
        assert dispatch(device, 1024, box)
    for box in (32, 96, 256, 320):
        assert not dispatch(device, 1024, box)
    assert not dispatch(device, 512, 64)
    monkeypatch.setitem(kernels._target_cache, ("xpu", 0), "xpu:unmeasured")
    assert not dispatch(device, 1024, 64)
    assert not kernels._estep_use_split_v2(128, 16, 2560, device)
    unavailable.assert_not_called()


@pytest.mark.skipif(not getattr(torch, "xpu", None) or not torch.xpu.is_available(),
                    reason="Intel XPU required")
@pytest.mark.parametrize("box", [16, 32, 64])
def test_xpu_fourier_operators_vs_reference(box):
    # The independent reference runs on CPU. Inputs include astigmatism,
    # a nonzero B factor, phase shift and nonuniform particle weights.
    n, m = 16, 12
    ds = harness.build_closed_loop_dataset(box, n, m, device="cpu")
    v, y, r, c = (ds[name] for name in ("V_gt", "particles", "R_cand_f32", "ctf_params"))
    chosen = r[ds["gt_idx"]].contiguous()
    w = torch.linspace(.25, 1.75, n)
    expected_p = harness.pytorch_ref_project(v, r)
    expected_e = harness.pytorch_ref_estep_pose_search(v, y, r, c)
    expected_n, expected_d = harness.pytorch_ref_mstep_backproject(y, chosen, c, particle_weights=w)
    v, y, r, c, chosen, w = (a.to("xpu") for a in (v, y, r, c, chosen, w))
    p = operators.triton_project_v2(v, r)
    e = operators.triton_estep_pose_search_v2(v, y, r, c)
    num, den = operators.triton_mstep_backproject_v2(y, chosen, c, particle_weights=w)
    torch.xpu.synchronize()
    errors = (
        harness.rel_l2_error(p.cpu(), expected_p),
        harness.rel_l2_error_real(e.cpu(), expected_e),
        harness.rel_l2_error(num.cpu(), expected_n),
        harness.rel_l2_error_real(den.cpu(), expected_d),
    )
    print(f"XPU D={box} relative L2 (projection, scores, numerator, denominator) {errors}")
    assert torch.equal(e.cpu().argmin(1), expected_e.argmin(1))
    assert all(error < 2e-4 for error in errors)


@pytest.mark.skipif(not getattr(torch, "xpu", None) or not torch.xpu.is_available(),
                    reason="Intel XPU required")
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_fused_xpu_polar_gather_at_hermitian_seams(ndim, interpolation):
    from triton_cryoem._polar_grid import _gather_half, _gather_half_triton

    gen = torch.Generator().manual_seed(91)
    x = torch.randn((2,) + (16,) * ndim, generator=gen)
    spectrum = torch.fft.rfftn(x, dim=tuple(range(1, ndim+1)))
    points = torch.randn(1031, ndim, generator=gen) * 10
    points[:6, 0] = torch.tensor([-.125, .125, 7.875, 8.125, -8.125, 16.])
    exact = _gather_half(spectrum, points, ndim, interpolation)
    actual = _gather_half_triton(spectrum.to("xpu"), points.to("xpu"), ndim, interpolation)
    assert actual is not None
    torch.testing.assert_close(actual.cpu(), exact, atol=4e-5, rtol=5e-6)


@pytest.mark.skipif(not getattr(torch, "xpu", None) or not torch.xpu.is_available(),
                    reason="Intel XPU required")
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("learn_shifts", [False, True])
def test_xpu_autograd_projection_pair(monkeypatch, interpolation, learn_shifts):
    from triton_cryoem import autograd as ag

    gen = torch.Generator().manual_seed(56)
    v = torch.fft.rfftn(torch.randn(16, 16, 16, generator=gen))
    y = torch.fft.rfft2(torch.randn(4, 16, 16, generator=gen))
    r = harness.make_random_so3(4, seed=87)
    shifts = torch.tensor([[0.25, -1.5], [0.3, 0.8], [-0.65, 0.2], [1.0, 0.0]])
    ctf = torch.tensor([[12000., 13200., 0.23, 0.019687, 2.7e7, 0.09, 1.5, 5., 0.12]]).repeat(4, 1)
    weights = torch.tensor([0.0, 0.75, 1.0, 1.25])

    def evaluate(device):
        a, b, c, w = [t.to(device).detach().requires_grad_() for t in (v, y, ctf, weights)]
        s = shifts.to(device).detach().requires_grad_(learn_shifts)
        kw = dict(rotations=r.to(device), shifts=s, ctf_params=c, interpolation=interpolation)
        p = ag.project_3d_to_2d(a, **kw)
        g, den = ag.backproject_2d_to_3d(b, particle_weights=w, return_weights=True, **kw)
        loss = (p - b.detach()).abs().square().mean() + (g - a.detach()).abs().square().mean()
        params = [a, b, c, w] + ([s] if learn_shifts else [])
        return p, g, den, *torch.autograd.grad(loss, params)

    ref = evaluate("cpu")
    # A silent return to the reference implementation would still be numerically correct.
    monkeypatch.setattr(ag, "_project_torch_ref", Mock(side_effect=AssertionError("reference projection")))
    monkeypatch.setattr(ag, "_backproject_torch_ref", Mock(side_effect=AssertionError("reference backprojection")))
    for actual, expected in zip(evaluate("xpu"), ref, strict=True):
        assert actual.device.type == "xpu"
        assert (actual.detach().cpu() - expected.detach()).norm() < 1e-5 * expected.detach().norm()


@pytest.mark.skipif(not getattr(torch, "xpu", None) or not torch.xpu.is_available(),
                    reason="Intel XPU required")
def test_xpu_autograd_fp64_accumulator(monkeypatch):
    from triton_cryoem import autograd as ag

    y = torch.fft.rfft2(torch.randn(4, 16, 16, generator=torch.Generator().manual_seed(19)))
    r = harness.make_random_so3(4, seed=20)
    w = torch.tensor([-0.3, 0.5, 1.1, -1.0])
    ref = ag.backproject_2d_to_3d(y, r, particle_weights=w, acc_dtype=torch.float64)
    monkeypatch.setattr(torch.cuda, "device", Mock(side_effect=AssertionError("CUDA context")))
    g = ag.backproject_2d_to_3d(y.to("xpu"), r.to("xpu"), particle_weights=w.to("xpu"), acc_dtype=torch.float64)
    assert g.device.type == "xpu"
    torch.testing.assert_close(g.cpu(), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_accumulation_precision_preserves_interpolation_cells(interpolation):
    from triton_cryoem import autograd as ag

    # In FP32 (3, 4, 0) maps exactly to (0, 5, 0). Recomputing the rotation
    # in FP64 moves qx slightly below zero and qy slightly above five.
    r = torch.tensor([[[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]]])
    y = torch.zeros(1, 16, 9, dtype=torch.complex64)
    y[0, 4, 3] = 1 + 2j
    for dtype in (torch.float32, torch.float64):
        num, den = ag._backproject_torch_ref(
            y, r, 6, interpolation=interpolation, acc_dtype=dtype,
            return_weights=True, den_weights=y.real,
        )
        assert num[0, 5, 0] == 1 + 2j and num[0, -5, 0] == 1 - 2j
        assert den[0, 5, 0] == den[0, -5, 0] == 1
        assert torch.count_nonzero(num) == torch.count_nonzero(den) == 2

    # The scatter sum itself must still retain the unit contribution.
    dc = torch.zeros(3, 16, 9, dtype=torch.complex64)
    dc[:, 0, 0] = torch.tensor([2**24, 1, -(2**24)])
    total = ag.backproject_2d_to_3d(dc, r.repeat(3, 1, 1), fourier_radius_cutoff=0,
                                    interpolation=interpolation, acc_dtype=torch.float64)
    assert total[0, 0, 0] == 1


@pytest.mark.skipif(not getattr(torch, "xpu", None) or not torch.xpu.is_available(),
                    reason="Intel XPU required")
@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("acc_dtype", [torch.float32, torch.float64])
def test_xpu_weighted_adjoint_and_vjp(interpolation, acc_dtype):
    from triton_cryoem import autograd as ag

    gen = torch.Generator().manual_seed(292)
    v = torch.fft.rfftn(torch.randn(16, 16, 16, generator=gen))
    y = torch.fft.rfft2(torch.randn(4, 16, 16, generator=gen))
    g = torch.randn(y.shape, dtype=torch.complex64, generator=gen)
    assert not torch.equal(g, ag.hermitian_project_2d(g))
    # All metadata, including the two differentiable leaves, stays on CPU.
    c = torch.tensor([[12000., 13200., 0.23, 0.019687, 2.7e7, 0.09, 1.5, 5., 0.12]]).repeat(4, 1)
    c.requires_grad_()
    w = torch.tensor([0.0, 0.75, 1.0, 1.25], requires_grad=True)
    kw = dict(rotations=harness.make_random_so3(4, seed=87), ctf_params=c,
              shifts=torch.tensor([[0.25, -1.5], [0.3, 0.8], [-0.65, 0.2], [1., 0.]]),
              interpolation=interpolation, acc_dtype=acc_dtype)
    x = v.to("xpu").requires_grad_()
    ax = ag.project_3d_to_2d(x, **kw) * w.to("xpu")[:, None, None]
    by, den = ag.backproject_2d_to_3d(y.to("xpu"), particle_weights=w, return_weights=True, **kw)
    assert by.device.type == den.device.type == "xpu" and den.requires_grad is False
    dc, dw = torch.autograd.grad(by.abs().square().mean(), (c, w))
    assert dc.device.type == dw.device.type == "cpu"

    inner2, inner3 = harness.real_inner_2d, harness.real_inner_3d
    lhs, rhs = inner2(ax.detach().cpu(), y), inner3(v, by.detach().cpu())
    norm = (inner3(v, v) * inner2(y, y)) ** 0.5
    assert abs(lhs - rhs) / norm < 1e-6
    # Pair with the forward result as well to avoid cancellation in the dot product.
    paired = ag.backproject_2d_to_3d(ax.detach(), particle_weights=w, **kw)
    lhs = inner2(ax.detach().cpu(), ax.detach().cpu())
    rhs = inner3(v, paired.detach().cpu())
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) < 1e-6

    # Euclidean VJP = m3 B H2(g / m2). Use the CPU adjoint as an
    # independent check of the accelerator's forward and backward paths.
    grad, = torch.autograd.grad(ax, x, g.to("xpu"))
    m = ag.parseval_multiplicity(16)
    ref_grad = m * ag.backproject_2d_to_3d(ag.hermitian_project_2d(g / m), particle_weights=w, **kw)
    ref, ref_den = ag.backproject_2d_to_3d(y, particle_weights=w, return_weights=True, **kw)
    ref_dc, ref_dw = torch.autograd.grad(ref.abs().square().mean(), (c, w))
    comparisons = [(grad, ref_grad), (by, ref), (den, ref_den), (dc, ref_dc), (dw, ref_dw)]
    if acc_dtype == torch.float32:
        # Exercise the low-level dispatch with CPU parameters too. The public
        # wrapper already moves them for differentiable preweighting.
        num, coverage = ag._gpu_backproject(
            y.to("xpu"), r=7 if interpolation == "linear" else 6,
            particle_weights=w.detach(), return_weights=True, **kw,
        )
        comparisons.extend([(num, ref), (coverage, ref_den)])
    for got, expected in comparisons:
        assert (got.detach().cpu() - expected.detach()).norm() < 1e-5 * expected.detach().norm()

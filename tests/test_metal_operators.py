"""Independent CPU oracle comparisons. Run with PYTORCH_ENABLE_MPS_FALLBACK=0."""

import math
import unittest
import pytest

import torch

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")

import cryo_bench_harness as h
from triton_cryoem import metal as ops


def gpu(x):
    return x.contiguous().to("mps")


def signals(d, n, m, seed):
    gen = torch.Generator().manual_seed(seed)
    v = torch.fft.rfftn(torch.randn(d, d, d, generator=gen))
    p = torch.fft.rfft2(torch.randn(n, d, d, generator=gen))
    r = h.make_random_so3(m, seed=seed + 31)
    c = torch.tensor([[12000.0, 13200.0, 0.23, 0.019687, 2.7e7, 0.09, 1.2, 5.0, 0.12]]).repeat(n, 1)
    c[:, 0] += 5000 * torch.rand(n, generator=gen)
    c[:, 2] += torch.rand(n, generator=gen)
    return v, p, r, c


def shifted(p, shifts):
    d = p.shape[1]
    ky = torch.fft.fftfreq(d, dtype=torch.float64)
    kx = torch.fft.rfftfreq(d, dtype=torch.float64)
    a = shifts[:, 0, None, None] * ky[None, :, None] + shifts[:, 1, None, None] * kx[None, None, :]
    return p * torch.exp(2j * math.pi * a).to(p.dtype)


class TestMetal(unittest.TestCase):
    def compare(self, actual, expected, tol=1e-5):
        self.assertEqual(actual.device.type, "mps")
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(actual.is_contiguous())
        err = torch.linalg.norm(actual.cpu() - expected) / torch.linalg.norm(expected).clamp_min(
            1e-30
        )
        self.assertLess(err.item(), tol)
        return err.item()

    def test_adjoint(self):
        for d, seed in [(16, 41), (32, 53), (64, 67), (128, 83)]:
            v, y, r, _ = signals(d, 16, 16, seed)
            r[:2] = h.make_24_signed_permutation_so3(dtype=torch.float32)[:2]
            y *= h.build_omega_coords(d, d // 2 - 1, "cpu")[0]
            s = ops.project(gpu(v), gpu(r))
            gold = h.pytorch_ref_project(v, r)
            proj = self.compare(s, gold)
            self.assertEqual(float((s.cpu() - h.project_hermitian_2d(s.cpu())).abs().max()), 0.0)
            inner, inner3 = h.real_inner_2d, h.real_inner_3d
            corr = gold + 0.2 * math.sqrt(inner(gold, gold) / inner(y, y)) * y
            for correlated, obs in [(True, corr), (False, y)]:
                num, den = ops.mstep_backproject(gpu(obs), gpu(r))
                ref_num, ref_den = h.pytorch_ref_mstep_backproject(obs, r)
                adj = self.compare(num, ref_num)
                self.compare(den, ref_den)
                self.assertEqual(h.hermitian_boundary_error_3d(num.cpu()), 0.0)
                left, right = inner(s.cpu(), obs), inner3(v, num.cpu())
                pair = abs(left - right) / max(abs(left), abs(right), 1e-30)
                norm = abs(left - right) / max(
                    math.sqrt(inner(s.cpu(), s.cpu()) * inner(obs, obs)),
                    math.sqrt(inner3(v, v) * inner3(num.cpu(), num.cpu())),
                    1e-30,
                )
                print(
                    f"D={d} correlated={correlated} pair={pair:.3g} norm={norm:.3g} proj={proj:.3g} adj={adj:.3g}"
                )
                self.assertLess(pair if correlated else norm, 1e-5)

    def test_exact_pose_and_tiles(self):
        d, n, m = 32, 25, 15
        v, _, r, c = signals(d, n, m, 909)
        truth = torch.arange(n) % m
        slices = h.pytorch_ref_project(v, r)
        _, flat, x, y, beta, _ = h.build_omega_coords(d, d // 2 - 1, "cpu")
        ctf = h.compute_ctf_quadratic_omega(c, d, x.float(), y.float())
        p = torch.zeros_like(slices[truth])
        p.flatten(1)[:, flat] = slices[truth].flatten(1)[:, flat] * ctf
        energy = (p.flatten(1)[:, flat].abs().square() * beta).sum(1)
        ref = h.pytorch_ref_estep_pose_search(v, p, r, c)
        args = tuple(map(gpu, (v, p, r, c)))
        for tile, split in [((1, 1), 1), ((2, 4), 4), ((4, 4), 3), ((4, 8), 16), ((8, 8), 1)]:
            scores = ops.estep_pose_search(*args, tile=tile, splits=split)
            self.compare(scores, ref)
            self.assertTrue(torch.equal(scores.cpu().argmin(1), truth))
            self.assertLess(float((scores.cpu()[torch.arange(n), truth] / energy).max()), 1e-5)

    def test_shifted_ctf_weighted_and_grouped(self):
        d, n, m = 48, 151, 11
        v, p, r, c = signals(d, n, m, 17)
        ids = torch.arange(n) % m
        ids[::2] = 0
        assigned = r[ids]
        assigned[-1] = h.make_random_so3(1, seed=28)[0]
        shifts = torch.linspace(-3, 3, 2 * n).reshape(n, 2)
        w = torch.linspace(0, 2, n)
        rad = dict(fourier_radius_cutoff=17)
        obs = shifted(p, shifts)
        expected = h.pytorch_ref_estep_pose_search(v, obs, r, c, **rad)
        self.compare(
            ops.estep_pose_search(gpu(v), gpu(p), gpu(r), gpu(c), shifts=gpu(shifts), **rad),
            expected,
        )
        self.compare(
            ops.project(gpu(v), gpu(r), shifts=gpu(shifts[:m]), **rad),
            shifted(h.pytorch_ref_project(v, r, **rad), -shifts[:m]),
        )
        num, den = h.pytorch_ref_mstep_backproject(obs, assigned, c, particle_weights=w, **rad)
        for mode in ("auto", "scatter", "grouped", "bricks"):
            a, b = ops.mstep_backproject(
                gpu(p),
                gpu(assigned),
                gpu(c),
                shifts=gpu(shifts),
                particle_weights=gpu(w),
                mode=mode,
                **rad,
            )
            self.compare(a, num)
            self.compare(b, den)
            self.assertTrue((b.cpu() >= 0).all())

    def test_box_scale_shifts(self):
        v, p, r, _ = signals(192, 3, 3, 95)
        shift = torch.tensor([[191.328, -182.63], [-27.3, 176.25], [4781.5, -2171.2]])
        args = {"shifts": gpu(shift)}
        self.compare(
            ops.project(gpu(v), gpu(r), **args), shifted(h.pytorch_ref_project(v, r), -shift)
        )
        expected = h.pytorch_ref_mstep_backproject(shifted(p, shift), r)
        actual = ops.mstep_backproject(gpu(p), gpu(r), **args)
        for x, y in zip(actual, expected):
            self.compare(x, y)

    def test_dc_and_zero_weights(self):
        v, p, r, _ = signals(8, 1, 1, 20)
        for radius in (0, 3):
            kw = dict(fourier_radius_cutoff=radius)
            self.compare(ops.project(gpu(v), gpu(r), **kw), h.pytorch_ref_project(v, r, **kw))
            self.compare(
                ops.estep_pose_search(gpu(v), gpu(p), gpu(r), **kw),
                h.pytorch_ref_estep_pose_search(v, p, r, **kw),
            )
            for gold, a in zip(
                h.pytorch_ref_mstep_backproject(p, r, **kw),
                ops.mstep_backproject(gpu(p), gpu(r), **kw),
            ):
                self.compare(a, gold)
        for out in ops.mstep_backproject(gpu(p), gpu(r), particle_weights=gpu(torch.zeros(1))):
            self.assertEqual(torch.count_nonzero(out.cpu()).item(), 0)

    def test_partial_bricks(self):
        for d, n in [(4, 1), (10, 11), (12, 17), (14, 21), (42, 128), (64, 131), (96, 256)]:
            v, p, r, c = signals(d, n, n, 827 + d)
            # The axial plane crosses both wrapped faces.
            r[0] = torch.eye(3)
            q = (gpu(p), gpu(r), gpu(c))
            gold = h.pytorch_ref_mstep_backproject(p, r, c)
            for mode in ("bricks", "auto"):
                a, b = ops.mstep_backproject(*q, mode=mode)
                self.compare(a, gold[0])
                self.compare(b, gold[1])
                self.assertEqual(h.hermitian_boundary_error_3d(a.cpu()), 0.0)

    def test_invalid(self):
        v, p, r, c = map(gpu, signals(16, 3, 3, 71))
        for cutoff in (True, 1.5, float("nan"), -1, 8):
            with self.assertRaises((TypeError, ValueError)):
                ops.project(v, r, fourier_radius_cutoff=cutoff)
        with self.assertRaises(ValueError):
            ops.project(v, r.transpose(-1, -2))
        with self.assertRaises(ValueError):
            ops.mstep_backproject(p, r, particle_weights=gpu(torch.tensor([1.0, 0.0, -1.0])))
        c[:, 6] = 0
        with self.assertRaises(ValueError):
            ops.estep_pose_search(v, p, r, c)
        with self.assertRaises(ValueError):
            ops.project(v, r, interpolation="invalid")


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
@pytest.mark.parametrize("learn_offsets", [False, True])
def test_autograd_shifted_projection_pair(monkeypatch, interpolation, learn_offsets):
    from triton_cryoem import autograd as ag

    v, y, r, c = signals(16, 4, 4, 56)
    s = torch.tensor([[0.25, -1.5], [0.3, 0.8], [-0.65, 0.2], [1.0, 0.0]])
    w = torch.tensor([0.0, 0.75, 1.0, 1.25])

    def evaluate(device):
        a, b, ctf, weights = [t.to(device).detach().requires_grad_() for t in (v, y, c, w)]
        shift = s.to(device).detach().requires_grad_(learn_offsets)
        kw = dict(rotations=r.to(device), shifts=shift, ctf_params=ctf, interpolation=interpolation)
        proj = ag.project_3d_to_2d(a, **kw)
        back, den = ag.backproject_2d_to_3d(b, particle_weights=weights, return_weights=True, **kw)
        # A target makes the gradient of the translation phase nontrivial.
        loss = (proj - b.detach()).abs().square().mean() + (back - a.detach()).abs().square().mean()
        params = [a, b, ctf, weights] + ([shift] if learn_offsets else [])
        return (proj, back, den, *torch.autograd.grad(loss, params))

    ref_values = evaluate("cpu")
    monkeypatch.setattr(ag, "_project_torch_ref", lambda *a, **kw: pytest.fail("expected Metal projection"))
    monkeypatch.setattr(ag, "_backproject_torch_ref", lambda *a, **kw: pytest.fail("expected Metal backprojection"))
    for got, ref in zip(evaluate("mps"), ref_values, strict=True):
        assert got.device.type == "mps"
        assert (got.detach().cpu() - ref.detach()).norm() < 1e-5 * ref.detach().norm()


def test_autograd_metal_accumulation():
    from triton_cryoem.autograd import backproject_2d_to_3d, project_3d_to_2d

    v, y, r, _ = signals(16, 3, 3, 73)
    w = torch.tensor([-1.0, 0.0, 0.5])
    ref = backproject_2d_to_3d(y, r, particle_weights=w)
    got = backproject_2d_to_3d(gpu(y), gpu(r), particle_weights=gpu(w))
    torch.testing.assert_close(got.cpu(), ref, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="FP32 accumulation"):
        backproject_2d_to_3d(gpu(y), gpu(r), acc_dtype=torch.float64)
    with pytest.raises(ValueError, match="FP32 accumulation"):
        project_3d_to_2d(gpu(v).requires_grad_(), gpu(r), acc_dtype=torch.float64)


def test_autograd_large_differentiable_offsets():
    from triton_cryoem.autograd import project_3d_to_2d

    v, _, r, _ = signals(192, 3, 3, 95)
    shifts = torch.tensor([[191.328, -182.63], [-27.3, 176.25], [4781.5, -2171.2]])
    ref = project_3d_to_2d(v.to(torch.complex128), r.double(), shifts=shifts.double())
    got = project_3d_to_2d(gpu(v), gpu(r), shifts=gpu(shifts).requires_grad_())
    assert (got.detach().cpu() - ref).norm() < 1e-5 * ref.norm()


def test_mps_shift_cycles_large_integer_product():
    from triton_cryoem.autograd import _mps_shift_product

    # Check the offending frequencies without allocating an 8192-square image.
    offsets = torch.tensor([[8191.], [-8191.]])
    freq = torch.tensor([4093., -4093.])
    shifts = gpu(offsets).requires_grad_()
    got = _mps_shift_product(shifts, gpu(freq), 8192)
    expected = (offsets.double() * freq.double()).fmod(8192)
    torch.testing.assert_close(got.cpu(), expected.float(), rtol=0, atol=0)
    got[:, 0].sum().backward()
    torch.testing.assert_close(shifts.grad.cpu(), torch.full_like(offsets, 4093.), rtol=0, atol=0)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_mps_shift_analytic_gradient(sign):
    from triton_cryoem import autograd as ag

    d = 32
    offsets = torch.tensor([[0., 0.], [d, -d], [-d, d], [0.5, -0.5], [-0.5, 0.5],
                            [1.5, -1.5], [-1.5, 1.5], [4781.5, -2171.2],
                            [1048576.25, -1048576.375]], dtype=torch.float32)
    shifts = gpu(offsets).requires_grad_()
    gen = torch.Generator().manual_seed(721)
    x, y = (torch.fft.rfft2(torch.randn(len(offsets), d, d, generator=gen)) for _ in range(2))
    phi = ag._shift_phase_grid(d, shifts, sign=sign, real_dtype=torch.float32)
    ag.parseval_real_inner_2d(gpu(y), gpu(x) * phi).backward()

    # Independent FP64 value and analytic derivative at the same FP32 inputs.
    sr, sc = offsets.double().unbind(-1)
    ky = torch.fft.fftfreq(d, dtype=torch.float64)[:, None] * d
    kx = torch.arange(d // 2 + 1, dtype=torch.float64)[None, :]
    alpha = sign * 2 * math.pi / d
    angle = alpha * (sr[:, None, None] * ky + sc[:, None, None] * kx)
    ref = torch.exp(1j * angle)
    m = ag.parseval_multiplicity(d, dtype=torch.float64)
    scale = -alpha * m * (y.cdouble().conj() * x.cdouble() * ref).imag
    grad = torch.stack([(scale * k).sum((-2, -1)) for k in (ky, kx)], dim=1)
    assert (phi.detach().cpu() - ref).abs().max() < 2e-6
    error = (shifts.grad.cpu() - grad).norm(dim=1) / grad.norm(dim=1)
    assert error.max() < 1e-5


@pytest.mark.parametrize("kx,value,expected", [(1, 1, 3 - 2 * math.sqrt(2)), (1, 1j, 0), (0, 1, 1)])
def test_metal_scatter_to_dc(kx, value, expected):
    a = math.sqrt(0.5)
    r = torch.tensor([[[a, -a, 0.], [a, a, 0.], [0., 0., 1.]]])
    y = torch.zeros(1, 8, 5, dtype=torch.complex64)
    y[0, 0, kx] = value
    # The scatter kernel folds the two Friedel contributions at DC.
    num, _ = ops.mstep_backproject(gpu(y), gpu(r), shifts=gpu(torch.zeros(1, 2)),
                                   particle_weights=gpu(torch.ones(1)), mode="scatter")
    dc = num.cpu()[0, 0, 0].item()
    assert dc.real == pytest.approx(expected, abs=1e-7)
    assert dc.imag == 0


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_metal_nonhermitian_vjp(interpolation):
    from triton_cryoem import autograd as ag

    v, y, r, _ = signals(16, 4, 4, 87)
    x = gpu(v).requires_grad_()
    g = torch.randn(y.shape, dtype=torch.complex64, generator=torch.Generator().manual_seed(238))
    assert not torch.equal(g, ag.hermitian_project_2d(g))
    proj = ag.project_3d_to_2d(x, gpu(r), interpolation=interpolation)
    grad, = torch.autograd.grad(proj, x, gpu(g))

    # A general Euclidean seed must first be projected onto H2.
    m = ag.parseval_multiplicity(16, dtype=torch.float64)
    dual = ag.hermitian_project_2d(g.cdouble() / m)
    expected = m * ag.backproject_2d_to_3d(dual, r.double(), interpolation=interpolation)
    assert h.rel_l2_error(grad.cpu(), expected) < 1e-5


if __name__ == "__main__":
    unittest.main(verbosity=2)

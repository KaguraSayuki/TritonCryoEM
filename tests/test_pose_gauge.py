"""Check the class frame, curvature and early centering gates."""
import torch

from triton_cryoem.pose_gauge import gauge_center_shift
from triton_cryoem.class2d import transport_class_centers


def test_early_pose_gauge_and_transport():
    # Nearly opposite per-particle means do not create within-particle variance.
    moments = torch.tensor([[14., 0., 196., 0., 196.], [-10., 0., 100., 0., 100.]],
                           dtype=torch.double).repeat_interleave(32, dim=0)[:, None]
    p = torch.ones((64, 1))
    delta, info = gauge_center_shift(moments, p, torch.zeros(64), sigma=10.)
    assert info['applied'].item()
    torch.testing.assert_close(delta, torch.tensor([[0., 1.]], dtype=torch.double))
    torch.testing.assert_close(info['raw_px'], 2*delta)
    # A quarter turn maps +x in the template to -y in the detector.
    samples = torch.tensor([[[0., 1., 1.]]])
    nxt = transport_class_centers(torch.zeros((1, 2)), delta.float(), samples, 4)
    torch.testing.assert_close(nxt, torch.tensor([[1., 0.]]), atol=1e-6, rtol=0)


def test_gauge_gates_and_anisotropic_step():
    # Six equally likely classes, 32 units of mass per half and class.
    n, k = 384, 6
    p, edge = torch.full((n, k), 1/k), torch.zeros(n)
    m = torch.zeros(n, k, 5, dtype=torch.double)
    m[:, 0] = torch.tensor([0., .4, -50.16, 0., 50.16], dtype=m.dtype)  # step y=.8
    m[:, 1] = torch.tensor([3., 0., 130., 0., 130.])  # non-concave
    m[:, 2] = torch.tensor([.1, 0., .01, 0., .01])  # deadband
    m[::2, 3] = torch.tensor([6., 0., 36., 0., 36.])
    m[1::2, 3] = torch.tensor([-2., 0., 4., 0., 4.])  # disagrees
    edge[:60] = .06
    m[:60, 4] = torch.tensor([25., 0., 625., 0., 625.])  # excluded
    delta, info = gauge_center_shift(m, p, edge, sigma=10.)
    torch.testing.assert_close(delta[0], m.new_tensor([.8, 0.]))
    assert not delta[1:].any()
    assert info['applied'].tolist() == [True, False, False, False, False, False]
    delta, _ = gauge_center_shift(m, p, edge, sigma=10., min_half_mass=32.)
    assert not delta.any()


def test_gauge_step_matches_fixed_responsibility_log_partition():
    # Compare the five sufficient statistics with direct differentiation of a
    # finite pose mixture. The off-diagonal second moment matters here.
    gen = torch.Generator().manual_seed(85)
    v = torch.randn(48, 2, 9, 2, generator=gen, dtype=torch.double)
    v[..., 1] += 1.4 * v[..., 0]
    v += v.new_tensor([[2., -1.], [-1., -2.]])[:, None]
    logp = torch.randn(*v.shape[:-1], generator=gen, dtype=v.dtype).log_softmax(-1)
    p = torch.randn(48, 2, generator=gen, dtype=v.dtype).softmax(-1)
    x, y = v.unbind(-1)
    m = torch.stack((x, y, x*x-y*y, 2*x*y, x*x+y*y), -1)
    moments = (m * logp.exp()[..., None]).sum(2)
    delta, info = gauge_center_shift(moments, p, p.new_zeros(len(p)), sigma=5.,
                                     min_half_mass=2., max_shift_px=1.)
    assert info['applied'].all()
    for c in range(2):
        def objective(d):
            correction = (v[:, c] @ d - .5 * d.square().sum()) / 25.
            return p[:, c] @ (logp[:, c] + correction).logsumexp(-1)
        zero = v.new_zeros(2)
        grad = torch.autograd.functional.jacobian(objective, zero)
        hessian = torch.autograd.functional.hessian(objective, zero)
        step = torch.linalg.solve(-hessian, grad).flip(0)
        torch.testing.assert_close(info['raw_px'][c], step)
        torch.testing.assert_close(delta[c], step / step.norm().clamp_min(1.))

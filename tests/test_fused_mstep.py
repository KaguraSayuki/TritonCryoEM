"""Single-action checks. Never fit or update a model."""
import math

import pytest

pytest.importorskip("triton", reason="Tests the Triton implementation and its CUDA/ROCm dispatch")
import torch

from triton_cryoem import _mstep, refinement_v2 as ref
from triton_cryoem.ab_initio import (
    _backproject_torch, evaluate_ctf, project_fourier, super_fibonacci_so3,
)
from triton_cryoem.relion_bridge import compact_disk

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GPU required")


def _inputs(n):
    torch.manual_seed(318)
    d = 32
    raw = torch.randn(n, d, d//2+1, dtype=torch.complex64)
    ct = torch.tensor([[14400., 13200., .7, .0197, 2.7e7, .1, 1.072, 8., -.25]]).repeat(n, 1)
    ct[:, 1] += torch.arange(n)*75
    flat, x, y = compact_disk(d, 10, torch.device("cpu"))
    coords = torch.stack((x, y), -1)
    w = torch.rand(d*(d//2+1))
    w[0] = 0.
    return raw, ct, flat, coords, w


def _check(acc, expected, tol):
    for actual, target in zip(acc.finalize_fp64(), expected):
        assert (actual.cpu()-target).norm() <= tol*target.norm()
        mirror = (-torch.arange(acc.D, device=actual.device)) % acc.D
        front = actual[..., 0]
        torch.testing.assert_close(front, front[mirror][:, mirror].conj(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_factorized_phase_axes_are_box_periodic(dtype):
    # Use a non-power-of-two box so large integer shifts can have nonzero
    # remainders. Round the inputs to the requested dtype before the oracle.
    d, width = 18, 9
    shifts = torch.tensor(
        [[2.0**120, -(2.0**120)], [2.0**40, -(2.0**60)],
         [-(2.0**40) - .125, 2.0**35 + .5], [.25, -1.5]],
        dtype=dtype,
    )
    k = torch.arange(width, dtype=torch.float64)
    angle = shifts.double().fmod(d)[..., None] * k * (2 * math.pi / d)
    expected = torch.stack((angle.cos(), angle.sin()), dim=-1)
    actual = _mstep._axes(shifts.cuda(), d, width)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-13, atol=2e-13)


def test_factorized_phase_axes_reduce_whole_turns():
    # The shift fits within the box, but shift*k is exactly 1920 periods.
    shifts = torch.tensor([[3840., -3840.]], device="cuda", dtype=torch.float64)
    value = _mstep._axes(shifts, 4096, 2049)[0, :, 2048]
    expected = torch.tensor([[1., 0.], [1., 0.]], dtype=torch.float64)
    torch.testing.assert_close(value.cpu(), expected, rtol=0, atol=2e-13)


def test_split_global_and_hermitian_accumulation():
    # Not divisible by 512. Includes an identity and a negative x orientation.
    n, keep, d = 17, 31, 32
    raw, ct, flat, coords, w = _inputs(n)
    r = super_fibonacci_so3(n*keep).reshape(n, keep, 3, 3)
    r[0, 0] = torch.eye(3)
    s = torch.randn(n, keep, 2)
    mass = torch.rand(n, keep)
    mass[1, 2] = 0.
    phase = (2*math.pi/d)*(s.double() @ coords.double().flip(1).T)
    root = (mass.double()[..., None]*w[flat].double()).sqrt()
    aligned = raw.flatten(1)[:, None, flat]*torch.exp(1j*phase)
    c = evaluate_ctf(ct.double(), coords, d)
    target = _backproject_torch((aligned*root).flatten(0, 1),
        (c[:, None]*root).flatten(0, 1), r.flatten(0, 1).double(), coords, d)
    acc = ref.InVRAMAccumulator(d)
    acc.num.fill_(2.)
    acc.den.fill_(3.)
    _mstep.global_mstep(acc, raw.cuda(), ct.cuda(), r.cuda(), s.cuda(), mass.cuda(),
                        w.cuda(), 9.8, "scatter64")
    _check(acc, (target[0]+2., target[1]+3.), 2e-12)


@pytest.mark.parametrize("method", ["auto", "centered"])
def test_local_sparse_permuted_pairs_and_tiny_mass(method):
    d = 32
    raw, ct, flat, coords, w = _inputs(2)
    flat, coords = flat[::3], coords[::3]
    obs = raw.flatten(1)[:, flat]
    base = torch.tensor([[1.2, -.7], [-.4, 2.]])
    offsets = ref.build_shift_stencil(1, .25, device="cpu")[[6, 4, 8, 0, 3, 7, 5, 1, 2]]
    rb = super_fibonacci_so3(2)
    cone = super_fibonacci_so3(3)
    p = torch.rand(2, 3, 9)*1.e-11
    post = dict(j_top=torch.arange(3).expand(2, -1), p_top_q=p, rho_top=p.sum(-1),
                active_rot=torch.tensor([[True, False, True], [True, True, False]]))
    ids, j = post["active_rot"].nonzero(as_tuple=True)
    rho = post["rho_top"][ids, j, None].clamp_min(1e-8).double()
    phase = (2*math.pi/d)*(base[ids, None].double()+offsets.double()) @ coords.double().flip(1).T
    mix = (torch.exp(1j*phase)*p[ids, j, :, None].double()).sum(1)/rho
    root = (rho*w[flat].double()).sqrt()
    c = evaluate_ctf(ct.double(), coords, d)[ids]
    target = _backproject_torch(obs[ids]*mix*root, c*root, rb[ids].double()@cone[j].double(),
                                coords, d)
    acc = ref.InVRAMAccumulator(d)
    count = ref.accumulate_whitened_soft_mstep_batch(
        acc, obs.cuda(), rb.cuda(), base.cuda(), ct.cuda(), cone.cuda(), offsets.cuda(),
        {k: v.cuda() for k, v in post.items()}, *coords.cuda().T, w[flat].cuda(), d, 10.,
        method=method)
    assert count == len(ids)
    _check(acc, target, 2e-12 if method == "auto" else 2e-6)


@pytest.mark.parametrize("case", ["unpaired", "fractional", "per_particle", "symmetry"])
def test_auto_preserves_other_layouts(monkeypatch, case):
    raw, ct, flat, coords, w = _inputs(2)
    device = "cuda"
    offsets = ref.build_shift_stencil(1, .5, device=device)
    if case == "unpaired":
        offsets[1, 0] += .125
    weight = w[flat].cuda()
    if case == "per_particle":
        weight = weight.expand(2, -1)
    group = torch.eye(3, device=device)[None] if case == "symmetry" else None
    seen = []

    def capture(grid, precision, *args, **kwargs):
        seen.append((grid.shape[0], precision.ndim, kwargs["r_cut"], kwargs["symmetry_group"]))
        return torch.zeros_like(acc.num), torch.zeros_like(acc.den)

    monkeypatch.setattr(ref, "_backproject_source_whitened_v2", capture)
    acc = ref.InVRAMAccumulator(32)
    rb = super_fibonacci_so3(2).cuda()
    p = torch.full((2, 1, 9), 1./9, device=device)
    post = dict(active_rot=torch.ones(2, 1, dtype=torch.bool, device=device),
                j_top=torch.zeros(2, 1, dtype=torch.long, device=device),
                rho_top=p.sum(-1), p_top_q=p)
    count = ref.accumulate_whitened_soft_mstep_batch(
        acc, raw.flatten(1)[:, flat].cuda(), rb, offsets[:1].expand(2, 2), ct.cuda(), rb[:1],
        offsets, post, *coords.cuda().T, weight, 32, 10.5 if case == "fractional" else 10.,
        symmetry_group=group, method="auto")
    assert count == 2 and seen == [(128, weight.ndim, 10, group)]


@pytest.mark.parametrize("method", ["scatter64", "centered"])
def test_direct_mstep_box_periodicity(method):
    d = 32
    raw, ct, flat, coords, w = (t.cuda() for t in _inputs(1))
    rot = torch.eye(3, device="cuda")[None]
    p = torch.arange(1, 10, device="cuda", dtype=torch.float64).view(1, 1, 9) / 45
    post = dict(j_top=torch.zeros(1, 1, device="cuda", dtype=torch.long),
                active_rot=torch.ones(1, 1, device="cuda", dtype=torch.bool),
                p_top_q=p, rho_top=p.sum(-1))

    def apply(shifts, offsets=None):
        acc = ref.InVRAMAccumulator(d)
        if offsets is None:
            _mstep.global_mstep(acc, raw, ct, rot[:, None], shifts[:, None],
                                post["rho_top"], w, 10, method)
        else:
            n = ref.accumulate_whitened_soft_mstep_batch(
                acc, raw.flatten(1)[:, flat], rot, shifts, ct, rot, offsets, post,
                *coords.T, w[flat], d, 10, method=method)
            assert n == 1
        return acc.finalize_fp64()

    small = torch.tensor([[0., -.125]], device="cuda", dtype=torch.float64)
    large = small + small.new_tensor([[2.0**120, -(2.0**40)]])
    offsets = ref.build_shift_stencil(1, .25, device="cuda").double()
    shifted = offsets + (2.0**40) * offsets.sign()
    # Isolate all three phase evaluations, including the local shift pairs.
    torch.testing.assert_close(apply(large), apply(small), rtol=2e-12, atol=2e-12)
    expected = apply(small, offsets)
    torch.testing.assert_close(apply(large, offsets), expected, rtol=2e-12, atol=2e-12)
    torch.testing.assert_close(apply(small, shifted), expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("method", ["scatter64", "centered"])
def test_direct_local_fractional_frequency_keeps_box_sign(method):
    # At kx = 1.5, a box along x reverses the phase in either local term.
    d = 32
    _, ct, _, _, _ = _inputs(1)
    x = torch.tensor([1.5], device="cuda")
    rot = torch.eye(3, device="cuda")[None]
    obs = torch.ones(1, 1, device="cuda", dtype=torch.complex64)
    p = torch.zeros(1, 1, 9, device="cuda", dtype=torch.float64)
    p[0, 0, 0] = 1.
    post = dict(j_top=torch.zeros(1, 1, device="cuda", dtype=torch.long),
                active_rot=torch.ones(1, 1, device="cuda", dtype=torch.bool),
                p_top_q=p, rho_top=p.sum(-1))

    def run(base, offset):
        acc = ref.InVRAMAccumulator(d)
        a = x.new_tensor([[0., offset], [.25, -.375], [.75, .125], [.125, .625]])
        offsets = torch.cat((a, -a, torch.zeros_like(a[:1])))
        n = ref.accumulate_whitened_soft_mstep_batch(
            acc, obs, rot, x.new_tensor([[0., base]]), ct.cuda(), rot, offsets, post,
            x, torch.zeros_like(x), torch.ones_like(x), d, 10, method=method)
        assert n == 1
        return acc.finalize_fp64()[0]

    expected = run(0, 2*d)
    assert expected.norm() > 0
    for value in (run(d, 2*d), run(0, d)):
        torch.testing.assert_close(value, -expected, rtol=2e-12, atol=2e-12)


def test_ht_raw_power_retains_dc():
    n, keep, d = 3, 2, 32
    raw, ct, flat, coords, _ = _inputs(n)
    obs = raw.flatten(1)[:, flat]
    volume = torch.randn(d, d, d//2+1, dtype=torch.complex64)
    r = super_fibonacci_so3(n*keep)
    s = torch.randn(n, keep, 2)
    ht = torch.rand(n, keep, dtype=torch.float64)
    noise = 1+torch.rand(len(coords))
    actual = _mstep.ht_gradient(*(t.cuda() for t in (
        volume, obs, coords, ct, r.view(n, keep, 3, 3), s, ht, noise)))
    ids = torch.arange(n).repeat_interleave(keep)
    c = evaluate_ctf(ct.double(), coords, d)[ids]
    pred = c*project_fourier(volume.to(torch.complex128), r.double(), coords)
    phi = (2*math.pi/d)*(s.reshape(-1, 2).double() @ coords.double().flip(1).T)
    aligned = obs[ids]*torch.exp(1j*phi)
    residual = pred-aligned
    mass = ht.reshape(-1, 1)/n
    root = (mass/noise).sqrt()
    grad, normal = _backproject_torch(root*residual, root*c, r.double(), coords, d)
    power = (residual.abs().square()*mass).sum(0)
    gain = (aligned.abs().square()-residual.abs().square())/noise
    score = gain[:, flat != 0].sum(-1)
    for x, target in zip(actual, (grad, normal, power, score)):
        torch.testing.assert_close(x.cpu(), target.to(x.dtype), atol=2e-6, rtol=1e-6)

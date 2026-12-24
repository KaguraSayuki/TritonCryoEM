"""Exercise real Triton M-step kernels under CPU interpretation only.

Run with TRITON_INTERPRET=1 and accelerator devices hidden in a new process.
"""
import math
import operator
import os
from types import SimpleNamespace

import numpy as np
import pytest

from mstep_cpu_reference import reference


@pytest.fixture(scope="module")
def cpu():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires a fresh TRITON_INTERPRET=1 process")
    import torch
    import triton.language as tl
    from triton_cryoem import _mstep, _refinement_kernels, refinement_v2

    assert not torch.cuda.is_initialized()
    assert type(_mstep._deposit).__name__ == "InterpretedFunction"
    # The interpreter has no HIP extern implementation. Use its CPU FP64
    # elementary functions for sin, cos and exp, leaving the kernels intact.
    with pytest.MonkeyPatch.context() as patch:
        # The interpreter implements floating-point % with NumPy fmod.
        patch.setattr(tl, "fmod", operator.mod, raising=False)
        patch.setattr(_mstep, "libdevice", tl)
        patch.setattr(_refinement_kernels, "libdevice", tl)
        yield torch, _mstep, refinement_v2
    assert not torch.cuda.is_initialized()


def _make(torch, d, n=2):
    gen = torch.Generator().manual_seed(467+d)
    c = torch.tensor([[14100., 12900., .6, .0197, 2.7e7, .1, 1.072, 7., -.25]]).repeat(n, 1)
    c[:, 0] += torch.arange(n)*74
    shape = (d, d, d//2+1)
    acc = SimpleNamespace(D=d, H=shape[2], device=torch.device("cpu"), mode="fp64",
                          num=torch.full(shape, .25, dtype=torch.complex128),
                          den=torch.full(shape, .5, dtype=torch.float64))
    # Test accumulation on a nontrivial Hermitian pair, not just zero-fill.
    acc.num[1, 2, 0] += 1j
    acc.num[-1, -2, 0] -= 1j
    return acc, c, gen


def _rotations(torch, n, gen):
    q, _ = torch.linalg.qr(torch.randn(n, 3, 3, generator=gen, dtype=torch.float64))
    q[:, :, -1] *= torch.linalg.det(q)[:, None]
    q[0] = torch.eye(3)
    q[1] = torch.diag(torch.tensor([-1., 1., -1.]))
    return q.float()


def _check(name, acc, expected):
    errors = []
    mirror = -np.arange(acc.D) % acc.D
    for out, ref, start in zip((acc.num.numpy(), acc.den.numpy()), expected, (.25, .5)):
        diff = np.abs(out-ref)
        delta = ref-start
        if np.iscomplexobj(delta):
            delta[1, 2, 0] -= 1j
            delta[-1, -2, 0] += 1j
        rel = np.linalg.norm(diff.ravel())/max(1e-24, np.linalg.norm(delta.ravel()))
        errors.append((rel, diff.max()))
        np.testing.assert_allclose(out, ref, rtol=3e-12, atol=3e-12)
        for face in (0, -1):
            np.testing.assert_array_equal(out[..., face], out[..., face][mirror][:, mirror].conj())
    print(name, "rel/max", *(f"{a:.4g}/{b:.4g}" for a, b in errors))


@pytest.mark.parametrize("radius", [128*1.072/6, 128*1.072/2.7])
def test_global(cpu, radius, monkeypatch):
    torch, ms, _ = cpu
    n, t, d = 2, 2, 128
    acc, ct, gen = _make(torch, d)
    images = torch.randn(n, d, d//2+1, generator=gen, dtype=torch.complex64)
    r = _rotations(torch, n*t, gen)
    s = torch.randn(n, t, 2, generator=gen)*7
    p = torch.tensor([[.35, .65], [0., 1.]], dtype=torch.float64)
    w = torch.rand(d*(d//2+1), generator=gen)
    w[0] = .75
    flat, x, y = ms._coords_v2(images.device, d, math.ceil(radius))
    target = reference(d, images.flatten(1)[:, flat], ct, x, y, w[flat], r, np.repeat(np.arange(n), t),
                       s.flatten(0, 1), np.zeros((1, 2)), p.reshape(-1, 1), p.flatten(), acc.num, acc.den)
    active = []
    partitions = ms._partitions

    def capture(acc, r, method):
        active.append(method)
        return partitions(acc, r, method)

    monkeypatch.setattr(ms, "_partitions", capture)
    for method in ("scatter64", "factorized", None):
        out, _, _ = _make(torch, d)
        options = {} if method is None else {"method": method}
        ms.global_mstep(out, images, ct, r.view(n, t, 3, 3), s, p, w, radius, **options)
        assert active[-1] == (method or "factorized")
        _check(f"global D={d} r={radius:.3f} K={len(x)} {method}", out, target)


@pytest.mark.parametrize("d,radius,sparse", [(128, 60, False), (192, 93, False), (128, 60, True)])
def test_local(cpu, d, radius, sparse):
    torch, _, ref = cpu
    acc, ct, gen = _make(torch, d)
    # Keep both sides of the partition, the DC and the last valid frequency.
    rows = [(x, y) for y in range(-radius, radius+1) for x in range(radius+1)
            if x*x+y*y <= radius**2 and (x or y >= 0) and
            (not sparse or x*x+y*y <= 100 or (x+13*y) % 79 == 0
             or (y == 0 and x in (14, 15, 16, radius)))]
    coords = sorted(rows, key=lambda p: (p[1] % d, p[0]))
    x, y = torch.tensor(coords, dtype=torch.int32).T
    obs = torch.randn(2, len(x), generator=gen,
                      dtype=torch.complex128 if d == 192 else torch.complex64)
    w = .2+torch.rand(len(x), generator=gen)
    base = torch.tensor([[1.25, -.7], [-.4, 2.]])
    offsets = torch.tensor([[.2, -.1], [.4, .7], [.5, 0.], [0., .6]])
    offsets = torch.cat((offsets, -offsets, torch.zeros(1, 2)))[[6, 4, 8, 0, 3, 7, 5, 1, 2]]
    rb, cone = _rotations(torch, 2, gen), _rotations(torch, 4, gen)
    p = torch.rand(2, 4, 9, generator=gen)
    p[1] *= 1.e-11
    active = torch.tensor([[True, False, True, False], [False, True, False, True]])
    j = torch.tensor([[0, 2, 3, 1], [3, 1, 0, 2]])
    post = dict(j_top=j, active_rot=active, p_top_q=p, rho_top=p.sum(-1))
    ids, slot = active.nonzero(as_tuple=True)
    rotations = rb[ids].double() @ cone[j[ids, slot]].double()
    rho = post["rho_top"][ids, slot].clamp_min(1.e-8)
    target = reference(d, obs, ct, x, y, w, rotations, ids, base[ids], offsets, p[ids, slot],
                       rho, acc.num, acc.den)
    for method in ("scatter64", "factorized"):
        out, _, _ = _make(torch, d)
        count = ref.accumulate_whitened_soft_mstep_batch(
            out, obs, rb, base, ct, cone, offsets, post, x, y, w, d, radius, method=method)
        assert count == len(ids)
        _check(f"local D={d} r={radius} K={len(x)} {method}", out, target)


@pytest.mark.parametrize("case,expected", [
    ("default", "factorized"), ("float", "scatter64"), ("symmetry", "legacy"),
    ("strided", "legacy"), ("fractional", "legacy"), ("unpaired", "legacy"),
    ("per_particle", "legacy"), ("duplicate", "legacy"),
])
def test_local_default_dispatch(cpu, monkeypatch, case, expected):
    torch, ms, ref = cpu
    acc = ref.InVRAMAccumulator(16, device="cpu")
    ct = torch.zeros(1, 9)
    if case == "strided":
        acc.num = acc.num.transpose(0, 1)
    offsets = ref.build_shift_stencil(1, .25, device="cpu")
    if case == "unpaired":
        offsets[1, 0] += .125
    x = torch.tensor([0, 1, 2 if case != "duplicate" else 1])
    if case == "float":
        x = x.float()
    y = torch.zeros_like(x)
    w = torch.ones((1, 3) if case == "per_particle" else (3,))
    rotations = torch.eye(3)[None]
    post = dict(j_top=torch.zeros(1, 1, dtype=torch.long),
                p_top_q=torch.full((1, 1, 9), 1./9), rho_top=torch.ones(1, 1),
                active_rot=torch.ones(1, 1, dtype=torch.bool))
    calls = []

    def compact(*args):
        calls.append(args[13])

    def legacy(*args, **kwargs):
        calls.append("legacy")
        return torch.zeros_like(acc.num), torch.zeros_like(acc.den)

    monkeypatch.setattr(ms, "local_mstep", compact)
    monkeypatch.setattr(ref, "_backproject_source_whitened_v2", legacy)
    n = ref.accumulate_whitened_soft_mstep_batch(
        acc, torch.ones(1, 3, dtype=torch.complex64), rotations, torch.zeros(1, 2),
        ct, rotations, offsets, post, x, y, w, 16, 4.5 if case == "fractional" else 4,
        symmetry_group=rotations if case == "symmetry" else None)
    assert n == 1 and calls == [expected]


def test_repeated_batches_and_shared_partitions(cpu):
    torch, ms, _ = cpu
    d, radius, keep = 32, 7.25, 9
    acc, ct, gen = _make(torch, d)
    images = torch.randn(2, d, d//2+1, generator=gen, dtype=torch.complex64)
    r = _rotations(torch, 2*keep, gen).reshape(2, keep, 3, 3)
    s = torch.randn(2, keep, 2, generator=gen)
    w = torch.ones(d*(d//2+1))
    p = torch.rand(2, keep, generator=gen)
    flat, x, y = ms._coords_v2(images.device, d, math.ceil(radius))
    target = reference(d, images.flatten(1)[:, flat], ct, x, y, w[flat], r.flatten(0, 1),
                       np.repeat([0, 1], keep), s.flatten(0, 1), np.zeros((1, 2)),
                       p.reshape(-1, 1), p.flatten(), acc.num, acc.den)
    for n in range(2):
        ix = slice(n, n+1)
        ms.global_mstep(acc, images[ix], ct[ix], r[ix], s[ix], p[ix], w, radius, "factorized")
    _check("two batches", acc, target)

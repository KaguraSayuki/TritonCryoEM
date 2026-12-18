"""Two CTF passes through the real local E-step kernels in a CPU interpreter."""
import math
import operator
import os

import pytest


@pytest.fixture(scope="module")
def cpu():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires a fresh TRITON_INTERPRET=1 process with devices hidden")
    import torch
    import triton.language as tl
    from triton_cryoem import _kernels_v1, _kernels_v2, _refinement_kernels
    from triton_cryoem import refinement_v2 as ref

    assert not torch.cuda.is_initialized()
    assert type(ref._prep_local_cone_features_kernel).__name__ == "InterpretedFunction"
    # Replace unavailable HIP externs with interpreter math. Floating '%' in
    # Triton has fmod semantics. A single config prevents device autotuning.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tl, "fmod", operator.mod, raising=False)
        # CTF, shift and cone kernels each resolve globals in their defining module.
        for module in (_kernels_v1, _kernels_v2, _refinement_kernels):
            patch.setattr(module, "libdevice", tl)
        patch.setattr(ref, "_target_key", lambda device: "cpu")
        kernel = ref._local_cone_score_kernel
        patch.setattr(kernel, "configs", kernel.configs[:1])
        yield torch, ref
    assert not torch.cuda.is_initialized()


def _example(torch, ref):
    g = torch.Generator().manual_seed(350)
    d = 32
    volume = torch.randn(d, d, d//2+1, generator=g, dtype=torch.complex64)
    volume[0, 0, 0] = 1 + 3j  # A reflected imaginary DC must never enter the cache.
    xy = [(x, y) for y in range(-11, 12) for x in range(12)
          if (x or y >= 0) and x*x + y*y <= 121]
    kx, ky = torch.tensor(xy, dtype=torch.int32).T.contiguous()
    y = torch.randn(2, len(kx), generator=g, dtype=torch.complex64)
    w = torch.rand(len(kx), generator=g)
    rb = torch.eye(3).repeat(2, 1, 1)
    rb[1] = torch.diag(torch.tensor([-1., 1., -1.]))
    sb = torch.tensor([[.35, -1.75], [257.25, -128.75]])
    ctf = torch.tensor([[14350., 13800., .6, .0197, 2.7e7, .1, 1.072, 7., -.25]]).repeat(2, 1)
    cone, _ = ref.build_bcc_so3_cone_grid(1., 2.8)
    shifts = ref.build_shift_stencil(1, .25).roll(3, dims=0)
    ctf2 = ctf.clone()
    ctf2[0, :2] += 350.
    return [volume, y, rb, sb, ctf, cone[:3], shifts, kx, ky, w], ctf2


def _direct64(torch, args, ctf):
    from triton_cryoem.ab_initio import evaluate_ctf, project_fourier

    volume, y, rb, sb, _, cone, shifts, kx, ky, w = args
    xy = torch.stack((kx, ky), dim=1).double()
    rotations = (rb.double()[:, None] @ cone.double()).flatten(0, 1)
    v = project_fourier(volume.to(torch.complex128), rotations, xy).view(len(y), len(cone), -1)
    c = evaluate_ctf(ctf.double(), xy, 128)
    delta = sb.double()[:, None, :] + shifts.double()
    phase = (delta.flip(-1) @ xy.T) * (-2 * math.pi / 128)
    pred = v[:, :, None] * (c[:, None] * torch.exp(1j * phase))[:, None]
    return ((y[:, None, None] - pred).abs().square() * w).sum(-1)


@pytest.mark.parametrize("paired", [True, False])
def test_replay_matches_two_full_scores(cpu, paired, monkeypatch):
    torch, ref = cpu
    args, ctf2 = _example(torch, ref)
    kw = dict(d0=128, paired_shifts=paired)
    old = ref.triton_estep_local_cone(*args, **kw)
    updated = ref.triton_estep_local_cone(*args[:4], ctf2, *args[5:], **kw)
    assert not torch.equal(old[0], updated[0])
    assert torch.equal(old[1], updated[1])

    first, rescore = ref.triton_estep_local_cone_rescorable(*args, **kw)
    assert torch.equal(old, first)
    if paired:
        monkeypatch.setattr(ref, "_cone_shift_pairs", lambda _: pytest.fail("rebuilt shift plan"))
    with pytest.raises(ValueError, match="updated CTF"):
        rescore(ctf2[:1])
    second = rescore(ctf2)
    with pytest.raises(RuntimeError, match="once"):
        rescore(ctf2)
    assert torch.equal(second, updated)
    for scores, params in [(first, args[4]), (second, ctf2)]:
        target = _direct64(torch, args, params)
        rel = (scores.double() - target).norm() / target.norm()
        print("paired", paired, "relative L2", f"{rel.item():.4g}")
        torch.testing.assert_close(scores.double(), target, rtol=2e-5, atol=1e-5)
        assert torch.equal(scores.flatten(1).argmin(1), target.flatten(1).argmin(1))


def test_default_cone_and_defocus_dispatch(cpu, monkeypatch):
    torch, ref = cpu
    args, _ = _example(torch, ref)
    pairs = ref._cone_shift_pairs
    used = []

    def paired(offsets):
        result = pairs(offsets)
        used.append(result is not None)
        return result

    monkeypatch.setattr(ref, "_cone_shift_pairs", paired)
    ref.triton_estep_local_cone(*args, d0=128)
    args[6][1, 0] += .125
    output = ref.triton_estep_local_cone(*args, d0=128)
    assert used == [True, False]
    assert torch.equal(output, ref.triton_estep_local_cone(*args, d0=128, paired_shifts=False))

    reduce = ref._paired_defocus_reduce
    calls = []

    def capture(*params):
        calls.append(params[-1])
        return reduce(*params)

    monkeypatch.setattr(ref, "_paired_defocus_reduce", capture)
    for symmetric in (True, False):
        delta = torch.tensor([150., 0., -150. if symmetric else -175.])
        inputs = (*args[:5], delta, *args[7:])
        output = ref.triton_refine_defocus_1d(*inputs, d0=128)
        baseline = ref.triton_refine_defocus_1d(*inputs, d0=128, method="baseline")
        torch.testing.assert_close(output, baseline, rtol=3e-6, atol=1e-4)
        if not symmetric:
            assert torch.equal(output, baseline)
    assert calls == [None]


@pytest.mark.parametrize("fallback", ["budget", "volume", "offsets", "inference"])
def test_rescore_fallback(cpu, fallback, monkeypatch):
    torch, ref = cpu
    args, ctf2 = _example(torch, ref)
    if fallback == "inference":
        with torch.inference_mode():
            args[0] = args[0].clone()
    budget = 0 if fallback == "budget" else 256 * 1024**2
    _, rescore = ref.triton_estep_local_cone_rescorable(*args, d0=128, max_cache_bytes=budget)
    if fallback == "volume":
        args[0].mul_(1.25)
    if fallback == "offsets":
        args[6][1, 0] += .125  # also makes the stencil asymmetric
    fresh = ref.triton_estep_local_cone(*args[:4], ctf2, *args[5:], d0=128, paired_shifts=True)
    original = ref._cone_shift_pairs
    calls = []
    def check(offsets):
        calls.append(True)
        return original(offsets)
    monkeypatch.setattr(ref, "_cone_shift_pairs", check)
    assert torch.equal(rescore(ctf2), fresh)
    assert len(calls) == 1

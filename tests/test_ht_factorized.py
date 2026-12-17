"""Frozen HT actions on an integer disk and the final fractional disk."""
import argparse
import itertools
import math
import sys

import pytest
import torch

from benchmarks.cryoem.jitter4.conditional import D, K, Q, accumulate, operator_options, parse_fit_args
if torch.cuda.is_available():
    from triton_cryoem._mstep import ht_gradient
from triton_cryoem.ab_initio import _backproject_torch, evaluate_ctf, fourier_coordinates, super_fibonacci_so3


def _reference(volume, compact, coords, ct, rotations, translations, ht_weights, noise_k):
    """FP64 CPU. Use the polar form of astigmatism, direct tents and a scatter adjoint."""
    n, samples = ht_weights.shape
    d = len(volume)
    vol = volume.cpu().to(torch.complex128)
    coords = coords.cpu()
    k = coords.double()
    r = rotations.cpu().double().reshape(-1, 3, 3)
    s = translations.cpu().double().reshape(-1, 2)
    # The original factor samples cancels the normalization by n*samples.
    mass = ht_weights.cpu().double().reshape(-1, 1)/n
    noise = noise_k.cpu().double()
    ix = torch.arange(n).repeat_interleave(samples)
    du, dv, angle, lam, cs, amp, px, bf, phase = ct.cpu().double().split(1, dim=1)
    theta = torch.atan2(k[:, 1], k[:, 0])
    defocus = .5*((du+dv)+(du-dv)*torch.cos(2*(theta-angle)))
    r2 = k.square().sum(-1)/(d*px).square()
    chi = math.pi*lam*r2*(defocus-.5*cs*lam.square()*r2)+phase
    c = (-torch.exp(-.25*bf*r2)*(
        (1-amp.square()).sqrt()*chi.sin()+amp*chi.cos()
    ))[ix]

    points = k @ r[:, :, :2].transpose(1, 2)
    flip = points[..., 0] < 0
    u = torch.where(flip[..., None], -points, points)
    base = u.floor().long()
    projection = vol.new_zeros(u.shape[:2])
    for corner in itertools.product((0, 1), repeat=3):
        xyz = base + torch.tensor(corner)
        x, y, z = xyz.unbind(-1)
        tent = (1-(xyz-u).abs()).prod(-1)
        projection += vol[z % d, y % d, x]*tent
    projection = torch.where(flip, projection.conj(), projection)
    dc = (coords == 0).all(-1)
    projection[:, dc] = projection[:, dc].real.to(torch.complex128)
    pred = projection*c
    aligned = compact.cpu().to(torch.complex128)[ix]*torch.exp((2j*math.pi/d)*(s @ k.flip(1).T))
    residual = pred-aligned
    # The raw residual power retains DC. The Cartesian likelihood and both
    # adjoint statistics omit DC. The per-pose score carries no HT weight.
    power = (mass*residual.abs().square()).sum(0)
    gain = (2*(aligned*pred.conj()).real-pred.abs().square())/noise
    cart = gain[:, ~dc].sum(-1)
    root = (mass/noise).sqrt()
    gn, gd = _backproject_torch(residual*root, c*root, r, coords, d)
    return gn, gd, power, cart


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GPU required")
@pytest.mark.parametrize("radius,n,keep", [(12., 2, 3), (22.87, 3, 1)])
def test_factorized_ht_action(radius, n, keep):
    d = 128
    rng = torch.Generator().manual_seed(712)
    k = fourier_coordinates(d, radius)
    active = k.ne(0).any(1)
    mirror = -torch.arange(d) % d
    v = torch.randn(d, d, d//2+1, dtype=torch.complex64, generator=rng)
    v[..., 0] = (v[..., 0] + v[mirror][:, mirror, 0].conj()) / 2
    v[..., -1] = 0
    y = torch.randn(n, len(k), dtype=torch.complex64, generator=rng)
    if keep == 1:
        v.fill_(1)
        y.zero_()
    y[:, ~active] = 5.
    ct = torch.tensor([[14400., 13200., .7, .0197, 2.7e7, .1, 1.072, 8., -.25]]).repeat(n, 1)
    ct[:, 1] += torch.arange(n)*75
    r = super_fibonacci_so3(n*keep)
    r[0], r[1] = torch.eye(3), torch.diag(torch.tensor([-1., 1., -1.]))
    s = 7*torch.randn(n, keep, 2, generator=rng)
    h = .1 + torch.rand(n, keep, generator=rng, dtype=torch.float64)
    noise = .5 + torch.rand(len(k), generator=rng)
    args = (v, y, k, ct, r.reshape(n, keep, 3, 3), s, h, noise)
    actual = ht_gradient(*(t.cuda() for t in args), method="factorized")
    g, normal, power, score = (t.cpu() for t in actual)
    for out, ref in zip((g, normal, power, score), _reference(*args)):
        assert out.dtype == (torch.complex64 if ref.is_complex() else torch.float32)
        torch.testing.assert_close(out.to(ref.dtype), ref, rtol=1e-6, atol=2e-7)

    # Each trilinear stencil lies within sqrt(3) of the rotated sample.
    a = torch.minimum(torch.arange(d), mirror).square()
    outside = a[:, None, None]+a[None, :, None]+a[None, None, :d//2+1] > (radius+math.sqrt(3))**2
    for out in (g, normal):
        assert not out[outside].count_nonzero()
        face = out[..., 0]
        assert torch.equal(face, face[mirror][:, mirror].conj())
    assert normal[0, 0, 0] > 0  # Oblique non-DC samples reach the origin.
    if keep == 1:
        torch.testing.assert_close(g.real, normal)
        assert not g.imag.count_nonzero()

    # Partition of unity with the two half-spectrum boundary faces counted once.
    mass = h.sum(1, keepdim=True)/n
    c = evaluate_ctf(ct.double(), k, d)
    rhs = (2*mass*c.square()/noise)[:, active].sum()
    lhs = 2*normal.double().sum()-normal[..., (0, -1)].double().sum()
    torch.testing.assert_close(lhs, rhs, rtol=1e-6, atol=1e-7)

    # Individual scores are unweighted. Only the raw residual power retains DC.
    energy = (mass*y.to(torch.complex128).abs().square()).sum(0)
    gain = ((energy-power.double())/noise)[active].sum()
    torch.testing.assert_close((h.flatten()*score).sum()/n, gain, rtol=2e-6, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GPU required")
def test_ht_support_guard_and_noise():
    # |Rk| can reach the Nyquist face. The small-box path must use the full
    # adjoint here, even though there are only three independent observations.
    d = 32
    k = torch.tensor([[0, 0], [12, 10], [3, -4]])
    r = torch.tensor([[.8, .6, 0.], [-.6, .8, 0.], [0., 0., 1.]])
    ct = torch.tensor([[13400., 12900., .3, .0197, 2.7e7, .1, 1.072, 0., .6]])
    args = (torch.ones(d, d, d//2+1, dtype=torch.complex64),
            torch.tensor([[1j, 2-3j, 4+2j]]), k, ct, r.view(1, 1, 3, 3),
            torch.tensor([[[1.25, -3.5]]]), torch.tensor([[.3]]), torch.ones(3))
    device_args = [x.cuda() for x in args]
    outputs = ht_gradient(*device_args, method="factorized")
    assert outputs[1][..., -1].count_nonzero()
    for x, target in zip(outputs, _reference(*args)):
        torch.testing.assert_close(x.cpu().to(target.dtype), target, rtol=1e-6, atol=2e-7)
    for invalid in (0., -1., float("nan"), float("inf")):
        device_args[-1][1] = invalid
        with pytest.raises(ValueError, match="Noise"):
            ht_gradient(*device_args, method="factorized")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GPU required")
@pytest.mark.parametrize("radius", [8., 20.])
def test_phase1_auto_matches_frozen_fp64(radius):
    # An incomplete batch with a permuted disk and a zero-weight pose whose
    # diagnostic score must still be computed. Exercise both phase choices.
    d, t = 128, 15
    rng = torch.Generator().manual_seed(710)
    k = fourier_coordinates(d, radius).roll(17, 0)
    v = torch.randn(d, d, d//2+1, dtype=torch.complex64, generator=rng)
    y = torch.randn(1, len(k), dtype=torch.complex64, generator=rng)
    ct = torch.tensor([[15400., 13100., .3, .0197, 2.7e7, .1, 1.072, 6., .2]])
    r = super_fibonacci_so3(t).unsqueeze(0)
    s = 12*torch.randn(1, t, 2, generator=rng)
    h = torch.linspace(0., .75, t, dtype=torch.float64)[None, :]
    args = (v, y, k, ct, r, s, h, 1+torch.rand(len(k), generator=rng))
    actual = ht_gradient(*(x.cuda() for x in args))
    for x, target in zip(actual, _reference(*args)):
        torch.testing.assert_close(x.cpu().to(target.dtype), target, rtol=1e-6, atol=2e-7)


def test_operator_options(monkeypatch):
    def options(*argv, nq=Q):
        parser = argparse.ArgumentParser()
        parser.add_argument("--cpu", action="store_true")
        monkeypatch.setattr(sys, "argv", ["fit", *argv])
        return operator_options(parse_fit_args(parser), nq)

    monkeypatch.setattr(torch.version, "hip", "test")
    assert options() == dict(factorized_estep=True, coeff_storage="fp32", legacy_ht=False)
    assert not options(nq=1)["factorized_estep"]
    assert options("--fp16-coefficients")["coeff_storage"] == "fp16"
    assert options("--factorized-estep")["coeff_storage"] is None
    assert options("--legacy-estep", "--legacy-ht") == options("--cpu") == dict(
        factorized_estep=False, coeff_storage=None, legacy_ht=True)
    with pytest.raises(SystemExit):
        options("--legacy-estep", "--shift-contiguous")


@pytest.mark.parametrize("radius,nq", [(8, 1), (16, Q)])
@pytest.mark.skipif(not (torch.version.hip and torch.cuda.is_available()), reason="requires ROCm")
def test_conditional_ht(radius, nq):
    # Expand every orientation x shift explicitly in the FP64 oracle.
    rng = torch.Generator().manual_seed(1191)
    n = 2
    freq = fourier_coordinates(D, radius)
    shells = freq.float().norm(dim=-1).round().long()
    volume = torch.fft.rfftn(torch.randn((D,)*3, generator=rng), norm="ortho")
    raw = torch.randn(n, D, D//2+1, dtype=torch.complex64, generator=rng)
    ct = torch.tensor([[14400., 13200., .7, .0197, 2.7e7, .1, 1.072, 8., -.25]]).repeat(n, 1)
    noise = .5 + torch.rand(D//2+1, generator=rng)
    rot = super_fibonacci_so3(n*K).view(n, K, 3, 3)
    post = torch.randn(n, K, nq, generator=rng).softmax(-1)
    ht = torch.rand(n, K, generator=rng)
    shifts = 3*torch.randn(n, nq, 2, generator=rng)
    compact = raw[:, freq[:, 1] % D, freq[:, 0]]
    target = _reference(volume, compact, freq, ct, rot.repeat_interleave(nq, 1),
                        shifts.repeat(1, K, 1), (ht.double()[:, :, None]*post).flatten(1), noise[shells])
    batch = [x.cuda() for x in (volume, raw, ct, freq, shells, noise, rot, post, ht, shifts)]
    for legacy, bound in ((True, .005), (False, 2.e-5)):
        actual = accumulate(*batch, legacy_ht=legacy)
        errors = [float((x.cpu() - y).norm()/y.norm()) for x, y in zip(actual, target)]
        print(f"R={radius} legacy={legacy} rel grad/normal/power", *errors)
        assert all(err < bound for err in errors)

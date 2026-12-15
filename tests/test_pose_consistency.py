"""Small dense oracle for banded posterior overlaps and class-frame moments."""
import math

import torch

from triton_cryoem.class2d import PolarClass2D
from triton_cryoem.polar_ring_fft import PolarRingGrid
from triton_cryoem.pose_consistency import PoseConsistency, frequency_groups, pose_moments


def test_joint_agreement_dense():
    rng = torch.Generator().manual_seed(50315)
    d, n, k, a, q = 32, 3, 4, 32, 11

    def normal(*size):
        return torch.randn(*size, generator=rng, dtype=torch.float64)

    g = PolarRingGrid(d, radius=7., n_phi=a, n_rings=14, bandlimit=7, dtype=torch.float64, device="cpu")
    model = PolarClass2D(torch.fft.rfft2(normal(k, d, d), norm="ortho"), grid=g, matrix_dtype=torch.float64)
    y = torch.fft.rfft2(normal(n, d, d), norm="ortho")
    ct = normal(n, 14, a//2).repeat(1, 1, 2)
    w = normal(14, a//2).square().repeat(1, 2) / 8
    shifts = 4 * normal(n, q, 2)
    prior = normal(n, q)
    prior[:, :3] -= math.log(9)
    prior = prior.log_softmax(1)
    temp = 1.45
    prep = model.prepare_observations(y, shifts=shifts, ctf=ct, weights=w, shift_chunk_size=4, fold_energy=True)

    def reference_rows():
        return model.score_online_lse(None, prepared_observations=prep, temperature=temp, topk=3,
                                      shift_log_prior=prior, return_pose_marginals=True)[1]

    full = reference_rows()
    mean = (shifts * full.logsumexp(-1).softmax(1)[..., None]).sum(1)
    masks, frac = frequency_groups(model.scorer, w, ct.square().mean(0))
    assert abs(frac.sum() - 1.) < 1.e-12
    out = PoseConsistency(model.scorer, masks)(prep, prior, full, shifts, mean, temperature=temp)
    assert torch.equal(reference_rows(), full)
    scores = torch.stack([model.scorer.score(y, shifts=shifts, ctf=ct, weights=w * m[:, None])
                          for m in masks])
    logits = len(masks) * scores / temp + prior[None, :, :, None, None]
    lp = logits.flatten(2).log_softmax(-1).view_as(logits)
    check = lambda x, y: torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-10)
    check(logits.mean(0).logsumexp(-1), full)
    for key, logp in [("csa", lp), ("cs", lp.logsumexp(-1)), ("c", lp.logsumexp((2, 4))),
                      ("s", lp.logsumexp((3, 4)))]:
        check(out["log_b_" + key], logp.mean(0).flatten(1).logsumexp(1))
    assert (out["log_b_csa"] <= out["log_b_cs"]).all()
    assert (out["log_b_cs"] <= out["log_b_c"]).all()
    local = (shifts - mean[:, None]).norm(dim=-1) <= 4.
    check(out["log_local_mass"], lp.masked_fill(~local[None, :, :, None, None], -torch.inf)
          .flatten(2).logsumexp(-1).mean(0))
    p = logits.mean(0).transpose(1, 2).flatten(2).softmax(2).view(n, k, q, a)
    sy, sx = shifts.unbind(-1)
    x = sx[..., None] * g.angles.cos() - sy[..., None] * g.angles.sin()
    yrot = sx[..., None] * g.angles.sin() + sy[..., None] * g.angles.cos()
    moments = [x, yrot, x*x-yrot*yrot, 2*x*yrot, x*x+yrot*yrot]
    check(out["gauge_moments"], torch.stack([(p*v[:, None]).sum((2, 3)) for v in moments], -1))
    # Early updates use a single, unit-temperature pass with production shift weights.
    _, marginal = model.score_online_lse(None, prepared_observations=prep, topk=3,
                                         shift_log_prior=prior, return_pose_marginals=True)
    pose_p = (scores.sum(0) + prior[:, :, None, None]).transpose(1, 2).flatten(2).softmax(2).view(n,k,q,a)
    check(pose_moments(model.scorer, prep, marginal, shifts),
          torch.stack([(pose_p*v[:, None]).sum((2, 3)) for v in moments], -1))


def test_reuse_normal_equations():
    from types import SimpleNamespace
    from triton_cryoem.harmonic_reuse import reuse_statistics, tapered_model
    from triton_cryoem.class2d import PolarClass2DNormal
    rng = torch.Generator().manual_seed(219)
    d, n, k, a, q = 32, 4, 3, 32, 15
    def normal(*size):
        return torch.randn(*size, generator=rng, dtype=torch.float64)
    g = PolarRingGrid(d, radius=7., n_phi=a, n_rings=14, bandlimit=7, dtype=torch.float64, device="cpu")
    maps = torch.fft.rfft2(normal(k, d, d), norm="ortho")
    model = PolarClass2D(maps, grid=g, matrix_dtype=torch.float64)
    y = torch.fft.rfft2(normal(n, d, d), norm="ortho")
    ct = normal(n, 14, a//2).repeat(1, 1, 2)
    w = normal(14, a//2).square().repeat(1, 2) / 8
    shifts = 4 * normal(n, q, 2)
    taper = torch.linspace(0.001, 1., 14, dtype=w.dtype)
    prep = model.prepare_observations(y, shifts=shifts, ctf=ct, weights=w, shift_chunk_size=4, fold_energy=True)
    _, base = model.score_online_lse(y, ctf=ct, shifts=shifts, weights=w*taper[:, None], topk=3,
                                     return_pose_marginals=True)
    _, test = tapered_model(model, taper).score_online_lse(None, prepared_observations=prep, topk=3,
                                                          return_pose_marginals=True)
    torch.testing.assert_close(base, test, rtol=1e-10, atol=1e-10)
    s = SimpleNamespace(top_indices=torch.randint(0, q*k*a, (n, 9), generator=rng),
                        ht_weights=normal(n, 9).abs())
    ref, alt = (PolarClass2DNormal(g, k, half_angle=True) for _ in range(2))
    ref.accumulate(None, ct, w, *model.decode_poses(s, shifts), s.ht_weights, raw_particles=y)
    reuse_statistics(prep, s, alt)
    area = g.quadrature_weights
    torch.testing.assert_close(alt.adjoint(area*alt.cross), ref.adjoint(area*ref.cross), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(alt._weighted_normal(maps, area*alt.energy),
                               ref._weighted_normal(maps, area*ref.energy), rtol=1e-10, atol=1e-10)

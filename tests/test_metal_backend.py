"""Darwin/MPS integration, compared with independent host implementations."""

import itertools
import json
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")


def fixture():
    from triton_cryoem import ab_initio as a, build_shift_stencil, build_bcc_so3_cone_grid

    gen = torch.Generator().manual_seed(1049)
    d, n = 24, 7
    v = torch.fft.rfftn(torch.randn(d, d, d, generator=gen), norm="ortho")
    c = a.fourier_coordinates(d, 10)[::2].int()
    c = torch.cat((c[(c != 0).any(1)], torch.zeros((1, 2), dtype=c.dtype)))
    y = torch.randn((n, len(c)), generator=gen, dtype=torch.complex64)
    y[:, -1] = y[:, -1].real.clone()
    r = a.super_fibonacci_so3(n)
    r[0] = torch.eye(3)
    shifts = torch.randn((n, 2), generator=gen) * 3.1
    ct = torch.tensor([12850.0, 15100.0, 0.37, 0.019687, 2.7e7, 0.10, 1.34, 6.0, 0.13]).repeat(n, 1)
    ct[:, 0] += torch.arange(n) * 385.0
    cone, prior = build_bcc_so3_cone_grid(4.0, 4.0)
    offsets = build_shift_stencil(1, 0.55)
    w = torch.rand(len(c), generator=gen)
    return v, y, r, shifts, ct, cone, offsets, c[:, 0].contiguous(), c[:, 1].contiguous(), w


def mps(*tensors):
    return tuple(t.contiguous().to("mps") for t in tensors)


def relative(x, y):
    x, y = x.cpu(), torch.as_tensor(y)
    return float((x - y).norm() / y.norm().clamp_min(1e-15))


def test_cone_defocus_and_rescore():
    from triton_cryoem import distributed as cpu, refinement_v2 as ref

    args = fixture()
    v, y, r, s, ct, cone, offsets, x, z, w = args
    d = len(v)
    expected = cpu._cpu_local_cone(*args, d0=d)
    score, rescore = ref.triton_estep_local_cone_rescorable(*mps(*args), d0=d)
    assert relative(score, expected) < 1e-5
    assert torch.equal(score.cpu().flatten(1).argmin(1), expected.flatten(1).argmin(1))
    new = ct.clone()
    new[:, :2] += 125
    updated = rescore(new.to("mps"))
    expected = cpu._cpu_local_cone(v, y, r, s, new, cone, offsets, x, z, w, d0=d)
    assert relative(updated, expected) < 1e-5
    with pytest.raises(RuntimeError):
        rescore(new.to("mps"))
    delta = torch.arange(-200, 225, 25, dtype=torch.float32)
    params = v, y, r, s, ct, delta, x, z, w
    expected = cpu._cpu_refine_defocus(*params, d0=d)
    actual = ref.triton_refine_defocus_1d(*mps(*params), d0=d, chunk_size=4)
    assert relative(actual, expected) < 1e-5
    assert torch.equal(actual.cpu().argmin(1), expected.argmin(1))


@pytest.mark.parametrize("mode,tolerance", [("fp64", 3e-12), ("twosum_fp32", 7e-5)])
def test_soft_mstep_against_numpy(mode, tolerance):
    from mstep_cpu_reference import reference
    from triton_cryoem import refinement_v2 as ref

    v, y, r, s, ct, cone, offsets, x, z, w = fixture()
    d = len(v)
    rand = torch.randn(
        (len(y), len(cone), len(offsets)), generator=torch.Generator().manual_seed(2993)
    )
    post = ref.select_posterior_topk(
        rand, torch.zeros(len(cone)), max_rot_keep=4, enforce_mass_target=False
    )
    acc = ref.InVRAMAccumulator(d, "mps", mode)
    ids, slot = post["active_rot"].nonzero(as_tuple=True)
    idx = post["j_top"][ids, slot]
    prob = post["p_top_q"][ids, slot]
    rho = post["rho_top"][ids, slot]
    shape = (d, d, d // 2 + 1)
    expected = reference(
        d,
        y,
        ct,
        x,
        z,
        w,
        r[ids].double() @ cone[idx].double(),
        ids,
        s[ids],
        offsets,
        prob,
        rho,
        np.zeros(shape, complex),
        np.zeros(shape),
    )
    args = mps(y, r, s, ct, cone, offsets)
    count = ref.accumulate_whitened_soft_mstep_batch(
        acc, *args, {k: t.to("mps") for k, t in post.items()}, *mps(x, z, w), d0=d
    )
    assert count == len(ids)
    num, den = acc.finalize_fp64()
    assert num.dtype == torch.complex128 and den.dtype == torch.float64
    errors = [relative(t, a) for t, a in zip((num, den), expected)]
    print(mode, "relative L2 numerator/denominator", errors)
    assert max(errors) < tolerance
    f, real = ref.reconstruct_whitened_wiener(acc, ssnr_shells=torch.ones(d // 2 + 1, device="mps"))
    assert f.device.type == real.device.type == "mps" and torch.isfinite(real).all()
    acc.zero_()
    assert all(t.count_nonzero() == 0 for t in acc.finalize_fp64())


def test_compensated_cancellation():
    from triton_cryoem import twosum_add_inplace

    hi = torch.zeros(8, device="mps")
    lo = torch.zeros_like(hi)
    for value in (2**25, 1.0, -(2**25)):
        twosum_add_inplace(hi, lo, torch.full_like(hi, value))
    assert torch.equal((hi + lo).cpu(), torch.ones(8))


def test_cubic_against_full_fft_and_adjoint():
    from triton_cryoem import triton_project, triton_mstep_backproject, triton_estep_pose_search
    import cryo_bench_harness as h

    v, _, r, *_ = fixture()
    d = len(v)
    x, y, _, _, _, _ = h.build_omega_coords(d, d // 2 - 2, "cpu")
    # Full complex FFT and direct evaluation of the Keys cubic polynomial.
    full = torch.fft.fftn(torch.fft.irfftn(v.to(torch.complex128), s=(d,) * 3))
    ky, kx = torch.where(x)
    ky = torch.where(ky >= d // 2, ky - d, ky)
    pts = r.double()[:, None, :, 0] * kx[:, None] + r.double()[:, None, :, 1] * ky[:, None]
    expected = torch.zeros((len(r), d, d // 2 + 1), dtype=torch.complex128)
    for offset in itertools.product(range(-1, 3), repeat=3):
        node = pts.floor().long() + torch.tensor(offset)
        t = (pts - node).abs()
        wt = torch.where(
            t < 1,
            1 - 2.5 * t**2 + 1.5 * t**3,
            torch.where(t < 2, 2 - 4 * t + 2.5 * t**2 - 0.5 * t**3, 0.0),
        ).prod(-1)
        i, j, k = (node % d).unbind(-1)
        expected[:, ky, kx] += wt * full[k, j, i]
    proj = triton_project(*mps(v, r), interpolation="cubic")
    assert relative(proj, expected) < 3e-6
    obs = (
        torch.fft.rfft2(
            torch.randn(len(r), d, d, generator=torch.Generator().manual_seed(35)), norm="ortho"
        )
        * x
    )
    num, den = triton_mstep_backproject(*mps(obs, r), interpolation="cubic")
    lhs, rhs = h.real_inner_2d(proj.cpu(), obs), h.real_inner_3d(v, num.cpu())
    assert abs(lhs - rhs) < 2e-5 * max(1.0, abs(lhs))
    assert den.min() >= 0 and h.hermitian_boundary_error_3d(num.cpu()) == 0
    scores = triton_estep_pose_search(*mps(v, proj, r), interpolation="cubic")
    assert torch.equal(scores.cpu().argmin(1), torch.arange(len(r)))


@pytest.mark.parametrize("individual", [False, True])
def test_bank_and_gradient(individual):
    from triton_cryoem import ab_initio as a

    v, y, r, s, ct, cone, offsets, x, z, w = fixture()
    c = torch.stack((x, z), 1)
    shifts = offsets if not individual else s[:, None] + offsets[None]

    def search(v, y, c, ct, R, S, backend):
        return a.search_pose_bank(
            v, y, c, ct, rotations=R, shifts=S, backend=backend, top_b=3, rotation_chunk_size=5
        )

    args = v, y, c, ct, cone, shifts
    actual = search(*mps(*args), "metal")
    expected = search(*args, "torch")
    assert actual["diagnostics"]["backend"] == "metal"
    for key in ("scores", "shifts", "indices"):
        torch.testing.assert_close(actual[key].cpu(), expected[key], rtol=1e-5, atol=1e-4)
    args = v, y, c, a.evaluate_ctf(ct, c, len(v)), ct, r, s
    weights = torch.arange(len(y), dtype=torch.float32) / len(y)
    expected = a._gradient(*args, len(v), False, weights, w)
    actual = a._gradient(*mps(*args), len(v), True, *mps(weights, w))
    for t, u in zip(actual, expected):
        assert relative(t, u) < 1.0e-5


def test_blind_reconstruction_refit():
    from triton_cryoem import ab_initio as a

    c = a.fourier_coordinates(16, 6)
    y = torch.randn(
        (19, len(c)), dtype=torch.complex64, generator=torch.Generator().manual_seed(731)
    )
    cfg = a.AbInitioConfig(
        16,
        iterations=4,
        batch_size=8,
        n_global_rotations=40,
        device="mps",
        backend="metal",
        stage_box_sizes=(12, 16),
        recenter_interval=2,
        seed=54,
    )
    r = a.run_ab_initio_reconstruction(y, c, config=cfg)
    assert r.diagnostics["bank_backends"] == ["metal"] and r.diagnostics["local_backend"] == "metal"
    assert r.diagnostics["assigned_particle_count"] == len(y)
    assert not r.diagnostics["reference_used"] and not r.diagnostics["input_poses_used"]
    f = a.refit_ab_initio_volume(
        r.volume_fourier, y, c, r.rotations, r.shifts, backend="metal", steps=2
    )
    assert f.diagnostics["final_data_objective"] < f.diagnostics["initial_data_objective"]


@pytest.mark.parametrize(
    "mode,scale", [("reconstruct", 1.0), ("reconstruct", 1.5), ("refine", 1.0), ("abinitio", 1.0)]
)
def test_relion_job(tmp_path, mode, scale):
    from test_relion_bridge import _small_multidevice_fixture, _run_device_job, bridge

    path = _small_multidevice_fixture(tmp_path)
    metal = _run_device_job(
        path, tmp_path / "metal", mode, multiple=False, device="mps", oversample=scale
    )
    assert len(metal.R) == 12
    if mode == "abinitio":
        assert not list((tmp_path / "metal").glob("run_half*.mrc"))
        return
    cpu = _run_device_job(
        path, tmp_path / "cpu", mode, multiple=False, device="cpu", oversample=scale
    )
    np.testing.assert_array_equal(metal.half, cpu.half)
    for name in ("R", "S", "C"):
        np.testing.assert_allclose(getattr(metal, name), getattr(cpu, name), atol=1e-5, rtol=1e-5)
    summary = json.loads((tmp_path / "metal" / "fsc_summary.json").read_text())
    assert summary["devices"] == ["mps"] and summary["particle_counts"] == [7, 5]
    for name in (
        "run_half1_class001_unfil.mrc",
        "run_half2_class001_unfil.mrc",
        "run_class001.mrc",
    ):
        expected, _ = bridge.read_mrc(tmp_path / "cpu" / name)
        actual, _ = bridge.read_mrc(tmp_path / "metal" / name)
        assert np.isfinite(actual).all() and relative(torch.tensor(actual), expected) < 1e-3


@pytest.mark.parametrize("mode", ["scatter", "bricks"])
def test_particle_precision_symmetry_and_detector_sampling(mode):
    from triton_cryoem import refinement_v2 as ref

    v, y, r, s, ct, cone, offsets, x, z, w = fixture()
    # Keep a different box/physical pixel scale and filter a non-prefix disk.
    weights = (1 + torch.arange(len(y))[:, None]) * w[None]
    group = torch.stack((torch.eye(3), torch.diag(torch.tensor([-1.0, -1.0, 1.0]))))
    scores = torch.randn(
        (len(y), len(cone), len(offsets)), generator=torch.Generator().manual_seed(88)
    )
    post = ref.select_posterior_topk(
        scores, torch.zeros(len(cone)), max_rot_keep=4, enforce_mass_target=False
    )
    args = mps(y, r, s, ct, cone, offsets)
    other = mps(x, z, weights)
    posterior = {k: p.to("mps") for k, p in post.items()}

    def run(acc_mode, method):
        acc = ref.InVRAMAccumulator(len(v), "mps", acc_mode)
        for _ in range(2):
            ref.accumulate_whitened_soft_mstep_batch(
                acc,
                *args,
                posterior,
                *other,
                d0=360,
                fourier_radius_cutoff=7.0,
                symmetry_group=group.to("mps"),
                method=method,
            )
        return acc.finalize_fp64()

    ref64 = run("fp64", "scatter64")
    for gpu, expected in zip(run("twosum_fp32", mode), ref64):
        assert relative(gpu, expected) < 3e-6


def test_pairwise_stencil_order_and_fallback():
    from triton_cryoem import triton_estep_local_cone as score

    args = list(mps(*fixture()))
    for offsets in (args[6].roll(5, 0), args[6] + 0.1):
        args[6] = offsets
        direct = score(*args, d0=360, paired_shifts=False)
        paired = score(*args, d0=360, paired_shifts=True)
        torch.testing.assert_close(paired, direct, rtol=1e-5, atol=1.0e-4)


def test_whitened_source_backproject():
    from triton_cryoem import ab_initio as a
    from triton_cryoem.refinement_v2 import _backproject_source_whitened_v2

    v, y, r, _, ct, _, _, x, z, w = fixture()
    d = len(v)
    c = torch.stack((x, z), 1)
    y[:, -1] = 0
    volume = a._dense(y, c, d)
    precision = torch.zeros((len(y), d * (d // 2 + 1)))
    precision[:, (z % d) * (d // 2 + 1) + x] = w
    precision[:, 0] = 0
    particle_weights = torch.arange(len(y)).float()
    root = (w[None] * particle_weights[:, None]).sqrt()
    expected = a._backproject_torch(y * root, a.evaluate_ctf(ct, c, d) * root, r, c, d)
    actual = _backproject_source_whitened_v2(
        *mps(volume, precision, r, ct, particle_weights), r_cut=10, max_slices=3
    )
    for got, want in zip(actual, expected):
        assert relative(got, want) < 1e-5


def test_compact_input_validation():
    from triton_cryoem import triton_estep_local_cone as score

    args = list(mps(*fixture()))
    with pytest.raises(ValueError):
        score(*args, d0=0)
    args[6] = args[6][:0]
    with pytest.raises(ValueError):
        score(*args)


@pytest.mark.parametrize("symmetry", ["C2", "C3", "D2", "O"])
def test_metal_ab_initio_point_group(symmetry):
    from triton_cryoem import ab_initio as ab
    from triton_cryoem.symmetry import build_point_group, deduplicate_local_cone_under_symmetry

    cfg = ab.AbInitioConfig(
        16,
        iterations=3,
        batch_size=8,
        n_global_rotations=200,
        device="mps",
        backend="metal",
        symmetry=symmetry,
    )
    bank = ab.build_uniform_so3_grid(200, device="mps", symmetry=symmetry)
    torch.testing.assert_close(bank.cpu(), ab.build_uniform_so3_grid(200, symmetry=symmetry))
    group = build_point_group(symmetry, device="mps")
    q, lw, idx = deduplicate_local_cone_under_symmetry(
        torch.eye(3, device="mps"), group, torch.zeros(len(group), device="mps"), group
    )
    assert len(q) == len(lw) == len(idx) == 1 and q.device.type == "mps"
    assert float(lw.exp()) == pytest.approx(len(group))
    c = ab.fourier_coordinates(16)
    y = torch.randn(
        12, len(c), dtype=torch.complex64, generator=torch.Generator().manual_seed(2026)
    )
    result = ab.run_ab_initio_reconstruction(y, c, config=cfg)
    assert result.diagnostics["bank_backends"] == ["metal"]
    assert torch.isfinite(result.volume_fourier).all()
    assert ab.align_rotations_o3(bank, bank, symmetry=symmetry)["median_angular_error_deg"] < 0.1


@pytest.mark.parametrize(
    "offsets", [[0, 25, -25, 50, -50, 100, -100, 75, -75], [50, -50, 25, -25], [25, 75, 0]]
)
@pytest.mark.parametrize("multi_optics", [False, True])
def test_defocus_pairs_and_particle_weights(offsets, multi_optics):
    from triton_cryoem import triton_refine_defocus_1d as score

    v, y, r, s, ct, cone, shifts, x, z, w = fixture()
    if multi_optics:
        ct[::2, 6] *= 1.2
        ct[::2, 3] *= 0.8
    weights = torch.rand((len(y), len(x)), generator=torch.Generator().manual_seed(2001)) * w
    args = mps(v, y, r, s, ct, torch.tensor(offsets, dtype=torch.float32), x, z, weights)
    direct = score(*args, d0=len(v), method="baseline", chunk_size=3)
    for method in ("paired", "paired_shell"):
        result = score(*args, d0=len(v), method=method)
        assert relative(result, direct.cpu()) < 1.0e-5
        assert torch.equal(result.argmin(1), direct.argmin(1))
    for i in (0, 1):
        one = [v[i : i + 1] if j in (1, 2, 3, 4) else v for j, v in enumerate(args[:-1])]
        torch.testing.assert_close(
            direct[i], score(*one, args[-1][i], d0=len(v), method="baseline")[0]
        )


def test_local_tiled_reads_input_order_and_respects_mutation():
    from triton_cryoem import triton_estep_local_cone as score

    v, y, r, s, ct, cone, shifts, x, z, w = fixture()
    weights = torch.rand((len(y), len(x)), generator=torch.Generator().manual_seed(2026)) * w
    args = list(mps(v, y, r, s, ct, cone, shifts, x, z, weights))
    for shift in (3, 17):
        for t in (args[7], args[8]):
            t.copy_(t.roll(shift))
        direct = score(*args, d0=24, paired_shifts=False, frequency_order="input")
        tiled = score(*args, d0=24, frequency_order="tiled")
        torch.testing.assert_close(direct, tiled, rtol=2.0e-6, atol=1.0e-5)
        torch.testing.assert_close(
            score(*args[:-1], args[-1][1], d0=24)[1], tiled[1], rtol=2.0e-6, atol=1.0e-5
        )


def test_clean_bank_scores_are_squared_residuals():
    from triton_cryoem import ab_initio as ab
    from triton_cryoem.metal.refine import compact_project

    v, _, r, _, _, _, offsets, x, z, _ = mps(*fixture())
    coords = torch.stack((x, z), 1)
    clean = compact_project(v, r, coords)
    # A perfect fit and a small, known radial rescaling at production FFT amplitudes.
    obs = clean.clone()
    obs[1:] *= 1.0005
    result = ab.search_pose_bank(
        v, obs, coords, rotations=r, shifts=offsets, backend="metal", top_b=3, rotation_chunk_size=3
    )
    assert torch.equal(result["indices"][:, 0].cpu(), torch.arange(len(r)))
    assert (result["scores"] >= 0).all()
    expected = (2 * (obs[:, :-1] - clean[:, :-1]).abs().square()).sum(1)
    torch.testing.assert_close(result["scores"][:, 0], expected, rtol=5.0e-5, atol=1.0e-6)


def test_posterior_keeps_prior_and_expands_past_eight():
    from triton_cryoem import select_posterior_topk

    # A large common noise floor must not round the shift/pose prior away.
    scores = torch.full((3, 65, 9), 1.0e6, device="mps")
    prior = torch.linspace(0.0, -0.035, 65, device="mps")
    translation = torch.linspace(-0.01, 0.0, 9, device="mps")
    opts = dict(
        mass_target=0.995, max_rot_keep=8, enforce_mass_target=True, log_prior_shift=translation
    )
    post = select_posterior_topk(scores, prior, **opts)
    expected = select_posterior_topk(scores - 1.0e6, prior, **opts)
    for key in ("active_rot", "best_j", "best_q", "j_top", "p_top_q", "rho_top", "retained_mass"):
        torch.testing.assert_close(post[key], expected[key])
    assert post["retained_mass"].min() >= 0.995 - 2.0e-6
    assert (post["active_rot"].sum(-1) > 8).all()
    assert (post["best_q"] == 8).all()


def test_relion_reference_resampling_with_padding(tmp_path):
    from triton_cryoem import relion_bridge as bridge

    gen = torch.Generator().manual_seed(544)
    ref = torch.fft.rfftn(torch.randn(72, 72, 72, generator=gen))
    path = tmp_path / "initial.mrc"
    bridge.write_mrc(path, torch.randn((24, 24, 24), generator=gen).numpy(), 3.0)
    expected = bridge.add_initial_reference(ref, path, 1.5, 48)
    actual = bridge.add_initial_reference(ref.to("mps"), path, 1.5, 48)
    assert actual.device.type == "mps"
    assert (expected - ref).abs().max() > 0
    torch.testing.assert_close(actual.cpu(), expected, rtol=1.0e-4, atol=2.0e-3)


@pytest.mark.parametrize(
    "d,n,m", [(6, 19, 19), (10, 37, 37), (14, 160, 160), (28, 96, 96), (48, 321, 40), (64, 512, 41)]
)
def test_cubic_halo_edges_ctf_and_duplicate_poses(d, n, m):
    from triton_cryoem import metal, ab_initio as ab

    gen = torch.Generator().manual_seed(52 + d)
    obs = torch.fft.rfft2(torch.randn((n, d, d), generator=gen))
    bank = ab.super_fibonacci_so3(m)
    # Include a stencil centered on x=0 and a rotation crossing kx=0.
    bank[0] = torch.eye(3)
    bank[1] = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    r = bank[torch.arange(n) % m]
    ct = torch.tensor([12403.0, 12903.0, 0.17, 0.0197, 2.7e7, 0.1, 1.2, 4.0, 0.22]).repeat(n, 1)
    ct[:, 0] += torch.arange(n) * 1.1
    s = torch.randn((n, 2), generator=gen) * 5
    w = torch.rand(n, generator=gen)
    p, r, ct, s, w = mps(obs, r, ct, s, w)

    def back(mode):
        return metal.mstep_backproject(
            p, r, ct, shifts=s, particle_weights=w, interpolation="cubic", mode=mode
        )

    expected = back("scatter")
    for mode in ("bricks", "auto"):
        num, den = back(mode)
        for result, target in zip((num, den), expected):
            assert relative(result, target.cpu()) < 4.0e-6
        assert float(den.min()) >= 0
        assert abs(float(num[0, 0, 0].imag)) == 0.0


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("strategy", ["reuse", "update", "budget", "inference"])
def test_one_use_cone_cache(monkeypatch, paired, strategy):
    from triton_cryoem import refinement_v2 as ref
    from triton_cryoem.metal import refine

    args = list(mps(*fixture()))
    ct = args[4].clone()
    ct[:, :2] += 87.0
    budget = 0 if strategy == "budget" else 256 * 1024**2
    calls = []
    original = ref._prepare_cone

    def plan(*a, **kw):
        calls.append(bool(kw.get("cache")))
        return original(*a, **kw)

    monkeypatch.setattr(ref, "_prepare_cone", plan)
    original_score = refine.local_cone(*args, d0=24, paired_shifts=paired)
    with torch.inference_mode(strategy == "inference"):
        first, update = ref.triton_estep_local_cone_rescorable(
            *args, d0=24, paired_shifts=paired, max_cache_bytes=budget
        )
    torch.testing.assert_close(first, original_score, rtol=2.0e-6, atol=1.0e-5)
    if strategy == "update":
        args[0].mul_(0.7)
        args[6].copy_(args[6].roll(2, 0))
    expected = refine.local_cone(*args[:4], ct, *args[5:], d0=24, paired_shifts=paired)
    with pytest.raises(ValueError, match="updated CTF"):
        update(ct[:1])
    actual = update(ct)
    torch.testing.assert_close(actual, expected, rtol=2.0e-6, atol=1.0e-5)
    assert (
        calls
        == {
            "reuse": [True],
            "update": [True, False],
            "budget": [False, False],
            "inference": [False, False],
        }[strategy]
    )
    with pytest.raises(RuntimeError, match="once"):
        update(ct)


@pytest.mark.parametrize("d", [8, 18, 48, 128])
def test_metal_d2_full_grid_and_statistics(d):
    from triton_cryoem import ab_initio as ab
    from triton_cryoem.metal.ops import d2_average

    gen = torch.Generator().manual_seed(10335 + d)
    shape = (d, d, d // 2 + 1)
    # Arbitrary boundary data distinguishes explicit Nyquist aliases from
    # a blanket complex conjugation, even before imposing Hermitian symmetry.
    v = torch.randn(shape, generator=gen, dtype=torch.complex64)
    metric = torch.rand(shape, generator=gen)
    group = ab.build_point_group("D2")
    want, diagonal = ab._symmetrize_statistics(v, metric, group, d // 2 - 1)
    a, b = mps(v, metric)
    assert ab._metal_d2(a, group)
    assert not ab._metal_d2(a, ab.build_point_group("C4"))
    value, weight = ab._symmetrize_statistics(a, b, group, d // 2 - 1)
    torch.testing.assert_close(value.cpu(), want, rtol=2.e-7, atol=3.e-7)
    torch.testing.assert_close(weight.cpu(), diagonal, rtol=2.e-7, atol=2.e-7)
    torch.testing.assert_close(ab._symmetrize(a, group.to("mps"), d // 2 - 1), value)
    again, none = d2_average(value)
    assert none is None
    torch.testing.assert_close(again, value, rtol=1.e-6, atol=1.e-7)
    with pytest.raises(ValueError):
        d2_average(a[:, :, :-1].contiguous())
    with pytest.raises(ValueError):
        d2_average(a, b.cpu())

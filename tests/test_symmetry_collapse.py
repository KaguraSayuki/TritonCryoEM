"""Verification suite for `triton_cryoem/symmetry.py` (`C1..C64, D1..D64, T, O, I1, I2`
generators, orthogonal cubic conjugacy `C3/D3/T`, exact `< 1e-12` FP64 cubic lattice
adjoint collapse vs 24x particle expansion, quotient folding, and cross-half detector)."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "symmetry_under_test",
    Path(__file__).resolve().parents[1] / "triton_cryoem" / "symmetry.py",
)
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


@pytest.mark.parametrize(
    "name,order",
    [(f"C{n}", n) for n in range(1, 65)]
    + [(f"D{n}", 2 * n) for n in range(1, 65)]
    + [("T", 12), ("T_cubic", 12), ("O", 24), ("I1", 60), ("I2", 60)],
)
def test_groups(name, order):
    s.validate_group64(s.point_group64(name), order)
    assert s.build_point_group(name).dtype == torch.float32


def test_canonical_frames_lattice_set_and_conjugacy():
    O = s.point_group64("O")
    Tc = s.point_group64("T_cubic")
    assert all(np.min(np.max(np.abs(O - g), axis=(1, 2))) == 0 for g in Tc)
    np.testing.assert_allclose(s.U_T @ np.ones(3) / np.sqrt(3), [0, 0, 1], atol=1e-15)
    for name in ("C1", "C2", "C4", "D1", "D2", "D4", "T_cubic", "O"):
        assert s.is_exact_cubic_lattice_group(s.build_point_group(name))
    for name in ("C3", "D3", "D7", "T", "I1", "I2"):
        assert not s.is_exact_cubic_lattice_group(s.build_point_group(name))

    # Verify orthogonal conjugacy of C3, D3, and T to exact cubic lattice subgroups!
    for name in ("C3", "D3", "T"):
        conj = s.cubic_conjugacy_frame(name)
        assert conj is not None
        U, H = conj
        np.testing.assert_allclose(U @ U.T, np.eye(3), atol=1e-14)
        assert abs(np.linalg.det(U) - 1.0) < 1e-14
        assert s.is_exact_cubic_lattice_group(torch.from_numpy(H))
        G_rel = s.point_group64(name)
        for h in H:
            g = U @ h @ U.T
            assert np.min(np.max(np.abs(G_rel - g), axis=(1, 2))) < 1e-12

    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    target = s.point_group64("I2")
    for g in W @ s.point_group64("I1") @ W.T:
        assert np.min(np.max(np.abs(target - g), axis=(1, 2))) < 1e-12


def bp_full(q, a, w, D):
    """Independent full-grid reference; DC once, every other source has a Friedel mate."""
    num = np.zeros((D, D, D), np.complex128)
    den = np.zeros((D, D, D), np.float64)
    for v, z, d in zip(q, a, w):
        images = [(v, z)] if np.all(v == 0) else [(v, z), (-v, z.conjugate())]
        for p, value in images:
            b = np.floor(p).astype(int)
            t = p - b
            for e in itertools.product((0, 1), repeat=3):
                e = np.asarray(e)
                h = np.prod(np.where(e, t, 1 - t))
                if h == 0:
                    continue
                ix, iy, iz = (b + e) % D
                num[iz, iy, ix] += h * value
                den[iz, iy, ix] += h * d
    H = D // 2 + 1
    return num[:, :, :H].copy(), den[:, :, :H].copy()


def test_O_against_24_expanded_particle_backprojections_fp64():
    D = 16
    rng = np.random.default_rng(8)
    k = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 2.0, 0.0], [2.0, -1.0, 0.0]])
    rotations = [np.eye(3), s._rotvec_np(np.array([0.0, 0.0, 1e-12]))]
    rotations += [s._rotvec_np(rng.normal(size=3)) for _ in range(6)]
    q = np.concatenate([k @ R.T for R in rotations])
    q = np.vstack((q, [[0, 1.25, -1.5], [np.nextafter(1.0, 2.0), -0.5, 0], [-1e-12, 1.5, 0.75]]))
    a = (rng.normal(size=len(q)) + 1j * rng.normal(size=len(q))) / 8
    a[np.all(q == 0, axis=1)] = 0.25
    w = rng.uniform(0, 0.5, len(q))

    num, den = bp_full(q, a, w, D)
    G = s.build_point_group("O", dtype=torch.float64)
    actual = s.symmetrize_halfspace_cubic_exact(
        torch.from_numpy(num), torch.from_numpy(den), G, chunk=127
    )
    expected_n = np.zeros_like(num)
    expected_d = np.zeros_like(den)
    for g in G.numpy():
        n, d = bp_full(q @ g.T, a, w, D)
        expected_n += n
        expected_d += d

    np.testing.assert_allclose(actual[0].numpy(), expected_n, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[1].numpy(), expected_d, rtol=0, atol=1e-12)
    assert np.max(np.abs(num[:, :, 0].imag)) > 1e-4


def test_full_periodic_grid_including_Nyquist():
    D = 8
    rng = np.random.default_rng(11)
    full = np.fft.fftn(rng.normal(size=(D, D, D))) / D ** 1.5
    half = full[:, :, : D // 2 + 1].copy()
    G = s.build_point_group("O", dtype=torch.float64)
    got, _ = s.symmetrize_halfspace_cubic_exact(
        torch.tensor(half), torch.ones(half.shape, dtype=torch.float64), G
    )
    z, y, x = np.indices((D, D, D // 2 + 1))
    q = np.stack((x, y, z), axis=-1)
    want = np.zeros_like(half)
    for g in G.numpy().astype(int):
        p = (q @ g) % D
        want += full[p[..., 2], p[..., 1], p[..., 0]]
    np.testing.assert_allclose(got.numpy(), want, atol=1e-12, rtol=0)


def test_fold_tie_and_dedup_mass():
    G = s.build_point_group("C2", dtype=torch.float64)
    R = torch.tensor(s._rotvec_np(np.array([0.0, 0.0, np.pi / 2])))
    folded = s.fold_poses_to_asymmetric_unit(G @ R, G)
    torch.testing.assert_close(folded[0], folded[1], atol=1e-12, rtol=0)

    G4 = s.build_point_group("C4", dtype=torch.float64)
    Q, lw, ids = s.deduplicate_local_cone_under_symmetry(
        torch.eye(3, dtype=torch.float64),
        G4,
        torch.full((4,), -np.log(4), dtype=torch.float64),
        G4,
    )
    assert len(Q) == len(ids) == 1
    assert abs(lw.item()) < 1e-12
    kept, _ = s.filter_so3_fundamental_domain(G4, G4, atol=1e-12)
    assert len(kept) == 1


def test_zero_maps_abstain():
    V = torch.zeros((32, 32, 17), dtype=torch.complex128)
    result = s.detect_point_group_cross_half(V, V, ("C2",), n_frames=1, n_points=8, n_null=9)
    assert result["proposed_groups"] == []
    assert not result["collapse_authorized"]

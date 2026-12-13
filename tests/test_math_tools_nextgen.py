"""Unit tests for next-generation mathematical operators (`triton_cryoem/math_tools_nextgen.py`)."""

from __future__ import annotations

import importlib.util
from itertools import product
from pathlib import Path
import sys
import numpy as np

_MOD_PATH = Path(__file__).resolve().parents[1] / "triton_cryoem" / "math_tools_nextgen.py"
_SPEC = importlib.util.spec_from_file_location("math_tools_nextgen_ref", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
m = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = m
_SPEC.loader.exec_module(m)


def test_support_operator_exactness_and_certificate() -> None:
    rng = np.random.default_rng(17)
    L, n = 11, 4
    N = n * n
    c = np.fft.fft2(rng.normal(size=(L, L)))
    c[0, 0] = 0.0
    s = 0.4 + np.abs(np.fft.fft2(rng.normal(size=(L, L)))) ** 2
    op = m.SupportNormal(c, s, n)
    eye = np.eye(N)

    H = np.column_stack([op.apply(eye[:, j].reshape(n, n)).ravel() for j in range(N)])
    A = np.column_stack(
        [
            np.fft.ifft2(c * np.fft.fft2(np.pad(eye[:, j].reshape(n, n), ((0, L - n), (0, L - n))))).real.ravel()
            for j in range(N)
        ]
    )
    SiA = np.column_stack([np.fft.ifft2(np.fft.fft2(z.reshape(L, L)) / s).real.ravel() for z in A.T])
    np.testing.assert_allclose(H, A.T @ SiA, atol=1e-11, rtol=1e-13)
    np.testing.assert_allclose(H @ np.linalg.pinv(H) @ H, H, atol=1e-11, rtol=1e-13)

    y = rng.normal(size=(L, L))
    x = rng.normal(size=(n, n))
    x0 = rng.normal(size=(n, n))
    b = op.statistic(y)

    def fullq(z: np.ndarray) -> float:
        e = y - (A @ z.ravel()).reshape(L, L)
        return float(np.sum((np.abs(np.fft.fft2(e, norm="ortho")) ** 2) / s))

    def statq(z: np.ndarray) -> float:
        return float(np.vdot(z, op.apply(z)).real - 2.0 * np.vdot(z, b).real)

    np.testing.assert_allclose(fullq(x) - fullq(x0), statq(x) - statq(x0), atol=1e-10, rtol=1e-12)

    F = np.fft.fft2(eye.reshape(n, n, N), axes=(0, 1), norm="ortho").reshape(N, N)
    Hf = F @ H @ F.conj().T
    np.testing.assert_allclose(np.diag(Hf).real, op.diag.ravel(), atol=1e-12)

    diag, Uf, lam, bound = op.low_rank(5)
    U = Uf.reshape(N, -1)
    Ht = F.conj().T @ (np.diag(diag.ravel()) + (U * lam) @ U.conj().T) @ F
    assert np.linalg.norm(H - Ht, 2) <= bound + 1e-10
    score = m.compressed_score(
        np.fft.fft2(x, norm="ortho"),
        np.fft.fft2(b, norm="ortho"),
        diag,
        Uf,
        lam,
    )
    assert abs(score - statq(x)) <= (bound + 1e-10) * float(np.vdot(x, x).real)


def test_support_1024_to_320_circulant_embedding() -> None:
    rng = np.random.default_rng(18)
    L, n = 1024, 320
    ky, kx = np.meshgrid(np.fft.fftfreq(L), np.fft.fftfreq(L), indexing="ij")
    c = np.sin(125.0 * (kx * kx + 0.83 * ky * ky))
    s = 0.3 + 1.8 * (kx * kx + ky * ky)
    op = m.SupportNormal(c, s, n)
    for _ in range(3):
        x = rng.normal(size=(n, n))
        padded = np.zeros((L, L))
        padded[:n, :n] = x
        target = np.fft.ifft2((np.abs(c) ** 2 / s) * np.fft.fft2(padded)).real[:n, :n]
        got = op.apply(x)
        assert np.linalg.norm(got - target) / np.linalg.norm(target) < 1e-13


def test_ewald_halfspace_adjoint_majorizer_and_pcg() -> None:
    rng = np.random.default_rng(101)
    n = 4
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    qplus, qminus = m.ewald_points(rng.uniform(-1.8, 1.8, (35, 2)), rotation, 4.0)
    vertices = np.array(list(product((0, n // 2), repeat=3)))
    qplus = np.vstack((qplus, vertices, [[0.2, -1.1, -0.7], [0.3, 0.8, 1.7]]))
    qminus = np.vstack((qminus, vertices, [[-0.2, 1.1, 0.7], [-0.3, -0.8, -1.7]]))
    count = len(qplus)
    op = m.EwaldOperator(
        n,
        qplus,
        qminus,
        rng.normal(size=count) + 1j * rng.normal(size=count),
        rng.normal(size=count) + 1j * rng.normal(size=count),
    )
    v = rng.normal(size=(n, n, n))
    y = rng.normal(size=count) + 1j * rng.normal(size=count)
    lhs = np.vdot(op.forward(v), y).real
    rhs = np.vdot(v, op.adjoint(y)).real
    assert abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs)) < 1e-13

    hv = np.fft.rfftn(v, norm="ortho")
    probe = rng.normal(size=hv.shape) + 1j * rng.normal(size=hv.shape)
    proj = m.half_project(probe)
    np.testing.assert_array_equal(m.half_project(proj), proj)
    for vertex in vertices:
        assert proj[tuple(vertex)].imag == 0.0

    basis = np.eye(n**3).reshape(n**3, n, n, n)
    A = np.column_stack([op.forward(e) for e in basis])
    w = rng.uniform(0.0, 2.0, count)
    lam = 0.2
    N = (A.conj().T @ (w[:, None] * A)).real + lam * np.eye(n**3)
    d = op.data_majorizer(w) + lam
    D = np.column_stack([m.fourier_diagonal(e, d).ravel() for e in basis])
    assert np.linalg.eigvalsh(D - N).min() > -2e-13

    inner = lambda u, w_arr: np.sum(op.mult * (u.conj() * w_arr).real)
    normal_half = lambda h: op.adjoint_half(w * op.forward_half(h)) + lam * h
    solution, _ = m.pcg(normal_half, hv, lambda h: h / d, tol=1e-12, inner=inner)
    real_solution = np.fft.irfftn(solution, s=(n, n, n), axes=(0, 1, 2), norm="ortho")
    assert np.linalg.norm(N @ real_solution.ravel() - v.ravel()) / np.linalg.norm(v) < 2e-12
    np.testing.assert_allclose(solution, m.half_project(solution), rtol=0.0, atol=1e-14)


def test_conserved_transport_and_se3_gauge_projection() -> None:
    rng = np.random.default_rng(15)
    n, spacing, r = 8, 0.5, 4
    grid = (np.arange(n) - 0.5 * (n - 1)) * spacing
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    rho = np.exp(-(0.7 * x * x + 1.1 * y * y + 1.8 * z * z))
    tau, rigid_velocity = m.rigid_transport_tangents(rho, spacing)
    velocity = rng.normal(size=(r, 3, n, n, n))
    psi = m.transport_modes(rho, velocity, spacing).reshape(r, -1).T
    projected, coeff = m.gauge_project(psi, tau)
    corrected = velocity - np.tensordot(coeff.T, rigid_velocity, axes=(1, 0))
    direct = m.transport_modes(rho, corrected, spacing).reshape(r, -1).T
    np.testing.assert_allclose(projected, direct, atol=3e-14, rtol=3e-14)
    assert np.linalg.norm(tau.T @ projected) < 1e-11
    assert np.max(np.abs(projected.sum(axis=0))) < 1e-12


def test_branchless_spd_and_marginal_gaussian() -> None:
    rng = np.random.default_rng(13)
    for n, fn in ((2, m.spd2_inverse_logdet), (3, m.spd3_inverse_logdet)):
        for _ in range(50):
            a = rng.normal(size=(n, n))
            g = np.eye(n) + a.T @ a
            inv, logdet = fn(g)
            np.testing.assert_allclose(inv, np.linalg.inv(g), rtol=3e-14, atol=2e-15)
            np.testing.assert_allclose(logdet, np.linalg.slogdet(g)[1], rtol=3e-14)

    for r in (1, 2, 3, 4):
        n_obs = 11
        a = rng.normal(size=(n_obs, n_obs))
        Sigma = np.eye(n_obs) + a @ a.T
        b = rng.normal(size=(r, r))
        Lambda = np.eye(r) + b @ b.T
        B = rng.normal(size=(n_obs, r))
        e = rng.normal(size=n_obs)
        score, mean, cov = m.marginal_gaussian(e, B, Sigma, Lambda)
        V = Sigma + B @ Lambda @ B.T
        target = float(e @ np.linalg.solve(V, e) + np.linalg.slogdet(V)[1] + n_obs * np.log(2.0 * np.pi))
        G = np.linalg.inv(Lambda) + B.T @ np.linalg.solve(Sigma, B)
        h = B.T @ np.linalg.solve(Sigma, e)
        np.testing.assert_allclose(score, target, atol=3e-13, rtol=1e-14)
        np.testing.assert_allclose(cov, np.linalg.inv(G), atol=3e-14, rtol=3e-14)
        np.testing.assert_allclose(mean, np.linalg.solve(G, h), atol=3e-14, rtol=3e-14)

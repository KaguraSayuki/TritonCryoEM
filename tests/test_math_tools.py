"""Unit tests for `triton_cryoem/math_tools.py` (exact Rank-(2,3) astigmatic CTF
defocus-shift fiber factorization & Friedel-real annular micelle-deflation projector)."""

import numpy as np
from triton_cryoem.math_tools import (
    build_annular_nuisance_projector,
    build_fiber_tables,
    score_defocus_fiber_rank23,
)


def test_rank23_defocus_shift_fiber_matches_direct_astigmatic_ctf():
    rng = np.random.default_rng(2026)
    N, J, Q, M, K = 4, 5, 6, 9, 48
    kxy = rng.uniform(-0.25, 0.25, size=(K, 2))
    kxy[0] = [0.0, 0.0]
    shifts = rng.uniform(-2.0, 2.0, size=(Q, 2))
    lam = 0.019687
    gamma = np.pi * lam * np.sum(kxy ** 2, axis=-1)
    delta = np.linspace(-400.0, 400.0, M)

    chi0 = rng.uniform(-np.pi, np.pi, size=(N, K))
    wa = 0.10
    env = np.exp(-0.25 * 15.0 * np.sum(kxy ** 2, axis=-1))[None, :]
    a_raw = -env * wa
    b_raw = -env * np.sqrt(1.0 - wa * wa)
    # A = a cos(chi0) + b sin(chi0), B = b cos(chi0) - a sin(chi0)
    ctf_A = a_raw * np.cos(chi0) + b_raw * np.sin(chi0)
    ctf_B = b_raw * np.cos(chi0) - a_raw * np.sin(chi0)

    y = rng.normal(size=(N, K)) + 1j * rng.normal(size=(N, K))
    y[:, 0] = y[:, 0].real
    slices = rng.normal(size=(N, J, K)) + 1j * rng.normal(size=(N, J, K))
    slices[:, :, 0] = slices[:, :, 0].real
    precision = rng.uniform(0.5, 3.0, size=(N, K))

    tables = build_fiber_tables(kxy, shifts, gamma, delta)
    got, marg = score_defocus_fiber_rank23(
        y, slices, ctf_A, ctf_B, precision, tables, log_prior_df=np.full(M, -np.log(M))
    )
    assert got.shape == (N, J, Q, M)
    assert marg.shape == (N, J, Q)

    # Brute-force direct trigonometric reference
    for n in range(N):
        for j in range(J):
            for q in range(Q):
                ph_q = np.exp(-2j * np.pi * (kxy @ shifts[q]))
                for m in range(M):
                    chi = chi0[n] + gamma * delta[m]
                    ctf_full = a_raw[0] * np.cos(chi) + b_raw[0] * np.sin(chi)
                    pred = ctf_full * ph_q * slices[n, j]
                    ref = np.sum(precision[n] * (np.abs(y[n] - pred) ** 2))
                    np.testing.assert_allclose(got[n, j, q, m], ref, rtol=1e-12, atol=1e-12)


def test_annular_nuisance_projector_idempotence_self_adjointness_and_annihilation():
    rng = np.random.default_rng(77)
    kxs, kys = [], []
    for ky in range(-8, 9):
        for kx in range(0, 9):
            if (kx > 0 or ky >= 0) and (kx * kx + ky * ky <= 64):
                kxs.append(kx)
                kys.append(ky)
    kxy = np.column_stack([kxs, kys]).astype(np.float64)
    rad = np.rint(np.hypot(kxy[:, 0], kxy[:, 1])).astype(np.int64)
    precision = np.where((kxy[:, 0] == 0) & (kxy[:, 1] == 0), 1.0, 2.0) * rng.uniform(0.8, 2.5, size=len(kxy))
    ctf = np.cos(0.3 * np.sum(kxy ** 2, axis=-1))

    proj = build_annular_nuisance_projector(
        kxy, rad, precision, ctf=ctf, active_annuli={3, 4, 5}
    )

    # 1. Exact annihilation of declared real-coefficient micelle modes on active annuli {3, 4, 5}
    x, y = kxy.T
    rmax = np.maximum(np.hypot(x, y), 1.0)
    xn, yn = x / rmax, y / rmax
    micelle = np.zeros(len(kxy), dtype=np.complex128)
    act = np.isin(rad, [3, 4, 5])
    micelle[act] = ctf[act] * (
        1.7
        + 0.4 * (1j * xn[act])
        - 0.3 * (1j * yn[act])
        + 0.6 * (xn[act] ** 2 - yn[act] ** 2)
        - 0.5 * (2.0 * xn[act] * yn[act])
    )
    w_mic = proj.whiten(micelle)
    np.testing.assert_allclose(w_mic, 0.0, atol=1e-12)

    # 2. Exact idempotence `Pi^2 = Pi` and real-inner-product self-adjointness `<Pi u, v>_R = <u, Pi v>_R`
    u = rng.normal(size=len(kxy)) + 1j * rng.normal(size=len(kxy))
    v = rng.normal(size=len(kxy)) + 1j * rng.normal(size=len(kxy))
    u[proj.fixed] = u[proj.fixed].real
    v[proj.fixed] = v[proj.fixed].real

    pu = proj.whiten(u)
    ppu = proj.whiten(pu / proj.scale)
    np.testing.assert_allclose(ppu, pu, atol=1e-12)

    pv = proj.whiten(v)
    uz = u * proj.scale
    vz = v * proj.scale
    lhs = np.real(np.sum(np.conj(pu) * vz))
    rhs = np.real(np.sum(np.conj(uz) * pv))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-12)

    # 3. Energy identity `||L r||^2 - ||Q^T L r||^2 == ||Pi L r||^2`
    tot_e = np.sum(np.abs(uz) ** 2)
    rem_e = proj.removed_energy(u)
    def_e = np.sum(np.abs(pu) ** 2)
    np.testing.assert_allclose(tot_e - rem_e, def_e, rtol=1e-12, atol=1e-12)


def test_annular_projector_ctf_zero_guard_and_nyquist_self_conjugate():
    rng = np.random.default_rng(123)
    d = 16
    kxs, kys = [], []
    for ky in range(-d // 2, d // 2):
        for kx in range(0, d // 2 + 1):
            if (kx > 0 or ky >= 0 or ky == -d // 2) and (kx * kx + ky * ky <= (d // 2) ** 2):
                kxs.append(kx)
                kys.append(ky)
    kxy = np.column_stack([kxs, kys]).astype(np.float64)
    rad = np.rint(np.hypot(kxy[:, 0], kxy[:, 1])).astype(np.int64)
    precision = rng.uniform(0.5, 4.0, size=len(kxy))
    self_conj = ((kxy[:, 0] == 0) | (kxy[:, 0] == d // 2)) & ((kxy[:, 1] == 0) | (np.abs(kxy[:, 1]) == d // 2))

    # 1. Near-zero CTF on shell 3 (roundoff ~1e-16) must drop to rank 0 across weight scales.
    ctf = np.ones(len(kxy), dtype=np.float64)
    ctf[rad == 3] = 1e-16 * rng.normal(size=int(np.sum(rad == 3)))
    for w_scale in (1e-12, 1.0, 1e12):
        proj = build_annular_nuisance_projector(
            kxy, rad, precision * w_scale, ctf=ctf, active_annuli={3, d // 2}, self_conjugate=self_conj
        )
        ranks = dict(proj.ranks)
        assert ranks[3] == 0, f"Expected rank 0 on CTF-zero shell at scale {w_scale}, got {ranks[3]}"
        assert ranks[d // 2] > 0

    # 2. Custom basis: pure 1e-16 noise must stay rank 0 even when precision is scaled by 1e4/1e12,
    #    while legitimate unit-scale basis stays active across scales.
    noise_basis = np.zeros((len(kxy), 2), dtype=np.complex128)
    noise_basis[rad == 3, 0] = 1e-16 * rng.normal(size=int(np.sum(rad == 3)))
    noise_basis[rad == 3, 1] = 1e-16 * rng.normal(size=int(np.sum(rad == 3)))
    live_basis = np.zeros((len(kxy), 2), dtype=np.complex128)
    live_basis[rad == 3, 0] = 1.0
    live_basis[rad == 3, 1] = (kxy[rad == 3, 0] ** 2 - kxy[rad == 3, 1] ** 2) / 9.0
    for w_scale in (1e-12, 1.0, 1e4, 1e12):
        p_noise = build_annular_nuisance_projector(
            kxy, rad, precision * w_scale, basis=noise_basis, active_annuli={3}, self_conjugate=self_conj
        )
        assert dict(p_noise.ranks)[3] == 0
        p_live = build_annular_nuisance_projector(
            kxy, rad, precision * w_scale, basis=live_basis, active_annuli={3}, self_conjugate=self_conj
        )
        assert dict(p_live.ranks)[3] == 2

    # 3. Nyquist self-conjugate bins on shell d//2 exist and stay purely real after projection.
    assert np.any(self_conj & (rad == d // 2))
    proj = build_annular_nuisance_projector(
        kxy, rad, precision, ctf=ctf, active_annuli={3, d // 2}, self_conjugate=self_conj
    )
    probe = rng.normal(size=len(kxy)) + 1j * rng.normal(size=len(kxy))
    probe[self_conj] = probe[self_conj].real
    out = proj.whiten(probe)
    np.testing.assert_allclose(out[self_conj].imag, 0.0, atol=1e-14)

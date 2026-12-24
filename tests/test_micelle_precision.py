"""Regression tests for exact W-whitened Pi_n micelle deflation (H_inf),
dynamic/per-particle precision consistency, precomputed basis subspace validation,
CTF-zero roundoff guards, FP32 parity, and discrete Nyquist parity protection."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.autograd import gradcheck

from triton_cryoem.ab_initio import evaluate_ctf
from triton_cryoem.autograd import (
    build_micelle_basis,
    micelle_deflate_residual,
    micelle_deflated_loss,
)
from triton_cryoem.micelle import AnnularMicelleDeflator, _orthonormalize_small


def _make_compact_disk(d: int, r_max: int):
    ky_vals = (torch.fft.fftfreq(d) * d).round().to(torch.long)
    kx_vals = torch.arange(d // 2 + 1, dtype=torch.long)
    yy, xx = torch.meshgrid(ky_vals, kx_vals, indexing="ij")
    disk = (xx * xx + yy * yy <= r_max * r_max) & ((xx > 0) | (yy >= 0))
    return xx[disk].contiguous(), yy[disk].contiguous()


def _sample_ctf(batch: int, apix: float = 4.0, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    out = torch.zeros((batch, 9), dtype=dtype)
    for b in range(batch):
        df = 11000.0 + 1800.0 * b
        out[b] = torch.tensor(
            [df, df - 450.0, 0.25 * b, 0.019687, 2.7e7, 0.1, apix, 0.0, 0.0],
            dtype=dtype,
        )
    return out


def _exact_woodbury_h_inf_quad(
    residual: torch.Tensor,
    weights: torch.Tensor,
    deflator: AnnularMicelleDeflator,
    ctf_batch: torch.Tensor,
) -> torch.Tensor:
    """Reference exact flat-prior marginalized quadratic form e^T H_inf e in FP64."""
    b, _ = residual.shape
    ctf_mic = evaluate_ctf(ctf_batch.to(torch.float64), deflator.coords_mic, deflator.d0)
    w_full = weights.to(torch.float64)
    if w_full.ndim == 1:
        w_full = w_full[None, :].expand(b, -1)
    r64 = residual.to(torch.complex128)
    total = (w_full * (r64.real.square() + r64.imag.square())).sum(dim=-1)

    mic_idx = deflator.mic_idx
    r_mic = r64.index_select(1, mic_idx)
    w_mic = w_full.index_select(1, mic_idx)
    out = total.clone()
    for n in range(b):
        for ids in deflator.shell_slices:
            w_s = w_mic[n, ids]
            c_s = ctf_mic[n, ids]
            for modes, comp in ((deflator.even_modes, r_mic[n, ids].real), (deflator.odd_modes, r_mic[n, ids].imag)):
                u_s = c_s[:, None] * modes[ids]  # [M_s, r]
                gram = u_s.T @ (w_s[:, None] * u_s)
                rhs = u_s.T @ (w_s * comp)
                alpha = torch.linalg.pinv(gram, rcond=1e-12) @ rhs
                out[n] = out[n] - (rhs * alpha).sum()
    return out


def test_micelle_deflated_loss_matches_exact_h_inf_under_colored_weights_and_gradcheck():
    """Verify colored 2D weights match exact Woodbury H_inf, operator axioms, and gradcheck."""
    d = 16
    apix = 4.0
    fov = d * apix  # 64 A -> r_lo = 2, r_hi = 4
    kx_al, ky_al = _make_compact_disk(d, 6)
    w_uniform = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float32)
    v_ref = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex64)
    deflator = AnnularMicelleDeflator(v_ref, kx_al, ky_al, w_uniform, d0=d, fov=fov, band_A=(16.0, 50.0))
    assert deflator.active and deflator.n_shells >= 2

    rng = torch.Generator().manual_seed(2026)
    b = 3
    ctf = _sample_ctf(b, apix=apix, dtype=torch.float64)

    w_colored_2d = 0.3 + 4.5 * torch.rand((b, kx_al.numel()), generator=rng, dtype=torch.float64)
    w_colored_2d[:, (kx_al == 0) & (ky_al == 0)] = 0.0
    sw_colored_2d = w_colored_2d.sqrt()

    pred = (
        torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64)
        + 1j * torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64)
    ).requires_grad_(True)
    obs = (
        torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64)
        + 1j * torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64)
    )

    # 1. basis=None automatically builds exact W-whitened H_inf basis for caller's sqrt_weights.
    got = micelle_deflated_loss(pred, obs, sw_colored_2d, deflator, ctf, reduction="none")
    ref = _exact_woodbury_h_inf_quad(pred.detach() - obs, w_colored_2d, deflator, ctf)
    torch.testing.assert_close(got, ref, rtol=1e-11, atol=1e-11)

    # 2. Pure micelle nuisance signal U * alpha is annihilated to machine precision.
    ctf_mic = evaluate_ctf(ctf, deflator.coords_mic, d)
    nuis = torch.zeros_like(obs)
    for ids in deflator.shell_slices:
        c_re = torch.randn((b, 3), generator=rng, dtype=torch.float64)
        c_im = torch.randn((b, 2), generator=rng, dtype=torch.float64)
        m_re = ctf_mic[:, ids] * (deflator.even_modes[ids][None] * c_re[:, None, :]).sum(dim=-1)
        m_im = ctf_mic[:, ids] * (deflator.odd_modes[ids][None] * c_im[:, None, :]).sum(dim=-1)
        nuis[:, deflator.mic_idx[ids]] = torch.complex(m_re, m_im)
    loss_nuis = micelle_deflated_loss(nuis, torch.zeros_like(nuis), sw_colored_2d, deflator, ctf, reduction="sum")
    assert float(loss_nuis.item()) < 1e-24

    # 3. Precomputed basis parity, idempotence, self-adjointness, residual orthogonality, gradcheck.
    q_re, q_im, _ = build_micelle_basis(deflator, ctf, dtype=torch.float64, sqrt_weights=sw_colored_2d)
    got_pre = micelle_deflated_loss(pred, obs, sw_colored_2d, deflator, ctf, basis=(q_re, q_im), reduction="none")
    torch.testing.assert_close(got_pre, ref, rtol=1e-11, atol=1e-11)

    z1 = (pred.detach() - obs) * sw_colored_2d
    z2 = (
        torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64)
        + 1j * torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64)
    )
    p1 = micelle_deflate_residual(z1, deflator, ctf, basis=(q_re, q_im), sqrt_weights=sw_colored_2d)
    p1_again = micelle_deflate_residual(p1, deflator, ctf, basis=(q_re, q_im), sqrt_weights=sw_colored_2d)
    p2 = micelle_deflate_residual(z2, deflator, ctf, basis=(q_re, q_im), sqrt_weights=sw_colored_2d)
    torch.testing.assert_close(p1_again, p1, rtol=1e-12, atol=1e-12)
    lhs = (p1.real * z2.real + p1.imag * z2.imag).sum(dim=-1)
    rhs = (z1.real * p2.real + z1.imag * p2.imag).sum(dim=-1)
    torch.testing.assert_close(lhs, rhs, rtol=1e-12, atol=1e-12)
    p1_mic = p1.index_select(1, deflator.mic_idx)
    assert float(torch.bmm(q_re.transpose(1, 2), p1_mic.real.unsqueeze(-1)).abs().max().item()) < 1e-13
    assert float(torch.bmm(q_im.transpose(1, 2), p1_mic.imag.unsqueeze(-1)).abs().max().item()) < 1e-13

    assert gradcheck(
        lambda p: micelle_deflated_loss(p, obs, sw_colored_2d, deflator, ctf, basis=(q_re, q_im), reduction="sum"),
        (pred,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
        fast_mode=True,
    )

    # 4. Stale basis built for uniform deflator.scale_mic must raise ValueError under colored weights.
    q_re_stale, q_im_stale, _ = build_micelle_basis(deflator, ctf, dtype=torch.float64)
    with pytest.raises(ValueError, match="does not match sqrt_weights precision"):
        micelle_deflated_loss(pred, obs, sw_colored_2d, deflator, ctf, basis=(q_re_stale, q_im_stale))


def test_precomputed_basis_validation_rejects_counterexamples_and_accepts_equivalents():
    """Cover extra-rank, near-collinear rotated-subspace, zero-CTF, malformed, and equivalent bases."""
    d = 16
    apix = 4.0
    fov = d * apix  # r_lo=2, r_hi=4
    kx_al, ky_al = _make_compact_disk(d, 6)
    w_uniform = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float32)
    v_ref = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex64)
    deflator = AnnularMicelleDeflator(v_ref, kx_al, ky_al, w_uniform, d0=d, fov=fov, band_A=(16.0, 50.0))

    rng = torch.Generator().manual_seed(77)
    b = 2
    ctf = _sample_ctf(b, apix=apix, dtype=torch.float64)
    pred = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )
    obs = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )

    # Counterexample 1: rank-1 shell A = [e1, e1] vs rank-2 orthonormal Q = [e1, e2].
    ids0 = deflator.shell_slices[0]
    assert ids0.numel() >= 3
    sw_rank1 = torch.zeros((b, kx_al.numel()), dtype=torch.float64)
    sw_rank1[:, deflator.mic_idx[ids0[0]]] = 2.0
    q_re1, q_im1, _ = build_micelle_basis(deflator, ctf, dtype=torch.float64, sqrt_weights=sw_rank1)
    assert int((torch.linalg.vector_norm(q_re1[0], dim=0) > 0.5).sum().item()) == 1
    q_re_extra = q_re1.clone()
    q_re_extra[:, ids0[1], 1] = 1.0  # orthonormal extra direction orthogonal to e1
    with pytest.raises(ValueError, match="rank does not match"):
        micelle_deflated_loss(pred, obs, sw_rank1, deflator, ctf, basis=(q_re_extra, q_im1))

    # Counterexample 2: near-collinear rank-2 shell (A ~ [e1, e1 + O(1e-6) e2]) vs wrong Q = [e1, e3].
    # Old columnwise-residual check passed (residual < tol_proj), but spectral subspace distance is 1.0!
    p0, p1, p2 = int(ids0[0].item()), int(ids0[1].item()), int(ids0[2].item())
    for dt_r, dt_c, eps_w in ((torch.float64, torch.complex128, 2e-6), (torch.float32, torch.complex64, 2e-4)):
        sw_near = torch.zeros((b, kx_al.numel()), dtype=dt_r)
        sw_near[:, deflator.mic_idx[p0]] = 1.0
        sw_near[:, deflator.mic_idx[p1]] = eps_w
        q_re_near, q_im_near, _ = build_micelle_basis(
            deflator, ctf.to(dt_r), dtype=dt_r, sqrt_weights=sw_near
        )
        assert int((torch.linalg.vector_norm(q_re_near[0], dim=0) > 0.5).sum().item()) == 2
        q_re_wrong = torch.zeros_like(q_re_near)
        q_re_wrong[:, p0, 0] = 1.0
        q_re_wrong[:, p2, 1] = 1.0
        with pytest.raises(ValueError, match="subspace does not match"):
            micelle_deflated_loss(
                pred.to(dt_c),
                obs.to(dt_c),
                sw_near,
                deflator,
                ctf.to(dt_r),
                basis=(q_re_wrong, q_im_near),
            )

    # Mixed-precision rank divergence (A ~ diag(1, 1e-8)): FP64 rank is 2, FP32 rank is 1.
    # Passing either raw FP32 basis OR upcast FP32 basis into FP64 loss must be rejected!
    sw_mix = torch.zeros((b, kx_al.numel()), dtype=torch.float64)
    sw_mix[:, deflator.mic_idx[p0]] = 1.0
    sw_mix[:, deflator.mic_idx[p1]] = 2e-8
    q_re64_m, q_im64_m, _ = build_micelle_basis(deflator, ctf, dtype=torch.float64, sqrt_weights=sw_mix)
    q_re32_m, q_im32_m, _ = build_micelle_basis(
        deflator, ctf.to(torch.float32), dtype=torch.float32, sqrt_weights=sw_mix.to(torch.float32)
    )
    assert int((torch.linalg.vector_norm(q_re64_m[0], dim=0) > 0.5).sum().item()) == 2
    assert int((torch.linalg.vector_norm(q_re32_m[0], dim=0) > 0.5).sum().item()) == 1
    with pytest.raises(ValueError, match="dtype"):
        micelle_deflated_loss(pred, obs, sw_mix, deflator, ctf, basis=(q_re32_m, q_im32_m))
    with pytest.raises(ValueError, match="rank does not match"):
        micelle_deflated_loss(pred, obs, sw_mix, deflator, ctf, basis=(q_re32_m.double(), q_im32_m.double()))

    # Zero-CTF shell (all columns dropped -> true rank 0): nonzero stale basis must be rejected.
    ctf_zero = ctf.clone()
    ctf_zero[:, 0] = 0.0
    ctf_zero[:, 1] = 0.0
    ctf_zero[:, 4] = 0.0
    ctf_zero[:, 5] = 0.0  # w_amp = 0, df = 0, cs = 0 -> evaluate_ctf == 0 everywhere
    q_re0, q_im0, ctf_z = build_micelle_basis(deflator, ctf_zero, dtype=torch.float64)
    assert float(ctf_z.abs().max().item()) == 0.0
    assert float(q_re0.abs().max().item()) == 0.0 and float(q_im0.abs().max().item()) == 0.0
    q_re_live, q_im_live, _ = build_micelle_basis(deflator, ctf, dtype=torch.float64)
    with pytest.raises(ValueError, match="rank does not match"):
        micelle_deflated_loss(pred, obs, w_uniform.sqrt().double(), deflator, ctf_zero, basis=(q_re_live, q_im_live))
    # Tiny non-zero perturbation in zero-rank basis is also rejected.
    q_re_tiny = q_re0.clone()
    q_re_tiny[:, ids0[0], 0] = 1e-4
    with pytest.raises(ValueError, match="unit-norm or zero-padded"):
        micelle_deflated_loss(pred, obs, w_uniform.sqrt().double(), deflator, ctf_zero, basis=(q_re_tiny, q_im0))

    # Malformed bases: non-orthogonal, duplicate, scaled, NaN/Inf, wrong shape.
    sw_u = w_uniform.sqrt().double()
    q_non_ortho = q_re_live.clone()
    q_non_ortho[:, :, 1] = (q_re_live[:, :, 0] + q_re_live[:, :, 1]) / np.sqrt(2.0)
    with pytest.raises(ValueError, match="mutually orthogonal"):
        micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_non_ortho, q_im_live))

    q_dup = q_re_live.clone()
    q_dup[:, :, 1] = q_re_live[:, :, 0]
    with pytest.raises(ValueError, match="mutually orthogonal"):
        micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_dup, q_im_live))

    q_half_dup = q_re_live.clone()
    q_half_dup[:, :, 0] = q_re_live[:, :, 0] / np.sqrt(2.0)
    q_half_dup[:, :, 1] = q_re_live[:, :, 0] / np.sqrt(2.0)
    with pytest.raises(ValueError, match="unit-norm or zero-padded"):
        micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_half_dup, q_im_live))

    with pytest.raises(ValueError, match="unit-norm or zero-padded"):
        micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(2.0 * q_re_live, q_im_live))

    q_nan = q_re_live.clone()
    q_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_nan, q_im_live))

    q_inf = q_re_live.clone()
    q_inf[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="must be finite"):
        micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_inf, q_im_live))

    with pytest.raises(ValueError, match="shape mismatch"):
        micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_re_live[:, :, :-1], q_im_live))

    # Valid equivalent bases: sign flips, column permutations, and orthogonal rotation of active columns.
    base_loss = micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_re_live, q_im_live), reduction="none")
    signs = torch.where(torch.arange(q_re_live.shape[-1]) % 2 == 0, 1.0, -1.0).to(torch.float64)
    q_flip = q_re_live * signs[None, None, :]
    perm = torch.randperm(q_re_live.shape[-1], generator=rng)
    q_perm = q_re_live[:, :, perm]
    # Orthogonal rotation across all active columns of q_re_live (full rank here).
    active_cols = torch.linalg.vector_norm(q_re_live[0], dim=0) > 0.5
    r_act = int(active_cols.sum().item())
    rot_mat, _ = torch.linalg.qr(torch.randn((r_act, r_act), generator=rng, dtype=torch.float64))
    q_rot = q_re_live.clone()
    q_rot[:, :, active_cols] = torch.matmul(q_re_live[:, :, active_cols], rot_mat)
    for q_eq in (q_flip, q_perm, q_rot):
        got_eq = micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_eq, q_im_live), reduction="none")
        torch.testing.assert_close(got_eq, base_loss, rtol=1e-12, atol=1e-12)

    # In-place mutation of a previously validated basis must invalidate the version cache and raise ValueError.
    q_re_mut = q_re_live.clone()
    _ = micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_re_mut, q_im_live), reduction="none")
    q_re_mut[0, 0, 0] = 5.0
    with pytest.raises(ValueError, match="unit-norm or zero-padded"):
        micelle_deflated_loss(pred, obs, sw_u, deflator, ctf, basis=(q_re_mut, q_im_live))


def test_fp32_colored_weights_and_large_finite_weights():
    """Verify FP32 colored weights match FP64 H_inf and large finite weights do not overflow MGS."""
    d = 16
    apix = 4.0
    fov = d * apix
    kx_al, ky_al = _make_compact_disk(d, 6)
    w_uniform = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float32)
    v_ref = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex64)
    deflator = AnnularMicelleDeflator(v_ref, kx_al, ky_al, w_uniform, d0=d, fov=fov, band_A=(16.0, 50.0))

    rng = torch.Generator().manual_seed(303)
    b = 3
    ctf64 = _sample_ctf(b, apix=apix, dtype=torch.float64)
    w_2d = 0.5 + 3.0 * torch.rand((b, kx_al.numel()), generator=rng, dtype=torch.float64)
    w_2d[:, (kx_al == 0) & (ky_al == 0)] = 0.0
    sw_2d = w_2d.sqrt()
    pred64 = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )
    obs64 = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )

    ref64 = _exact_woodbury_h_inf_quad(pred64 - obs64, w_2d, deflator, ctf64)
    got32 = micelle_deflated_loss(
        pred64.to(torch.complex64),
        obs64.to(torch.complex64),
        sw_2d.to(torch.float32),
        deflator,
        ctf64.to(torch.float32),
        reduction="none",
    )
    torch.testing.assert_close(got32.double(), ref64, rtol=1e-4, atol=1e-4)

    # Large finite FP32 sqrt_weights (~1e20, where w = sw^2 = 1e40 overflows FP32) must stay finite in MGS!
    sw_huge = (sw_2d * 1e20).to(torch.float32)
    assert bool(torch.isfinite(sw_huge).all())
    q_re_h, q_im_h, _ = build_micelle_basis(deflator, ctf64.to(torch.float32), dtype=torch.float32, sqrt_weights=sw_huge)
    q_re_n, q_im_n, _ = build_micelle_basis(
        deflator, ctf64.to(torch.float32), dtype=torch.float32, sqrt_weights=sw_2d.to(torch.float32)
    )
    assert bool(torch.isfinite(q_re_h).all()) and bool(torch.isfinite(q_im_h).all())
    torch.testing.assert_close(q_re_h, q_re_n, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q_im_h, q_im_n, rtol=1e-5, atol=1e-5)


def test_zero_weights_shapes_and_invalid_weight_inputs():
    """Verify all 4 valid weight shapes, zero-weight particles/shells/bins, and invalid input rejection."""
    d = 16
    apix = 4.0
    fov = d * apix
    kx_al, ky_al = _make_compact_disk(d, 6)
    w_uniform = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float32)
    v_ref = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex64)
    deflator = AnnularMicelleDeflator(v_ref, kx_al, ky_al, w_uniform, d0=d, fov=fov, band_A=(16.0, 50.0))

    rng = torch.Generator().manual_seed(404)
    b = 3
    ctf = _sample_ctf(b, apix=apix, dtype=torch.float64)
    sw_1d_k = (0.5 + 2.0 * torch.rand((kx_al.numel(),), generator=rng, dtype=torch.float64))
    sw_1d_k[(kx_al == 0) & (ky_al == 0)] = 0.0
    sw_1d_mic = sw_1d_k.index_select(0, deflator.mic_idx)
    sw_2d_k = sw_1d_k[None, :].expand(b, -1).contiguous()
    sw_2d_mic = sw_1d_mic[None, :].expand(b, -1).contiguous()

    # Explicitly verify K_mic < K so annulus-only shapes are genuinely distinct from full-disk shapes.
    assert deflator.k_mic < kx_al.numel()
    z_probe = (
        torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64)
        + 1j * torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64)
    )
    # build_micelle_basis, build_batch_basis, and micelle_deflate_residual accept all 4 shapes identically.
    q_ref = build_micelle_basis(deflator, ctf, dtype=torch.float64, sqrt_weights=sw_1d_k)
    q_batch_ref = deflator.build_batch_basis(ctf.to(torch.float32), sqrt_weights=sw_1d_k.to(torch.float32))
    z_def_ref = micelle_deflate_residual(z_probe, deflator, ctf, sqrt_weights=sw_1d_k)
    for sw_alt in (sw_1d_mic, sw_2d_k, sw_2d_mic):
        q_alt = build_micelle_basis(deflator, ctf, dtype=torch.float64, sqrt_weights=sw_alt)
        torch.testing.assert_close(q_alt[0], q_ref[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(q_alt[1], q_ref[1], rtol=0.0, atol=0.0)
        q_b_alt = deflator.build_batch_basis(ctf.to(torch.float32), sqrt_weights=sw_alt.to(torch.float32))
        torch.testing.assert_close(q_b_alt[0], q_batch_ref[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(q_b_alt[1], q_batch_ref[1], rtol=0.0, atol=0.0)
        z_def_alt = micelle_deflate_residual(z_probe, deflator, ctf, sqrt_weights=sw_alt)
        torch.testing.assert_close(z_def_alt, z_def_ref, rtol=0.0, atol=0.0)

    # micelle_deflated_loss accepts ONLY full-disk [K] and [B, K], and rejects [K_mic] and [B, K_mic].
    pred_s = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )
    obs_s = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )
    l_1d = micelle_deflated_loss(pred_s, obs_s, sw_1d_k, deflator, ctf, reduction="none")
    l_2d = micelle_deflated_loss(pred_s, obs_s, sw_2d_k, deflator, ctf, reduction="none")
    torch.testing.assert_close(l_1d, l_2d, rtol=0.0, atol=0.0)
    for bad_loss_sw in (sw_1d_mic, sw_2d_mic):
        with pytest.raises(ValueError):
            micelle_deflated_loss(pred_s, obs_s, bad_loss_sw, deflator, ctf)

    # Zero-weight particle (b=0), whole-shell zero weight (b=1, shell 0), partial-bin zero weight (b=2).
    sw_z = sw_2d_k.clone()
    sw_z[0, :] = 0.0
    sw_z[1, deflator.mic_idx[deflator.shell_slices[0]]] = 0.0
    sw_z[2, deflator.mic_idx[deflator.shell_slices[0][:2]]] = 0.0
    pred = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )
    obs = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )
    loss_z = micelle_deflated_loss(pred, obs, sw_z, deflator, ctf, reduction="none")
    ref_z = _exact_woodbury_h_inf_quad(pred - obs, sw_z.square(), deflator, ctf)
    assert bool(torch.isfinite(loss_z).all())
    assert float(loss_z[0].item()) == 0.0
    torch.testing.assert_close(loss_z, ref_z, rtol=1e-11, atol=1e-11)
    # Zero-weight bin perturbation must have zero effect on loss.
    pred_bump = pred.clone()
    pred_bump[2, deflator.mic_idx[deflator.shell_slices[0][:2]]] += 1e3
    loss_bump = micelle_deflated_loss(pred_bump, obs, sw_z, deflator, ctf, reduction="none")
    torch.testing.assert_close(loss_bump, loss_z, rtol=1e-12, atol=1e-12)

    # Invalid weight inputs: negative, NaN, Inf, wrong length, wrong batch, 3D.
    for bad_sw in (
        -sw_1d_k,
        torch.where(torch.arange(kx_al.numel()) == 0, float("nan"), sw_1d_k),
        torch.where(torch.arange(kx_al.numel()) == 0, float("inf"), sw_1d_k),
        sw_1d_k[:-1],
        sw_2d_k[:-1],
        sw_2d_k.unsqueeze(0),
    ):
        with pytest.raises(ValueError):
            micelle_deflated_loss(pred, obs, bad_sw, deflator, ctf)


def test_orthonormalize_small_ctf_zero_boundaries_and_rank_deficiency():
    """Verify scale-invariant CTF-zero drop, strict '>' threshold boundary, and rank-deficient columns."""
    rng = torch.Generator().manual_seed(99)
    raw = torch.randn((2, 12, 3), generator=rng, dtype=torch.float64)
    for scale in (1e-10, 1.0, 1e10):
        ref_norm = torch.full((2,), scale, dtype=torch.float64)
        a_zero = raw * (1e-15 * scale)
        q_zero = _orthonormalize_small(a_zero, rtol=1e-6, ref_norm=ref_norm, out_dtype=torch.float64)
        assert float(q_zero.abs().max().item()) == 0.0

        a_live = raw * (1e-3 * scale)
        q_live = _orthonormalize_small(a_live, rtol=1e-6, ref_norm=ref_norm, out_dtype=torch.float64)
        gram = torch.bmm(q_live.transpose(1, 2), q_live)
        eye = torch.eye(3, dtype=torch.float64)[None].expand_as(gram)
        torch.testing.assert_close(gram, eye, atol=1e-12, rtol=1e-12)

    # Strict '>' boundary: norms below and equal to threshold drop to 0; strictly above is kept.
    rtol = 1e-6
    ref = torch.tensor([1.0], dtype=torch.float64)
    e = torch.eye(4, 3, dtype=torch.float64).unsqueeze(0)
    a_bound = torch.stack(
        [
            e[0, :, 0] * (rtol * (1.0 - 1e-6)),
            e[0, :, 1] * rtol,
            e[0, :, 2] * (rtol * (1.0 + 1e-6)),
        ],
        dim=-1,
    ).unsqueeze(0)
    q_bound = _orthonormalize_small(a_bound, rtol=rtol, ref_norm=ref, out_dtype=torch.float64)
    norms_b = torch.linalg.vector_norm(q_bound[0], dim=0)
    assert float(norms_b[0].item()) == 0.0
    assert float(norms_b[1].item()) == 0.0
    assert abs(float(norms_b[2].item()) - 1.0) < 1e-12

    # Duplicate, negated, near-collinear, and permuted columns.
    v1 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    v2 = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    a_dup = torch.stack((v1, v1, -v1), dim=-1).unsqueeze(0)
    q_dup = _orthonormalize_small(a_dup, rtol=1e-6, out_dtype=torch.float64)
    assert int((torch.linalg.vector_norm(q_dup[0], dim=0) > 0.5).sum().item()) == 1

    # Well-separated 2D subspace with redundant 3rd column: column permutations yield same projector as SVD.
    a_base = torch.stack((v1 + 0.5 * v2, 2.0 * v1 - v2, -3.0 * v1 + 0.5 * v2), dim=-1).unsqueeze(0)
    u_svd, s_svd, _ = torch.linalg.svd(a_base[0], full_matrices=False)
    p_svd = u_svd[:, s_svd > 1e-12] @ u_svd[:, s_svd > 1e-12].T
    for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        q_p = _orthonormalize_small(a_base[:, :, list(perm)], rtol=1e-6, out_dtype=torch.float64)[0]
        assert int((torch.linalg.vector_norm(q_p, dim=0) > 0.5).sum().item()) == 2
        torch.testing.assert_close(q_p @ q_p.T, p_svd, atol=1e-12, rtol=1e-12)


def test_nyquist_even_odd_box_double_corner_and_hermitian_pairs():
    """Verify even/odd box Nyquist masks, double corner (D/2, -D/2), and kx=D/2 conjugate parity."""
    # 1. Even box d=16 covering Nyquist shell r=8 and double corner (8, -8) at r~11.
    d = 16
    apix = 2.0
    fov = d * apix  # 32 A -> band_A=(2.5, 16.0) gives r_lo=2, r_hi=13 (covers r=8 AND (8,-8) at r=11)
    ky_vals = (torch.fft.fftfreq(d) * d).round().to(torch.long)
    kx_vals = torch.arange(d // 2 + 1, dtype=torch.long)
    yy, xx = torch.meshgrid(ky_vals, kx_vals, indexing="ij")
    full_half = (xx > 0) | (yy >= 0) | (yy == -d // 2)
    kx_al, ky_al = xx[full_half].contiguous(), yy[full_half].contiguous()
    w_al = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float32)
    v_ref = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex64)
    deflator = AnnularMicelleDeflator(v_ref, kx_al, ky_al, w_al, d0=d, fov=fov, band_A=(2.5, 16.0))

    # Explicitly assert target Nyquist bins are present (no vacuous assertions!).
    coords = set(zip(deflator.kx_mic.tolist(), deflator.ky_mic.tolist()))
    for target in ((8, 0), (0, -8), (8, -8)):
        assert target in coords, f"Missing expected Nyquist bin {target}"
        idx = int(torch.nonzero((deflator.kx_mic == target[0]) & (deflator.ky_mic == target[1]))[0].item())
        assert bool(deflator.self_conjugate_mic[idx].item())
        assert float(deflator.odd_modes[idx].abs().max().item()) == 0.0

    # Non-self-conjugate kx=D/2 conjugate pair (8, +2) <-> (8, -2): basis respects Hermitian parity!
    idx_pos = int(torch.nonzero((deflator.kx_mic == 8) & (deflator.ky_mic == 2))[0].item())
    idx_neg = int(torch.nonzero((deflator.kx_mic == 8) & (deflator.ky_mic == -2))[0].item())
    torch.testing.assert_close(deflator.even_modes[idx_pos], deflator.even_modes[idx_neg], atol=1e-14, rtol=0.0)
    torch.testing.assert_close(deflator.odd_modes[idx_pos], -deflator.odd_modes[idx_neg], atol=1e-14, rtol=0.0)

    # Under conjugate-paired colored weights & isotropic CTF, Hermitian residual stays Hermitian on kx=D/2!
    ctf_iso = _sample_ctf(2, apix=apix, dtype=torch.float64)
    ctf_iso[:, 1] = ctf_iso[:, 0]  # isotropic defocus -> ctf(D/2, +m) == ctf(D/2, -m)
    rng_n = torch.Generator().manual_seed(555)
    sw_sym = (0.5 + 2.0 * torch.rand((2, kx_al.numel()), generator=rng_n, dtype=torch.float64))
    sw_sym[:, (kx_al == 0) & (ky_al == 0)] = 0.0
    for m in range(1, d // 2):
        ip = int(torch.nonzero((kx_al == d // 2) & (ky_al == m))[0].item())
        im = int(torch.nonzero((kx_al == d // 2) & (ky_al == -m))[0].item())
        sw_sym[:, im] = sw_sym[:, ip]
    q_re, q_im, _ = build_micelle_basis(deflator, ctf_iso, dtype=torch.float64, sqrt_weights=sw_sym)
    assert float(q_im[:, deflator.self_conjugate_mic, :].abs().max().item()) == 0.0
    z = torch.randn((2, kx_al.numel()), generator=rng_n, dtype=torch.float64) + 1j * torch.randn(
        (2, kx_al.numel()), generator=rng_n, dtype=torch.float64
    )
    sc_full = deflator.mic_idx[deflator.self_conjugate_mic]
    z[:, sc_full] = z[:, sc_full].real.to(z.dtype)
    for m in range(1, d // 2):
        ip = int(torch.nonzero((kx_al == d // 2) & (ky_al == m))[0].item())
        im = int(torch.nonzero((kx_al == d // 2) & (ky_al == -m))[0].item())
        z[:, im] = z[:, ip].conj()
    z_def = micelle_deflate_residual(z, deflator, ctf_iso, basis=(q_re, q_im), sqrt_weights=sw_sym)
    assert float(z_def[:, sc_full].imag.abs().max().item()) == 0.0
    for m in range(1, d // 2):
        ip = int(torch.nonzero((kx_al == d // 2) & (ky_al == m))[0].item())
        im = int(torch.nonzero((kx_al == d // 2) & (ky_al == -m))[0].item())
        torch.testing.assert_close(z_def[:, im], z_def[:, ip].conj(), atol=1e-12, rtol=1e-12)

    # Under rotated astigmatic CTF or asymmetric weights on kx=D/2, self-conjugate corners STILL stay
    # strictly real (imag == 0), while exact weighted H_inf quadratic form still matches Woodbury reference.
    ctf_astig = _sample_ctf(2, apix=apix, dtype=torch.float64)
    ctf_astig[:, 1] = ctf_astig[:, 0] - 4000.0
    ctf_astig[:, 2] = 0.6  # rotated astigmatism breaks ctf(D/2, +m) == ctf(D/2, -m)
    sw_asym = sw_sym.clone()
    ip2 = int(torch.nonzero((kx_al == d // 2) & (ky_al == 2))[0].item())
    im2 = int(torch.nonzero((kx_al == d // 2) & (ky_al == -2))[0].item())
    sw_asym[:, im2] = sw_asym[:, ip2] * 3.0
    z_def_asym = micelle_deflate_residual(z, deflator, ctf_astig, sqrt_weights=sw_asym)
    assert float(z_def_asym[:, sc_full].imag.abs().max().item()) == 0.0
    loss_asym = micelle_deflated_loss(z, torch.zeros_like(z), sw_asym, deflator, ctf_astig, reduction="none")
    ref_asym = _exact_woodbury_h_inf_quad(z, sw_asym.square(), deflator, ctf_astig)
    torch.testing.assert_close(loss_asym, ref_asym, rtol=1e-11, atol=1e-11)

    # Nonzero q_im on self-conjugate bin must be rejected by precomputed basis validator.
    q_im_bad = q_im.clone()
    q_im_bad[:, deflator.self_conjugate_mic, 0] = 1e-3
    with pytest.raises(ValueError, match="self-conjugate"):
        micelle_deflate_residual(z, deflator, ctf_iso, basis=(q_re, q_im_bad), sqrt_weights=sw_sym)

    # 2. Odd box d=15: kx=7 and ky=+-7 are NOT Nyquist self-conjugate!
    d_odd = 15
    fov_odd = d_odd * apix
    kx_o, ky_o = _make_compact_disk(d_odd, d_odd // 2)
    w_o = torch.where((kx_o == 0) & (ky_o == 0), 0.0, 2.0).to(torch.float32)
    v_odd = torch.zeros((d_odd, d_odd, d_odd // 2 + 1), dtype=torch.complex64)
    def_odd = AnnularMicelleDeflator(v_odd, kx_o, ky_o, w_o, d0=d_odd, fov=fov_odd, band_A=(4.0, 15.0))
    coords_o = set(zip(def_odd.kx_mic.tolist(), def_odd.ky_mic.tolist()))
    assert (7, 0) in coords_o and (0, 7) in coords_o
    assert not bool(def_odd.self_conjugate_mic.any())
    idx_70 = int(torch.nonzero((def_odd.kx_mic == 7) & (def_odd.ky_mic == 0))[0].item())
    assert abs(float(def_odd.odd_modes[idx_70, 0].item()) - 1.0) < 1e-12


def test_relion_bridge_import_smoke():
    """Verify triton_cryoem.relion and relion_bridge import cleanly without stale symbols."""
    import triton_cryoem.relion as relion_pkg
    import triton_cryoem.relion_bridge as relion_bridge

    assert hasattr(relion_pkg, "run_job")
    assert hasattr(relion_bridge, "run_job")
    assert not hasattr(relion_pkg, "_diagnose_half_micelle")
    assert not hasattr(relion_bridge, "_diagnose_half_micelle")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
@pytest.mark.parametrize("weighted", [False, True])
def test_mps_micelle_basis_and_precomputed_residual(weighted):
    d = 16
    x, y = _make_compact_disk(d, 6)
    ctf = _sample_ctf(2, dtype=torch.float32)
    scales = torch.linspace(.5, 1.5, 2 * x.numel()).view(2, -1)
    z = torch.randn(scales.shape, dtype=torch.complex64, generator=torch.Generator().manual_seed(593))

    def run(device):
        v = torch.zeros(d, d, d // 2 + 1, dtype=torch.complex64, device=device)
        weights = torch.ones_like(x, dtype=torch.float32, device=device)
        model = AnnularMicelleDeflator(v, x.to(device), y.to(device), weights, d0=d, fov=64.)
        batch = ctf.to(device)
        sw = scales.to(device) if weighted else None
        q_re, q_im, values = build_micelle_basis(model, batch, sqrt_weights=sw)
        assert model.active and model.even_modes.dtype == torch.float64
        for t in (q_re, q_im, values):
            assert t.device.type == device and t.dtype == torch.float32
        source = z.to(device).detach().requires_grad_()
        residual = micelle_deflate_residual(source, model, batch, basis=(q_re, q_im), sqrt_weights=sw)
        grad, = torch.autograd.grad(residual.abs().square().sum(), source)
        return q_re, q_im, values, residual.detach(), grad

    for got, expected in zip(run("mps"), run("cpu"), strict=True):
        torch.testing.assert_close(got.cpu(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_micelle_deflated_loss_colored_weights_parity_and_gradcheck():
    """Verify CUDA FP64 & FP32 colored-weight H_inf deflation, gradcheck, and reverse mismatch."""
    d = 16
    apix = 4.0
    fov = d * apix
    kx_al, ky_al = _make_compact_disk(d, 6)
    w_uniform = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float32)
    v_ref_cpu = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex64)
    deflator_cpu = AnnularMicelleDeflator(v_ref_cpu, kx_al, ky_al, w_uniform, d0=d, fov=fov, band_A=(16.0, 50.0))
    deflator_gpu = AnnularMicelleDeflator(
        v_ref_cpu.cuda(), kx_al.cuda(), ky_al.cuda(), w_uniform.cuda(), d0=d, fov=fov, band_A=(16.0, 50.0)
    )

    rng = torch.Generator().manual_seed(2027)
    b = 3
    ctf_cpu = _sample_ctf(b, apix=apix, dtype=torch.float64)
    w_2d_cpu = 0.4 + 3.5 * torch.rand((b, kx_al.numel()), generator=rng, dtype=torch.float64)
    w_2d_cpu[:, (kx_al == 0) & (ky_al == 0)] = 0.0
    sw_2d_cpu = w_2d_cpu.sqrt()
    pred_cpu = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )
    obs_cpu = torch.randn((b, kx_al.numel()), generator=rng, dtype=torch.float64) + 1j * torch.randn(
        (b, kx_al.numel()), generator=rng, dtype=torch.float64
    )

    ref = _exact_woodbury_h_inf_quad(pred_cpu - obs_cpu, w_2d_cpu, deflator_cpu, ctf_cpu)
    pred_gpu = pred_cpu.cuda().requires_grad_(True)
    obs_gpu = obs_cpu.cuda()
    sw_gpu = sw_2d_cpu.cuda()
    ctf_gpu = ctf_cpu.cuda()

    got64 = micelle_deflated_loss(pred_gpu, obs_gpu, sw_gpu, deflator_gpu, ctf_gpu, reduction="none")
    torch.testing.assert_close(got64.cpu(), ref, rtol=1e-11, atol=1e-11)

    got32 = micelle_deflated_loss(
        pred_cpu.to(torch.complex64).cuda(),
        obs_cpu.to(torch.complex64).cuda(),
        sw_2d_cpu.to(torch.float32).cuda(),
        deflator_gpu,
        ctf_cpu.to(torch.float32).cuda(),
        reduction="none",
    )
    torch.testing.assert_close(got32.cpu().double(), ref, rtol=1e-4, atol=1e-4)

    q_re, q_im, _ = build_micelle_basis(deflator_gpu, ctf_gpu, dtype=torch.float64, sqrt_weights=sw_gpu)
    assert gradcheck(
        lambda p: micelle_deflated_loss(p, obs_gpu, sw_gpu, deflator_gpu, ctf_gpu, basis=(q_re, q_im), reduction="sum"),
        (pred_gpu,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
        fast_mode=True,
    )
    # Reverse mismatch (colored basis passed with uniform weights) must also raise ValueError.
    with pytest.raises(ValueError, match="does not match sqrt_weights precision"):
        micelle_deflated_loss(pred_gpu, obs_gpu, w_uniform.sqrt().cuda(), deflator_gpu, ctf_gpu, basis=(q_re, q_im))

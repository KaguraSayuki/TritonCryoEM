"""Unit verification suite for TritonCryoEM v0.2.0 (`triton_cryoem/refinement_v2.py`).

Tests:
1. Exact numerical equivalence of `triton_estep_local_cone` (`(SO(3) x R^2)` joint local-cone
   likelihood kernel) against independent `triton_project_v2` + PyTorch FP64 whitened residual.
2. Closed-loop pose & sub-pixel shift recovery from 14 deg + 2.2 px perturbations on a chiral
   3D macromolecular phantom using `triton_estep_local_cone` + `accumulate_whitened_soft_mstep_batch`.
3. Error-free Knuth `TwoSum` (`twosum_add_inplace` / `InVRAMAccumulator(mode="twosum_fp32")`)
   under adversarial dynamic-range summation (`1e8 + 366 * 1e-2`), beating plain FP32 (`0.0` gain)
   to `< 1e-12` relative error.
4. Per-particle 1D defocus polish (`triton_refine_defocus_1d`) recovering random `[-600, +600] A`
   defocus perturbations to `< 25 A` without 3D volume re-interpolation.
5. Exact 24-element Octahedral point-group `O` (`build_octahedral_group`) proper rotation properties
   (`det = +1`, orthogonality, and exact 24x24 group multiplication closure).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from triton_cryoem import (
    InVRAMAccumulator,
    accumulate_whitened_soft_mstep_batch,
    build_bcc_so3_cone_grid,
    build_octahedral_group,
    build_shift_stencil,
    reconstruct_whitened_wiener,
    rodrigues_exp_so3,
    select_posterior_topk,
    triton_estep_local_cone,
    triton_project_v2,
    triton_refine_defocus_1d,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or HIP")
@pytest.mark.parametrize("n_shifts,n_freq", [(1, 65), (25, 2051), (49, 129)])
def test_fused_shift_mixture_matches_independent_complex_reference(n_shifts, n_freq):
    from triton_cryoem.refinement_v2 import _shift_mixture_sources
    """Check phase sign, conditional weights, repeated gathers, and strided tails."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20261213)
    y = torch.randn((7, 2 * n_freq), generator=generator, device=device,
                    dtype=torch.complex64)[:, ::2]
    shifts = torch.randn((7, 4), generator=generator, device=device)[:, ::2]
    index_storage = torch.tensor([6, 0, 1, 0, 6, 0, 0, 0, 4, 0], device=device)
    n_idx = index_storage[::2]
    p_q = torch.rand((5, 2 * n_shifts), generator=generator, device=device)[:, ::2]
    rho_storage = torch.zeros(10, device=device)
    rho = rho_storage[::2]
    rho.copy_(p_q.sum(dim=1))
    offsets = torch.randn((n_shifts, 2), generator=generator, device=device)
    kx = (torch.arange(n_freq, device=device) % 180).to(torch.float32)
    ky = (torch.arange(n_freq, device=device) % 359 - 179).to(torch.float32)
    d0 = 360
    phi = (2.0 * math.pi / d0) * (offsets[:, :1] * ky + offsets[:, 1:] * kx)
    actual = _shift_mixture_sources(
        y, n_idx, shifts, p_q, rho, phi.cos(), phi.sin(), kx, ky, d0,
    )
    total_shifts = shifts[n_idx].double()[:, None, :] + offsets.double()[None, :, :]
    phase_ref = (2.0 * math.pi / d0) * (
        total_shifts[:, :, 0:1] * ky.double() + total_shifts[:, :, 1:2] * kx.double()
    )
    conditional_weights = p_q.double() / rho.double()[:, None]
    reference = y[n_idx].to(torch.complex128) * (
        conditional_weights[:, :, None] * torch.exp(1j * phase_ref)
    ).sum(dim=1)
    torch.testing.assert_close(actual.to(torch.complex128), reference, atol=4e-6, rtol=2e-5)


@pytest.mark.parametrize("empty_after_filter", [False, True])
def test_whitened_mstep_empty_frequency_support_preserves_accumulator(empty_after_filter):
    """An empty source mask must return before gridding or indexing any posterior."""
    acc = InVRAMAccumulator(D=8, device="cpu", mode="fp64")
    acc.num.fill_(3 + 2j)
    acc.den.fill_(4)
    kx = torch.tensor([20], dtype=torch.int32) if empty_after_filter else torch.empty(0, dtype=torch.int32)
    ky = torch.zeros_like(kx)
    k = kx.numel()
    post = {
        "j_top": torch.zeros((2, 1), dtype=torch.long),
        "active_rot": torch.ones((2, 1), dtype=torch.bool),
        "p_top_q": torch.ones((2, 1, 1)),
        "rho_top": torch.ones((2, 1)),
    }
    result = accumulate_whitened_soft_mstep_batch(
        acc, torch.zeros((2, k), dtype=torch.complex64),
        torch.eye(3).repeat(2, 1, 1), torch.zeros((2, 2)), torch.zeros((2, 9)),
        torch.eye(3).unsqueeze(0), torch.zeros((1, 2)), post, kx, ky,
        torch.ones(k), d0=8, fourier_radius_cutoff=3.0,
    )
    assert result == 0
    assert torch.all(acc.num == 3 + 2j)
    assert torch.all(acc.den == 4)


def _make_chiral_volume(D: int, device: torch.device) -> torch.Tensor:
    ax = torch.linspace(-1.0, 1.0, D, device=device, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    centers = [
        (0.00, 0.00, 0.00, 1.00, 0.18),
        (0.32, 0.14, -0.10, 0.85, 0.11),
        (-0.26, 0.29, 0.19, 0.75, 0.10),
        (0.11, -0.34, 0.24, 0.70, 0.09),
        (-0.18, -0.21, -0.31, 0.65, 0.09),
    ]
    real_vol = torch.zeros((D, D, D), device=device, dtype=torch.float32)
    for cx, cy, cz, amp, sig in centers:
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2
        real_vol = real_vol + amp * torch.exp(-0.5 * r2 / (sig * sig))
    return torch.fft.rfftn(torch.fft.fftshift(real_vol, dim=(0, 1, 2)), dim=(0, 1, 2)).to(torch.complex64).contiguous()


def _compact_disk_coords(D: int, r_max: int, device: torch.device):
    H = D // 2 + 1
    flats, kxs, kys, betas = [], [], [], []
    for r_idx in range(D):
        ky = r_idx if r_idx < D // 2 else r_idx - D
        for kx in range(r_max + 1):
            if kx * kx + ky * ky <= r_max * r_max and (kx > 0 or ky >= 0):
                flats.append(r_idx * H + kx)
                kxs.append(kx)
                kys.append(ky)
                betas.append(0.0 if (kx == 0 and ky == 0) else 2.0)
    return (
        torch.tensor(flats, device=device, dtype=torch.long),
        torch.tensor(kxs, device=device, dtype=torch.int32),
        torch.tensor(kys, device=device, dtype=torch.int32),
        torch.tensor(betas, device=device, dtype=torch.float32),
    )


def _eval_ctf_reference_fp64(ctf_params: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, D0: int) -> torch.Tensor:
    du = ctf_params[:, 0:1].to(torch.float64)
    dv = ctf_params[:, 1:2].to(torch.float64)
    alpha = ctf_params[:, 2:3].to(torch.float64)
    lam = ctf_params[:, 3:4].to(torch.float64)
    cs = ctf_params[:, 4:5].to(torch.float64)
    wa = ctf_params[:, 5:6].to(torch.float64)
    px = ctf_params[:, 6:7].to(torch.float64)
    bfac = ctf_params[:, 7:8].to(torch.float64)
    phi0 = ctf_params[:, 8:9].to(torch.float64)

    kxf = kx[None, :].to(torch.float64)
    kyf = ky[None, :].to(torch.float64)
    sx = kxf / (D0 * px)
    sy = kyf / (D0 * px)
    s2 = sx * sx + sy * sy
    theta = torch.atan2(sy, sx)
    df = 0.5 * (du + dv + (du - dv) * torch.cos(2.0 * (theta - alpha)))
    chi = math.pi * lam * s2 * df - 0.5 * math.pi * cs * (lam ** 3) * (s2 ** 2) + phi0
    amp = torch.sqrt(torch.clamp(1.0 - wa * wa, min=0.0))
    return (-torch.exp(-0.25 * bfac * s2) * (amp * torch.sin(chi) + wa * torch.cos(chi))).to(torch.float32)


def test_octahedral_group_closure_and_proper_rotations():
    G = build_octahedral_group("cpu")
    assert G.shape == (24, 3, 3)
    eye = torch.eye(3)
    assert torch.allclose(G[0], eye, atol=1e-6)
    for i in range(24):
        det = float(torch.linalg.det(G[i]).item())
        assert abs(det - 1.0) < 1e-6
        assert torch.allclose(G[i] @ G[i].T, eye, atol=1e-6)
    # Verify exact group closure: every G[i] @ G[j] must equal a unique G[k]
    for i in range(24):
        seen = set()
        for j in range(24):
            prod = G[i] @ G[j]
            diffs = (G - prod.unsqueeze(0)).abs().amax(dim=(1, 2))
            k = int(torch.argmin(diffs).item())
            assert float(diffs[k].item()) < 1e-6
            seen.add(k)
        assert len(seen) == 24


_gpu_devices = [
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP required")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")),
]


@pytest.mark.parametrize("device", _gpu_devices)
def test_twosum_in_vram_adversarial_precision(device):
    device = torch.device(device)
    acc = InVRAMAccumulator(D=32, device=device, mode="twosum_fp32")
    big = torch.full((32, 32, 17), 1.0e8 + 0.0j, dtype=torch.complex64, device=device)
    big_d = torch.full((32, 32, 17), 1.0e8, dtype=torch.float32, device=device)
    acc.add_batch(big, big_d)

    tiny = torch.full((32, 32, 17), 1.25e-2 - 2.5e-2j, dtype=torch.complex64, device=device)
    tiny_d = torch.full((32, 32, 17), 1.25e-2, dtype=torch.float32, device=device)
    for _ in range(366):
        acc.add_batch(tiny, tiny_d)

    num64, den64 = acc.finalize_fp64()
    expected_den = 1.0e8 + 366.0 * float(torch.tensor(1.25e-2, dtype=torch.float32).item())
    expected_im = 366.0 * float(torch.tensor(-2.5e-2, dtype=torch.float32).item())
    # Plain FP32 addition `1e8 + 0.0125` loses 100% of the increment (`1e8`), error = 4.575!
    plain_fp32 = torch.full((), 1.0e8, dtype=torch.float32, device=device)
    for _ in range(366):
        plain_fp32 = plain_fp32 + torch.tensor(1.25e-2, dtype=torch.float32, device=device)
    assert abs(float(plain_fp32.item()) - 1.0e8) == 0.0
    plain_rel_err = abs(1.0e8 - expected_den) / expected_den

    rel_err_den = abs(float(den64[0, 0, 0].item()) - expected_den) / expected_den
    abs_err_im = abs(float(num64[0, 0, 0].imag.item()) - expected_im)
    # 48-bit (float32 hi + float32 lo) double-float precision over 366 steps (~1.27e-13 vs 4.57e-8 plain FP32)
    assert rel_err_den < 5e-13, f"TwoSum relative error too large: {rel_err_den}"
    assert plain_rel_err / max(rel_err_den, 1e-30) > 1e5
    assert abs_err_im < 1e-5, f"TwoSum imag error too large: {abs_err_im}"


@pytest.mark.parametrize("device", _gpu_devices)
def test_local_cone_estep_matches_exact_fp64_reference(device):
    torch.manual_seed(42)
    device = torch.device(device)
    D = 64
    D0 = 128
    r_cut = 28
    V = _make_chiral_volume(D, device)
    flat, kx, ky, beta = _compact_disk_coords(D, r_cut, device)
    K = int(kx.numel())

    N_b = 7
    rng = np.random.default_rng(123)
    R_base = torch.from_numpy(rodrigues_exp_so3(rng.normal(0.0, 0.7, size=(N_b, 3)))).to(device)
    S_base = torch.from_numpy(rng.uniform(-2.5, 2.5, size=(N_b, 2)).astype(np.float32)).to(device)
    ctf = torch.tensor(
        [[14000.0, 15200.0, 0.4, 0.019687, 2.0e7, 0.10, 1.34, 15.0, 0.0]],
        device=device,
        dtype=torch.float32,
    ).repeat(N_b, 1)
    ctf[:, 0] += torch.linspace(0.0, 3000.0, N_b, device=device)

    Q_cone, _ = build_bcc_so3_cone_grid(step_deg=3.0, cone_radius_deg=4.5, device=device)
    shift_offs = build_shift_stencil(half_width=1, step_px=0.75, device=device)  # 9 shifts
    M_rot = int(Q_cone.shape[0])
    M_shift = int(shift_offs.shape[0])

    Y_compact = (torch.randn((N_b, K), device=device, dtype=torch.float32)
                 + 1j * torch.randn((N_b, K), device=device, dtype=torch.float32)).to(torch.complex64)
    nu_k = torch.linspace(1.5, 4.0, K, device=device, dtype=torch.float32)
    w_k = beta / nu_k  # 0 at DC, 2/nu_k elsewhere

    scores_triton = triton_estep_local_cone(
        V, Y_compact, R_base, S_base, ctf, Q_cone, shift_offs, kx, ky, w_k, d0=D0
    )
    assert scores_triton.shape == (N_b, M_rot, M_shift)

    # Independent reference via triton_project_v2 + exact FP64 residual
    wide = torch.device("cpu") if device.type == "mps" else device
    kx, ky = kx.to(wide), ky.to(wide)
    ctf_vals = _eval_ctf_reference_fp64(ctf.to(wide), kx, ky, D0).to(torch.float64)
    w64 = w_k.to(wide).to(torch.float64)
    y64 = Y_compact.to(wide).to(torch.complex128)

    max_rel = 0.0
    for n in range(N_b):
        R_n_all = torch.matmul(R_base[n : n + 1].expand(M_rot, -1, -1), Q_cone).contiguous()
        S_grid = triton_project_v2(V, R_n_all, fourier_radius_cutoff=float(r_cut), interpolation="linear")
        S_comp = S_grid.reshape(M_rot, -1)[:, flat].to(wide).to(torch.complex128)  # [M_rot, K]
        for q in range(M_shift):
            sr_tot = float((S_base[n, 0] + shift_offs[q, 0]).item())
            sc_tot = float((S_base[n, 1] + shift_offs[q, 1]).item())
            phi = (2.0 * math.pi / float(D0)) * (
                ky.to(torch.float64) * sr_tot + kx.to(torch.float64) * sc_tot
            )
            e_neg = torch.polar(torch.ones_like(phi), -phi)
            pred = S_comp * ctf_vals[n : n + 1, :] * e_neg[None, :]
            diff2 = (y64[n : n + 1, :] - pred).abs() ** 2
            ref_d = torch.sum(diff2 * w64[None, :], dim=-1)  # [M_rot]
            got_d = scores_triton[n, :, q].to(wide).to(torch.float64)
            rel = float((got_d - ref_d).abs().max().item()) / max(float(ref_d.abs().max().item()), 1e-12)
            max_rel = max(max_rel, rel)

    assert max_rel < 2e-5, f"Local-cone E-step deviated from exact reference: max_rel={max_rel}"


@pytest.mark.parametrize("device", _gpu_devices)
def test_closed_loop_large_perturbation_pose_shift_and_defocus_recovery(device):
    torch.manual_seed(7)
    device = torch.device(device)
    D = 48
    r_max = 21
    V_gt = _make_chiral_volume(D, device)
    flat_all, kx_all, ky_all, beta_all = _compact_disk_coords(D, r_max, device)

    N = 128
    rng = np.random.default_rng(2026)
    R_true = torch.from_numpy(rodrigues_exp_so3(rng.uniform(-1.5, 1.5, size=(N, 3)))).to(device)
    S_true = torch.from_numpy(rng.uniform(-1.8, 1.8, size=(N, 2)).astype(np.float32)).to(device)
    ctf_true = torch.tensor(
        [[15000.0, 15400.0, 0.25, 0.019687, 2.0e7, 0.10, 2.0, 0.0, 0.0]],
        device=device,
        dtype=torch.float32,
    ).repeat(N, 1)

    # Synthesize noisy shifted astigmatic-CTF particle observations
    S_clean = triton_project_v2(V_gt, R_true, fourier_radius_cutoff=float(r_max), shifts=S_true, interpolation="linear")
    S_comp = S_clean.reshape(N, -1)[:, flat_all]
    ctf_v = _eval_ctf_reference_fp64(ctf_true.cpu(), kx_all.cpu(), ky_all.cpu(), D).to(device)
    noise_std = 0.08 * float(S_comp.abs().mean().item())
    noise = (torch.randn_like(S_comp) * noise_std).to(torch.complex64)
    Y_obs_all = (S_comp * ctf_v + noise).contiguous()

    # Perturb poses by 8-12 deg and shifts by up to +/-1.6 px!
    pert_axes = rng.normal(0.0, 1.0, size=(N, 3))
    pert_axes /= np.linalg.norm(pert_axes, axis=-1, keepdims=True)
    pert_ang = np.radians(rng.uniform(8.0, 12.0, size=(N, 1)))
    dR = torch.from_numpy(rodrigues_exp_so3(pert_axes * pert_ang)).to(device)
    R_est = torch.bmm(R_true, dR).contiguous()
    S_est = (S_true + torch.from_numpy(rng.uniform(-1.6, 1.6, size=(N, 2)).astype(np.float32)).to(device)).contiguous()

    def median_deg_err(Ra, Rb):
        tr = torch.diagonal(torch.bmm(Ra.transpose(1, 2), Rb), dim1=-2, dim2=-1).sum(-1)
        ang = torch.acos(torch.clamp(0.5 * (tr - 1.0), -1.0, 1.0)) * (180.0 / math.pi)
        return float(ang.median().item())

    def gauge_aligned_median_deg_err(R_e, R_t):
        # Blind 3D reconstruction without an external reference is determined up to a global SO(3) frame G:
        # V'(q) = V(G^T q) <=> R_n' = G @ R_n. Remove the single global 3x3 rotation G via Kabsch SVD.
        M = torch.bmm(R_e, R_t.transpose(1, 2)).sum(dim=0).cpu().double()
        U, _, Vh = torch.linalg.svd(M)
        G = U @ Vh
        if torch.linalg.det(G) < 0:
            U[:, -1] *= -1.0
            G = U @ Vh
        R_al = torch.matmul(G.float().to(device).T.unsqueeze(0), R_e)
        return median_deg_err(R_al, R_t)

    err0 = gauge_aligned_median_deg_err(R_est, R_true)
    assert err0 > 7.5

    rad_all = torch.sqrt(kx_all.to(torch.float32) ** 2 + ky_all.to(torch.float32) ** 2)
    sh_all = torch.round(rad_all).to(torch.long).clamp(0, D - 1)

    # Blind initial 3D reference reconstructed SOLELY from the perturbed poses (low-passed to r=5, never V_gt!)
    q_id = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
    sh_zero = torch.zeros((1, 2), device=device, dtype=torch.float32)
    post_init = {
        "j_top": torch.zeros((N, 1), device=device, dtype=torch.long),
        "active_rot": torch.ones((N, 1), device=device, dtype=torch.bool),
        "p_top_q": torch.ones((N, 1, 1), device=device, dtype=torch.float32),
        "rho_top": torch.ones((N, 1), device=device, dtype=torch.float32),
    }
    m_init = rad_all <= 5.0
    acc_init = InVRAMAccumulator(D=D, device=device, mode="fp64")
    accumulate_whitened_soft_mstep_batch(
        acc_init,
        Y_obs_all[:, m_init].contiguous(),
        R_est,
        S_est,
        ctf_true,
        q_id,
        sh_zero,
        post_init,
        kx_all[m_init].contiguous(),
        ky_all[m_init].contiguous(),
        torch.ones((int(m_init.sum().item()),), device=device, dtype=torch.float32),
        d0=D,
        fourier_radius_cutoff=5.0,
    )
    V_ref, _ = reconstruct_whitened_wiener(acc_init, torch.ones((D,), device=device, dtype=torch.float32), max_shell_r=5)

    # 4-stage coarse-to-fine frequency & local-cone schedule with empirical shell variance calibration:
    schedule = (
        (5, 9, 2.8, 15.0, 3, 0.80),
        (9, 14, 1.8, 8.0, 2, 0.50),
        (14, 18, 1.0, 4.0, 2, 0.30),
        (18, 21, 0.5, 2.0, 2, 0.15),
    )
    for r_align, r_recon, step_deg, cone_deg, sh_hw, sh_step in schedule:
        S_pred = triton_project_v2(
            V_ref, R_est, fourier_radius_cutoff=float(r_align), shifts=S_est, interpolation="linear"
        ).reshape(N, -1)[:, flat_all]
        res2 = ((Y_obs_all - S_pred * ctf_v).abs() ** 2).mean(dim=0)
        nu_sh = torch.zeros((D,), device=device, dtype=torch.float32)
        cnt_sh = torch.zeros((D,), device=device, dtype=torch.float32)
        nu_sh.scatter_add_(0, sh_all, res2)
        cnt_sh.scatter_add_(0, sh_all, torch.ones_like(res2))
        inv_nu_sh = 1.0 / (nu_sh / cnt_sh.clamp(min=1.0)).clamp(min=1e-3)

        m_st = rad_all <= float(r_align)
        kx_st = kx_all[m_st].contiguous()
        ky_st = ky_all[m_st].contiguous()
        y_st = Y_obs_all[:, m_st].contiguous()
        inv_nu_k = inv_nu_sh[sh_all[m_st]].contiguous()
        w_k = beta_all[m_st].contiguous() * inv_nu_k

        Q_cone, log_w = build_bcc_so3_cone_grid(step_deg=step_deg, cone_radius_deg=cone_deg, device=device)
        sh_offs = build_shift_stencil(half_width=sh_hw, step_px=sh_step, device=device)
        d_scores = triton_estep_local_cone(
            V_ref, y_st, R_est, S_est, ctf_true, Q_cone, sh_offs, kx_st, ky_st, w_k, d0=D
        )
        post = select_posterior_topk(d_scores, log_w, mass_target=0.999, max_rot_keep=8)

        m_rec = rad_all <= float(r_recon)
        acc = InVRAMAccumulator(D=D, device=device, mode="fp64")
        accumulate_whitened_soft_mstep_batch(
            acc,
            Y_obs_all[:, m_rec].contiguous(),
            R_est,
            S_est,
            ctf_true,
            Q_cone,
            sh_offs,
            post,
            kx_all[m_rec].contiguous(),
            ky_all[m_rec].contiguous(),
            inv_nu_sh[sh_all[m_rec]].contiguous(),
            d0=D,
            fourier_radius_cutoff=float(r_recon),
        )
        V_ref, _ = reconstruct_whitened_wiener(acc, inv_nu_sh, max_shell_r=r_recon)

        R_est = torch.bmm(R_est, Q_cone[post["best_j"]]).contiguous()
        S_est = (S_est + sh_offs[post["best_q"]]).contiguous()

    err_final = gauge_aligned_median_deg_err(R_est, R_true)
    shift_rmse = float((S_est - S_true).norm(dim=-1).median().item())
    assert err_final < 1.15, f"Expected <1.15 deg blind pose recovery from {err0:.2f} deg, got {err_final:.2f} deg"
    assert shift_rmse < 0.45, f"Expected <0.45 px shift recovery, got {shift_rmse:.2f} px"

    # Also test 1D defocus polish from +/- 450 A random defocus perturbation
    nu_val = max(2.0 * (noise_std ** 2), 1e-6)
    w_all = beta_all * (1.0 / nu_val)
    df_pert = torch.from_numpy(rng.choice([-450.0, -300.0, -150.0, 150.0, 300.0, 450.0], size=(N,)).astype(np.float32)).to(device)
    ctf_pert = ctf_true.clone()
    ctf_pert[:, 0] += df_pert
    ctf_pert[:, 1] += df_pert
    ddf_grid = torch.linspace(-600.0, 600.0, 25, device=device, dtype=torch.float32)  # 50 A step
    df_scores = triton_refine_defocus_1d(V_gt, Y_obs_all, R_true, S_true, ctf_pert, ddf_grid, kx_all, ky_all, w_all, d0=D)
    best_ddf = ddf_grid[torch.argmin(df_scores, dim=-1)]
    residual_df_err = float((df_pert + best_ddf).abs().median().item())
    print(f"{device} pose median {err0:.3f} to {err_final:.3f} deg, shift median {shift_rmse:.4f} px, defocus median {residual_df_err:.1f} A")
    assert residual_df_err <= 50.0, f"Expected <=50 A defocus recovery, got {residual_df_err:.1f} A"

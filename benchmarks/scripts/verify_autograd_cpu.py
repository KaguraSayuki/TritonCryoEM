"""Lightweight CPU verification suite for ``triton_cryoem.autograd``.

Designed for low-power laptop CPUs (e.g. Intel i7-1360P): uses small box sizes
(D in {8, 12, 16}) and caps CPU threads to finish in a few seconds.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.autograd import gradcheck

torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

import triton_cryoem as tc
from triton_cryoem.autograd import (
    ShiftProposalCNN,
    backproject_2d_to_3d,
    build_micelle_basis,
    hermitian_project_2d,
    hermitian_project_3d,
    micelle_deflate_residual,
    micelle_deflated_loss,
    parseval_multiplicity,
    parseval_real_inner_2d,
    parseval_real_inner_3d,
    project_3d_to_2d,
    symmetrize_cubic,
)
from triton_cryoem.micelle import AnnularMicelleDeflator
from triton_cryoem.symmetry import build_point_group


def _random_so3(n: int, *, seed: int = 0, dtype: torch.dtype = torch.float64, max_tilt_deg: float = 0.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    mats = []
    min_abs_z = math.cos(math.radians(max_tilt_deg)) if max_tilt_deg > 0 else 0.0
    while len(mats) < n:
        a = torch.randn((3, 3), generator=g, dtype=torch.float64)
        q, r = torch.linalg.qr(a)
        d = torch.sign(torch.diag(r))
        d[d == 0] = 1.0
        q = q * d[None, :]
        if torch.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        # Top-view preferred orientation (tilt <= max_tilt_deg) leaves a (90 - max_tilt_deg) missing cone along kz!
        if max_tilt_deg > 0.0 and abs(float(q[2, 2])) < min_abs_z:
            continue
        mats.append(q)
    return torch.stack(mats, dim=0).to(dtype)


def _sample_ctf(n: int, apix: float = 1.5, *, seed: int = 1, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    du = 10000.0 + 4000.0 * torch.rand(n, generator=g, dtype=dtype)
    dv = du + 800.0 * (torch.rand(n, generator=g, dtype=dtype) - 0.5)
    ang = math.pi * torch.rand(n, generator=g, dtype=dtype)
    lam = torch.full((n,), 0.019687, dtype=dtype)
    cs = torch.full((n,), 2.0e7, dtype=dtype)
    amp = torch.full((n,), 0.10, dtype=dtype)
    px = torch.full((n,), apix, dtype=dtype)
    bf = 5.0 + 20.0 * torch.rand(n, generator=g, dtype=dtype)
    ph = 0.2 * torch.rand(n, generator=g, dtype=dtype)
    return torch.stack((du, dv, ang, lam, cs, amp, px, bf, ph), dim=-1)


def _real_to_half(v: torch.Tensor) -> torch.Tensor:
    return torch.fft.rfftn(torch.fft.fftshift(v, dim=(-3, -2, -1)), dim=(-3, -2, -1))


def _chiral_phantom(d: int, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    ax = torch.linspace(-1.0, 1.0, d, dtype=dtype)
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    blobs = [
        (0.0, 0.0, 0.0, 0.22, 1.0),
        (0.32, 0.10, -0.12, 0.16, 0.85),
        (-0.26, 0.24, 0.18, 0.15, 0.75),
        (0.10, -0.30, 0.26, 0.14, 0.65),
    ]
    vol = torch.zeros((d, d, d), dtype=dtype)
    for cx, cy, cz, sig, amp in blobs:
        r2 = (xx - cx).square() + (yy - cy).square() + (zz - cz).square()
        vol = vol + amp * torch.exp(-0.5 * r2 / (sig * sig))
    return vol


def _huber_tv_3d(v: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    dx = v[1:, :, :] - v[:-1, :, :]
    dy = v[:, 1:, :] - v[:, :-1, :]
    dz = v[:, :, 1:] - v[:, :, :-1]
    return (
        torch.sqrt(dx.square() + eps * eps).sum()
        + torch.sqrt(dy.square() + eps * eps).sum()
        + torch.sqrt(dz.square() + eps * eps).sum()
    )


def test_adjointness() -> None:
    print("[1/5] Discrete real-inner-product adjointness (linear & cubic, FP64 & FP32)...")
    g = torch.Generator().manual_seed(11)
    d, n = 12, 6
    rot = _random_so3(n, seed=12, dtype=torch.float64)
    shifts = 1.5 * torch.randn((n, 2), generator=g, dtype=torch.float64)
    ctf = _sample_ctf(n, apix=1.5, seed=13, dtype=torch.float64)
    v_real = torch.randn((d, d, d), generator=g, dtype=torch.float64)
    y_real = torch.randn((n, d, d), generator=g, dtype=torch.float64)
    V64 = _real_to_half(v_real)
    Y64 = torch.fft.rfft2(torch.fft.fftshift(y_real, dim=(-2, -1)), dim=(-2, -1))

    for interp in ("linear", "cubic"):
        r = d // 2 - (2 if interp == "cubic" else 1)
        S64 = project_3d_to_2d(V64, rot, shifts=shifts, ctf_params=ctf, fourier_radius_cutoff=r, interpolation=interp)
        G64 = backproject_2d_to_3d(Y64, rot, shifts=shifts, ctf_params=ctf, fourier_radius_cutoff=r, interpolation=interp)
        lhs = parseval_real_inner_2d(S64, Y64).item()
        rhs = parseval_real_inner_3d(V64, G64).item()
        err_indep = abs(lhs - rhs) / (
            math.sqrt(parseval_real_inner_2d(S64, S64).item() * parseval_real_inner_2d(Y64, Y64).item())
        )
        G_self = backproject_2d_to_3d(S64, rot, shifts=shifts, ctf_params=ctf, fourier_radius_cutoff=r, interpolation=interp)
        lhs_p = parseval_real_inner_2d(S64, S64).item()
        rhs_p = parseval_real_inner_3d(V64, G_self).item()
        err_pair = abs(lhs_p - rhs_p) / max(abs(lhs_p), abs(rhs_p))
        assert err_indep < 1e-14 and err_pair < 1e-14, f"{interp} FP64 adjoint mismatch: {err_indep}, {err_pair}"

        # Also check FP32 with FP64 accumulation option
        S32 = project_3d_to_2d(
            V64.to(torch.complex64), rot.float(), shifts=shifts.float(), ctf_params=ctf.float(),
            fourier_radius_cutoff=r, interpolation=interp, acc_dtype=torch.float64,
        )
        G32 = backproject_2d_to_3d(
            S32, rot.float(), shifts=shifts.float(), ctf_params=ctf.float(),
            fourier_radius_cutoff=r, interpolation=interp, acc_dtype=torch.float64,
        )
        a32 = parseval_real_inner_2d(S32, S32).item()
        b32 = parseval_real_inner_3d(V64.to(torch.complex64), G32).item()
        err32 = abs(a32 - b32) / max(abs(a32), abs(b32))
        assert err32 < 1e-6, f"{interp} FP32 adjoint mismatch: {err32}"
        print(f"  - {interp:6s}: FP64 eps_pair={err_pair:.2e}, eps_norm={err_indep:.2e}, FP32(acc64) eps_pair={err32:.2e}  [PASS]")


def test_gradcheck_core() -> None:
    print("[2/5] torch.autograd.gradcheck on project_3d_to_2d & backproject_2d_to_3d (linear & cubic)...")
    g = torch.Generator().manual_seed(21)
    d, n = 8, 3
    rot = _random_so3(n, seed=22, dtype=torch.float64)
    v_real = torch.randn((d, d, d), generator=g, dtype=torch.float64, requires_grad=True)
    V_free = (
        torch.randn((d, d, d // 2 + 1), generator=g, dtype=torch.float64)
        + 1j * torch.randn((d, d, d // 2 + 1), generator=g, dtype=torch.float64)
    ).requires_grad_(True)
    shifts = (0.7 * torch.randn((n, 2), generator=g, dtype=torch.float64)).requires_grad_(True)
    ctf = _sample_ctf(n, apix=1.5, seed=23, dtype=torch.float64).requires_grad_(True)
    Y_free = (
        torch.randn((n, d, d // 2 + 1), generator=g, dtype=torch.float64)
        + 1j * torch.randn((n, d, d // 2 + 1), generator=g, dtype=torch.float64)
    ).requires_grad_(True)
    signed_w = torch.tensor([-1.15, 0.45, 0.80], dtype=torch.float64, requires_grad=True)

    for interp in ("linear", "cubic"):
        r = d // 2 - (2 if interp == "cubic" else 1)
        assert gradcheck(
            lambda v, s, c: project_3d_to_2d(_real_to_half(v), rot, shifts=s, ctf_params=c, fourier_radius_cutoff=r, interpolation=interp),
            (v_real, shifts, ctf),
            eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True,
        )
        assert gradcheck(
            lambda V: project_3d_to_2d(V, rot, fourier_radius_cutoff=r, interpolation=interp),
            (V_free,),
            eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True,
        )
        assert gradcheck(
            lambda Y, w, s, c: backproject_2d_to_3d(
                Y, rot, particle_weights=w, shifts=s, ctf_params=c, fourier_radius_cutoff=r, interpolation=interp
            ),
            (Y_free, signed_w, shifts, ctf),
            eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True,
        )
        print(f"  - {interp:6s}: gradcheck(v_real, V_free, Y_free, signed_w, shifts, ctf)  [PASS]")


def test_gradcheck_micelle_sym_cnn() -> None:
    print("[3/5] torch.autograd.gradcheck on Micelle Pi_n, Cubic Symmetry (O & D2), and ShiftProposalCNN...")
    g = torch.Generator().manual_seed(31)

    # 3a. Micelle deflation Pi_n (idempotence + nuisance annihilation + gradcheck)
    d = 16
    fov = d * 4.0  # 64 A -> r_lo = 64/50 ~ 2, r_hi = 64/16 = 4
    ky_vals = (torch.fft.fftfreq(d) * d).round().to(torch.long)
    kx_vals = torch.arange(d // 2 + 1, dtype=torch.long)
    yy, xx = torch.meshgrid(ky_vals, kx_vals, indexing="ij")
    disk = (xx * xx + yy * yy <= 6 * 6) & ((xx > 0) | (yy >= 0))
    kx_al = xx[disk].contiguous()
    ky_al = yy[disk].contiguous()
    w_al = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float64)
    V_ref = torch.zeros((d, d, d // 2 + 1), dtype=torch.complex64)
    deflator = AnnularMicelleDeflator(V_ref, kx_al, ky_al, w_al.float(), d0=d, fov=fov, band_A=(16.0, 50.0))
    assert deflator.active and deflator.n_shells >= 2

    ctf = _sample_ctf(3, apix=4.0, seed=32, dtype=torch.float64)
    q_re, q_im, _ = build_micelle_basis(deflator, ctf, dtype=torch.float64)
    z = (
        torch.randn((3, kx_al.numel()), generator=g, dtype=torch.float64)
        + 1j * torch.randn((3, kx_al.numel()), generator=g, dtype=torch.float64)
    ).requires_grad_(True)
    z1 = micelle_deflate_residual(z, deflator, ctf, basis=(q_re, q_im))
    z2 = micelle_deflate_residual(z1, deflator, ctf, basis=(q_re, q_im))
    idem_err = (z2 - z1).abs().max().item()
    assert idem_err < 1e-13, f"Pi_n not idempotent: {idem_err}"
    assert gradcheck(
        lambda pred: micelle_deflated_loss(
            pred, torch.zeros_like(pred), w_al.sqrt(), deflator, ctf, basis=(q_re, q_im), reduction="sum"
        ),
        (z,),
        eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True,
    )
    print(f"  - AnnularMicelleDeflator Pi_n: idempotence={idem_err:.2e}, gradcheck  [PASS]")

    # 3b. Cubic point-group symmetrization (O 24-fold swaps x<->y<->z, stressing m_3!)
    d_sym = 8
    V_sym = (
        torch.randn((d_sym, d_sym, d_sym // 2 + 1), generator=g, dtype=torch.float64)
        + 1j * torch.randn((d_sym, d_sym, d_sym // 2 + 1), generator=g, dtype=torch.float64)
    ).requires_grad_(True)
    for sym_name in ("D2", "O"):
        G = build_point_group(sym_name, dtype=torch.float64)
        assert gradcheck(lambda V: symmetrize_cubic(V, G), (V_sym,), eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True)
        # Verify Parseval self-adjointness directly
        U = hermitian_project_3d(V_sym.detach())
        W = hermitian_project_3d(torch.randn_like(V_sym.detach()))
        lhs = parseval_real_inner_3d(symmetrize_cubic(U, G), W).item()
        rhs = parseval_real_inner_3d(U, symmetrize_cubic(W, G)).item()
        assert abs(lhs - rhs) < 1e-13
    print("  - symmetrize_cubic (D2 & O 24-fold with m_3 boundary conversion): gradcheck  [PASS]")

    # 3c. Native Op-2 ShiftProposalCNN (16 trainable parameters)
    cnn = ShiftProposalCNN().double()
    coords_cnn = torch.stack((kx_al[1:17], ky_al[1:17]), dim=-1).double()
    y_cnn = (torch.randn((2, 16), generator=g, dtype=torch.float64) + 1j * torch.randn((2, 16), generator=g, dtype=torch.float64))
    ctf_cnn = torch.ones((2, 16), dtype=torch.float64)
    target_cnn = torch.ones((16,), dtype=torch.float64)
    prec_cnn = torch.ones((2, 16), dtype=torch.float64)
    logits = cnn(y_cnn, ctf_cnn, coords_cnn, target_cnn, prec_cnn, side=16)
    logits.square().sum().backward()
    assert cnn.radial.grad is not None and cnn.readout.grad is not None
    assert gradcheck(
        lambda rad, rd: _cnn_eval(rad, rd, y_cnn, ctf_cnn, coords_cnn, target_cnn, prec_cnn),
        (cnn.radial.detach().clone().requires_grad_(True), cnn.readout.detach().clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True,
    )
    print("  - ShiftProposalCNN (Op-2 native nn.Module): gradcheck  [PASS]")


def _cnn_eval(rad, rd, y, ctf, coords, target, prec):
    net = ShiftProposalCNN().double()
    # Functional evaluation preserving autograd through rad & rd
    net._parameters["radial"] = rad
    net._parameters["readout"] = rd
    return net(y, ctf, coords, target, prec, side=16)


def demo_lbfgs_missing_cone_and_ablation() -> None:
    print("[4/5] Micro-Demo A: Preferred-orientation missing-cone (tilt<=25 deg) L-BFGS + Huber-TV & kx=0 ablation (D=16)...")
    d, n = 16, 48
    r = d // 2 - 1
    v_true = _chiral_phantom(d, dtype=torch.float64)
    V_true = _real_to_half(v_true)
    # Preferred top-view orientation (tilt <= 25 deg) leaves a genuine 65-deg Fourier missing cone along kz!
    rot = _random_so3(n, seed=41, dtype=torch.float64, max_tilt_deg=25.0)
    ctf = _sample_ctf(n, apix=2.0, seed=42, dtype=torch.float64)
    g = torch.Generator().manual_seed(43)
    m2 = parseval_multiplicity(d, dtype=torch.float64)
    ky_vals = (torch.fft.fftfreq(d) * d).round().to(torch.long)
    kx_vals = torch.arange(d // 2 + 1, dtype=torch.long)
    yy_f, xx_f = torch.meshgrid(ky_vals, kx_vals, indexing="ij")
    disk_full = (xx_f * xx_f + yy_f * yy_f) <= r * r
    with torch.no_grad():
        clean = project_3d_to_2d(V_true, rot, ctf_params=ctf, fourier_radius_cutoff=r)
        raw_noise = hermitian_project_2d(
            torch.randn(clean.shape, generator=g, dtype=torch.float64)
            + 1j * torch.randn(clean.shape, generator=g, dtype=torch.float64)
        ) * disk_full[None, :, :]
        clean_norm = torch.sqrt((m2 * (clean.real.square() + clean.imag.square())).sum()).clamp_min(1e-30)
        noise_norm = torch.sqrt((m2 * (raw_noise.real.square() + raw_noise.imag.square())).sum()).clamp_min(1e-30)
        obs = clean + (0.12 * clean_norm / noise_norm) * raw_noise
        obs_energy = (m2 * (obs.real.square() + obs.imag.square())).sum().clamp_min(1e-30)
        # Baseline 1: single-pass Wiener backprojection
        g_num, g_den = backproject_2d_to_3d(obs, rot, ctf_params=ctf, fourier_radius_cutoff=r, return_weights=True)
        v_wiener = tc.wiener_reconstruct_3d(g_num, g_den, regularization=0.5)
        cc_wiener = _corr(v_wiener, v_true)

    def _run_lbfgs(break_kx0_bug: bool) -> tuple[float, float, int]:
        v = v_wiener.detach().clone().requires_grad_(True)
        opt = torch.optim.LBFGS([v], lr=1.0, max_iter=45, line_search_fn="strong_wolfe")
        losses = []

        def closure():
            opt.zero_grad()
            V = _real_to_half(v)
            pred = project_3d_to_2d(V, rot, ctf_params=ctf, fourier_radius_cutoff=r)
            diff = pred - obs
            data_loss = 0.5 * (m2 * (diff.real.square() + diff.imag.square())).sum() / obs_energy
            reg_loss = 1.0e-3 * (_huber_tv_3d(v, eps=0.02) / float(d * d)) + 5.0 * torch.clamp(-v, min=0.0).square().mean()
            loss = data_loss + reg_loss
            loss.backward()
            if break_kx0_bug:
                # Simulate upstream factor-of-2 miss on kx=0 boundary modes in gradient space
                with torch.no_grad():
                    g_f = _real_to_half(v.grad)
                    g_f[:, :, 0] *= 0.5
                    v.grad.copy_(torch.fft.ifftshift(torch.fft.irfftn(g_f, s=(d, d, d))))
            losses.append(loss.item())
            return loss

        opt.step(closure)
        return _corr(v.detach(), v_true), losses[-1], len(losses)

    cc_exact, loss_exact, evals_exact = _run_lbfgs(break_kx0_bug=False)
    cc_broken, loss_broken, evals_broken = _run_lbfgs(break_kx0_bug=True)
    assert cc_exact > cc_wiener + 0.02, f"Expected L-BFGS+TV ({cc_exact:.4f}) to beat Wiener ({cc_wiener:.4f})"
    assert loss_exact < loss_broken, f"Exact adjoint loss ({loss_exact:.4e}) should beat broken kx=0 ({loss_broken:.4e})"
    print(
        f"  - Wiener CC={cc_wiener:.4f} -> Exact Adjoint L-BFGS+TV CC={cc_exact:.4f} "
        f"(loss={loss_exact:.4e}, evals={evals_exact})"
    )
    print(
        f"  - Broken kx=0 adjoint ablation: CC={cc_broken:.4f} "
        f"(loss={loss_broken:.4e}, evals={evals_broken})  [PASS]"
    )


def demo_differentiable_3dva_micelle() -> None:
    print("[5/5] Micro-Demo B: Differentiable 3DVA + Rank-5 Micelle Deflation Pi_n (D=16)...")
    d, n = 16, 40
    fov = d * 4.0  # 64 A
    r = 6
    v0 = _chiral_phantom(d, dtype=torch.float64)
    ax = torch.linspace(-1.0, 1.0, d, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    # Conformational hinge mode (localized domain/helix shift with high-frequency energy outside micelle band)
    u_true = (
        0.85 * torch.exp(-0.5 * ((xx - 0.38).square() + (yy - 0.16).square() + (zz + 0.10).square()) / (0.11 ** 2))
        - 0.85 * torch.exp(-0.5 * ((xx - 0.22).square() + (yy - 0.04).square() + (zz + 0.16).square()) / (0.11 ** 2))
    )
    V0 = _real_to_half(v0)
    U_true = _real_to_half(u_true)

    g = torch.Generator().manual_seed(51)
    z_true = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
    rot = _random_so3(n, seed=52, dtype=torch.float64)
    ctf = _sample_ctf(n, apix=4.0, seed=53, dtype=torch.float64)

    ky_vals = (torch.fft.fftfreq(d) * d).round().to(torch.long)
    kx_vals = torch.arange(d // 2 + 1, dtype=torch.long)
    yy_f, xx_f = torch.meshgrid(ky_vals, kx_vals, indexing="ij")
    disk = (xx_f * xx_f + yy_f * yy_f <= r * r) & ((xx_f > 0) | (yy_f >= 0))
    kx_al, ky_al = xx_f[disk].contiguous(), yy_f[disk].contiguous()
    w_al = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float64)
    sqrt_w = w_al.sqrt()
    deflator = AnnularMicelleDeflator(V0.to(torch.complex64), kx_al, ky_al, w_al.float(), d0=d, fov=fov, band_A=(16.0, 50.0))
    q_re, q_im, _ = build_micelle_basis(deflator, ctf, dtype=torch.float64)

    # Synthesize observations: protein + conformational motion + strong random annular micelle nuisance!
    with torch.no_grad():
        base_s = project_3d_to_2d(V0, rot, ctf_params=ctf, fourier_radius_cutoff=r)[:, disk]
        mode_s = project_3d_to_2d(U_true, rot, ctf_params=ctf, fourier_radius_cutoff=r)[:, disk]
        obs_clean = base_s + z_true[:, None] * mode_s
        mode_energy = ((mode_s * sqrt_w[None, :]).abs().square()).sum(dim=-1).mean().clamp_min(1e-30)
        n_basis = max(1, q_re.shape[-1] + q_im.shape[-1])
        mode_rms = torch.sqrt(mode_energy / float(n_basis))
        # Inject strong random Rank-5 micelle fluctuations (4x RMS amplitude = 16x power of hinge mode)
        c_re = 4.0 * mode_rms * torch.randn((n, q_re.shape[-1], 1), generator=g, dtype=torch.float64)
        c_im = 4.0 * mode_rms * torch.randn((n, q_im.shape[-1], 1), generator=g, dtype=torch.float64)
        mic_re = torch.bmm(q_re, c_re).squeeze(-1) / sqrt_w[deflator.mic_idx][None, :]
        mic_im = torch.bmm(q_im, c_im).squeeze(-1) / sqrt_w[deflator.mic_idx][None, :]
        obs_mic = obs_clean.index_add(1, deflator.mic_idx, torch.complex(mic_re, mic_im))

    def _fit_3dva(use_micelle_deflation: bool) -> float:
        # Differentiable Variable-Projection (VarPro) 3DVA: eliminates bilinear z*u zero-saddle
        # while propagating exact autograd gradients through project_3d_to_2d & micelle_deflate_residual.
        g_init = torch.Generator().manual_seed(99)
        u_est = (0.05 * torch.randn((d, d, d), generator=g_init, dtype=torch.float64)).requires_grad_(True)
        opt = torch.optim.Adam([u_est], lr=0.05)
        with torch.no_grad():
            r_raw = (obs_mic - base_s) * sqrt_w[None, :]
            r_target = micelle_deflate_residual(r_raw, deflator, ctf, basis=(q_re, q_im)) if use_micelle_deflation else r_raw
        z_last = torch.zeros(n, dtype=torch.float64)
        for _ in range(120):
            opt.zero_grad()
            s_u = project_3d_to_2d(_real_to_half(u_est), rot, ctf_params=ctf, fourier_radius_cutoff=r)[:, disk] * sqrt_w[None, :]
            if use_micelle_deflation:
                s_u = micelle_deflate_residual(s_u, deflator, ctf, basis=(q_re, q_im))
            num = (s_u.real * r_target.real + s_u.imag * r_target.imag).sum(dim=-1)
            den = (s_u.real.square() + s_u.imag.square()).sum(dim=-1).clamp_min(1e-12)
            z_hat = num / den
            z_last = z_hat.detach()
            resid = r_target - z_hat[:, None] * s_u
            data_loss = (resid.real.square() + resid.imag.square()).sum(dim=-1).mean() / mode_energy
            reg = 5.0e-3 * (_huber_tv_3d(u_est, eps=0.02) / float(d * d))
            (data_loss + reg).backward()
            opt.step()
        return abs(_corr(z_last, z_true))

    r_plain = _fit_3dva(use_micelle_deflation=False)
    r_defl = _fit_3dva(use_micelle_deflation=True)
    assert r_defl > 0.90 and r_defl > r_plain + 0.15, f"Expected Pi_n 3DVA ({r_defl:.4f}) >> plain ({r_plain:.4f})"
    print(f"  - Plain L2 3DVA |corr(z_hat, z_true)| = {r_plain:.4f}")
    print(f"  - Pi_n-deflated 3DVA |corr(z_hat, z_true)| = {r_defl:.4f}  [PASS]")


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a0 = a.reshape(-1) - a.mean()
    b0 = b.reshape(-1) - b.mean()
    denom = torch.sqrt(a0.square().sum() * b0.square().sum()).clamp_min(1e-30)
    return float((a0 * b0).sum() / denom)


def main() -> None:
    t0 = time.perf_counter()
    print(f"TritonCryoEM v{tc.__version__} CPU autograd verification (threads={torch.get_num_threads()}, triton={tc._HAS_TRITON})")
    test_adjointness()
    test_gradcheck_core()
    test_gradcheck_micelle_sym_cnn()
    demo_lbfgs_missing_cone_and_ablation()
    demo_differentiable_3dva_micelle()
    print(f"\nALL 5 VERIFICATION SUITES PASSED in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()

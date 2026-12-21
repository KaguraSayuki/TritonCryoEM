"""GPU (AMD ROCm & NVIDIA CUDA) verification and benchmark suite for ``triton_cryoem.autograd``.

Verifies:
1. Bit-level / FP32-precision parity between Triton GPU kernels (``triton_project_v2``,
   ``triton_mstep_backproject_v2``, and Op-8 FP64 ``global_mstep``) and FP64 references.
2. Exact discrete real-inner-product adjointness on GPU for linear, cubic (Catmull-Rom),
   and Op-8 FP64 accumulation.
3. GPU ``torch.autograd.gradcheck`` (complex128) and FP32 Triton finite-difference
   directional derivative verification (volume, shifts, CTF, micelle Pi_n, cubic symmetry).
4. Scaled GPU Demo A: Missing-cone (45 deg) L-BFGS + Huber-TV + kx=0 boundary-bug ablation
   with wall-clock timing & peak VRAM telemetry.
5. Scaled GPU Demo B: Differentiable 3DVA + Rank-5 Micelle Deflation Pi_n with wall-clock
   timing & peak VRAM telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.autograd import gradcheck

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


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _random_so3(n: int, device: torch.device, *, seed: int = 0, dtype: torch.dtype = torch.float32, max_tilt_deg: float = 0.0) -> torch.Tensor:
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
    return torch.stack(mats, dim=0).to(device=device, dtype=dtype).contiguous()


def _sample_ctf(n: int, device: torch.device, apix: float = 1.5, *, seed: int = 1, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    du = 10000.0 + 4000.0 * torch.rand(n, generator=g, dtype=torch.float64)
    dv = du + 800.0 * (torch.rand(n, generator=g, dtype=torch.float64) - 0.5)
    ang = math.pi * torch.rand(n, generator=g, dtype=torch.float64)
    lam = torch.full((n,), 0.019687, dtype=torch.float64)
    cs = torch.full((n,), 2.0e7, dtype=torch.float64)
    amp = torch.full((n,), 0.10, dtype=torch.float64)
    px = torch.full((n,), apix, dtype=torch.float64)
    bf = 5.0 + 20.0 * torch.rand(n, generator=g, dtype=torch.float64)
    ph = 0.2 * torch.rand(n, generator=g, dtype=torch.float64)
    return torch.stack((du, dv, ang, lam, cs, amp, px, bf, ph), dim=-1).to(device=device, dtype=dtype).contiguous()


def _real_to_half(v: torch.Tensor) -> torch.Tensor:
    return torch.fft.rfftn(torch.fft.fftshift(v, dim=(-3, -2, -1)), dim=(-3, -2, -1))


def _chiral_phantom(d: int, device: torch.device, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    ax = torch.linspace(-1.0, 1.0, d, device=device, dtype=dtype)
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    blobs = [
        (0.0, 0.0, 0.0, 0.22, 1.0),
        (0.32, 0.10, -0.12, 0.16, 0.85),
        (-0.26, 0.24, 0.18, 0.15, 0.75),
        (0.10, -0.30, 0.26, 0.14, 0.65),
    ]
    vol = torch.zeros((d, d, d), device=device, dtype=dtype)
    for cx, cy, cz, sig, amp in blobs:
        r2 = (xx - cx).square() + (yy - cy).square() + (zz - cz).square()
        vol = vol + amp * torch.exp(-0.5 * r2 / (sig * sig))
    return vol


def _huber_tv_3d(v: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    dx = v[1:, :, :] - v[:-1, :, :]
    dy = v[:, 1:, :] - v[:, :-1, :]
    dz = v[:, :, 1:] - v[:, :, :-1]
    return (
        torch.sqrt(dx.square() + eps * eps).sum()
        + torch.sqrt(dy.square() + eps * eps).sum()
        + torch.sqrt(dz.square() + eps * eps).sum()
    )


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a0 = a.reshape(-1).double() - a.double().mean()
    b0 = b.reshape(-1).double() - b.double().mean()
    denom = torch.sqrt(a0.square().sum() * b0.square().sum()).clamp_min(1e-30)
    return float((a0 * b0).sum() / denom)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.to(torch.complex128) - b.to(torch.complex128)) if a.is_complex() else (a.double() - b.double())
    ref = b.to(torch.complex128) if b.is_complex() else b.double()
    return float(diff.abs().square().sum().sqrt() / ref.abs().square().sum().sqrt().clamp_min(1e-30))


def test_gpu_parity_and_adjoint(device: torch.device) -> dict:
    print("[1/5] GPU Triton vs FP64 reference parity & adjointness (linear, cubic, Op-8 FP64)...")
    d, n = 32, 32
    g = torch.Generator().manual_seed(101)
    v_real = torch.randn((d, d, d), generator=g, dtype=torch.float64)
    y_real = torch.randn((n, d, d), generator=g, dtype=torch.float64)
    V64 = _real_to_half(v_real).to(device)
    Y64 = torch.fft.rfft2(torch.fft.fftshift(y_real, dim=(-2, -1)), dim=(-2, -1)).to(device)
    rot64 = _random_so3(n, device, seed=102, dtype=torch.float64)
    shifts64 = (2.5 * torch.randn((n, 2), generator=g, dtype=torch.float64)).to(device)
    ctf64 = _sample_ctf(n, device, apix=1.5, seed=103, dtype=torch.float64)

    V32, Y32 = V64.to(torch.complex64).contiguous(), Y64.to(torch.complex64).contiguous()
    rot32, shifts32, ctf32 = rot64.float().contiguous(), shifts64.float().contiguous(), ctf64.float().contiguous()

    report = {}
    for label, interp, acc_dtype in (
        ("linear_fp32_csr", "linear", torch.float32),
        ("linear_op8_fp64", "linear", torch.float64),
        ("cubic_catmull_rom", "cubic", torch.float32),
    ):
        r = d // 2 - (2 if interp == "cubic" else 1)
        # Pure Triton projector/backprojector parity without CTF (SPEC §9.1 < 1e-5)
        S_pure_gpu = project_3d_to_2d(
            V32, rot32, shifts=shifts32, fourier_radius_cutoff=r, interpolation=interp, acc_dtype=acc_dtype,
        )
        S_pure_ref = project_3d_to_2d(
            V64, rot64, shifts=shifts64, fourier_radius_cutoff=r, interpolation=interp,
        )
        pure_fwd_e2 = _rel_l2(S_pure_gpu, S_pure_ref)

        # Forward parity with astigmatic CTF + shifts
        S_gpu = project_3d_to_2d(
            V32, rot32, shifts=shifts32, ctf_params=ctf32,
            fourier_radius_cutoff=r, interpolation=interp, acc_dtype=acc_dtype,
        )
        S_ref = project_3d_to_2d(
            V64, rot64, shifts=shifts64, ctf_params=ctf64,
            fourier_radius_cutoff=r, interpolation=interp,
        )
        fwd_e2 = _rel_l2(S_gpu, S_ref)

        # Backward / backproject parity + return_weights parity
        G_gpu, W_gpu = backproject_2d_to_3d(
            Y32, rot32, shifts=shifts32, ctf_params=ctf32,
            fourier_radius_cutoff=r, interpolation=interp, acc_dtype=acc_dtype, return_weights=True,
        )
        G_ref, W_ref = backproject_2d_to_3d(
            Y64, rot64, shifts=shifts64, ctf_params=ctf64,
            fourier_radius_cutoff=r, interpolation=interp, return_weights=True,
        )
        bwd_e2 = _rel_l2(G_gpu, G_ref)
        den_e2 = _rel_l2(W_gpu, W_ref)

        # Direct paired adjoint check on GPU
        G_self = backproject_2d_to_3d(
            S_gpu, rot32, shifts=shifts32, ctf_params=ctf32,
            fourier_radius_cutoff=r, interpolation=interp, acc_dtype=acc_dtype,
        )
        a = parseval_real_inner_2d(S_gpu.to(torch.complex128), S_gpu.to(torch.complex128)).item()
        b = parseval_real_inner_3d(V32.to(torch.complex128), G_self.to(torch.complex128)).item()
        eps_pair = abs(a - b) / max(abs(a), abs(b))

        # Autograd directional derivative check on FP32 Triton backward path
        v_var = v_real.to(device=device, dtype=torch.float32).requires_grad_(True)
        S_var = project_3d_to_2d(
            _real_to_half(v_var), rot32, shifts=shifts32, ctf_params=ctf32,
            fourier_radius_cutoff=r, interpolation=interp, acc_dtype=acc_dtype,
        )
        loss_var = parseval_real_inner_2d(S_var, Y32)
        loss_var.backward()
        g_auto = v_var.grad.detach()
        v_ref = v_real.to(device=device, dtype=torch.float64).requires_grad_(True)
        S_vref = project_3d_to_2d(
            _real_to_half(v_ref), rot64, shifts=shifts64, ctf_params=ctf64,
            fourier_radius_cutoff=r, interpolation=interp,
        )
        parseval_real_inner_2d(S_vref, Y64).backward()
        grad_e2 = _rel_l2(g_auto, v_ref.grad.detach())

        assert pure_fwd_e2 < 1e-5, f"{label} pure_fwd_e2={pure_fwd_e2}"
        assert fwd_e2 < 2.5e-5, f"{label} fwd_e2={fwd_e2}"
        assert bwd_e2 < 2.5e-5, f"{label} bwd_e2={bwd_e2}"
        assert den_e2 < 2.5e-5, f"{label} den_e2={den_e2}"
        assert eps_pair < 1e-6, f"{label} eps_pair={eps_pair}"
        assert grad_e2 < 2.5e-5, f"{label} grad_e2={grad_e2}"
        report[label] = {
            "pure_fwd_e2": pure_fwd_e2,
            "fwd_e2": fwd_e2,
            "bwd_e2": bwd_e2,
            "den_e2": den_e2,
            "eps_pair": eps_pair,
            "grad_e2": grad_e2,
        }
        print(
            f"  - {label:18s}: pure={pure_fwd_e2:.2e}, fwd={fwd_e2:.2e}, bwd={bwd_e2:.2e}, "
            f"den={den_e2:.2e}, eps_pair={eps_pair:.2e}, grad={grad_e2:.2e}  [PASS]"
        )
    return report


def test_gpu_gradchecks(device: torch.device) -> None:
    print("[2/5] GPU torch.autograd.gradcheck (complex128) on core, micelle Pi_n, symmetry O/D2, ShiftProposalCNN...")
    g = torch.Generator().manual_seed(201)
    d, n = 8, 3
    rot = _random_so3(n, device, seed=202, dtype=torch.float64)
    v_real = torch.randn((d, d, d), generator=g, dtype=torch.float64).to(device).requires_grad_(True)
    shifts = (0.7 * torch.randn((n, 2), generator=g, dtype=torch.float64)).to(device).requires_grad_(True)
    ctf = _sample_ctf(n, device, apix=1.5, seed=203, dtype=torch.float64).requires_grad_(True)
    Y_free = (
        torch.randn((n, d, d // 2 + 1), generator=g, dtype=torch.float64)
        + 1j * torch.randn((n, d, d // 2 + 1), generator=g, dtype=torch.float64)
    ).to(device).requires_grad_(True)
    signed_w = torch.tensor([-1.15, 0.45, 0.80], device=device, dtype=torch.float64, requires_grad=True)

    for interp in ("linear", "cubic"):
        r = d // 2 - (2 if interp == "cubic" else 1)
        assert gradcheck(
            lambda v, s, c: project_3d_to_2d(_real_to_half(v), rot, shifts=s, ctf_params=c, fourier_radius_cutoff=r, interpolation=interp),
            (v_real, shifts, ctf),
            eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True, nondet_tol=1e-12,
        )
        assert gradcheck(
            lambda Y, w, s, c: backproject_2d_to_3d(
                Y, rot, particle_weights=w, shifts=s, ctf_params=c, fourier_radius_cutoff=r, interpolation=interp
            ),
            (Y_free, signed_w, shifts, ctf),
            eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True, nondet_tol=1e-12,
        )

    # Symmetry D2 & O on GPU (O swaps x<->y<->z, stressing m_3 boundary conversion)
    V_sym = (
        torch.randn((d, d, d // 2 + 1), generator=g, dtype=torch.float64)
        + 1j * torch.randn((d, d, d // 2 + 1), generator=g, dtype=torch.float64)
    ).to(device).requires_grad_(True)
    for sym_name in ("D2", "O"):
        G = build_point_group(sym_name, device=device, dtype=torch.float64)
        assert gradcheck(lambda V: symmetrize_cubic(V, G), (V_sym,), eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True, nondet_tol=1e-12)
        U = hermitian_project_3d(V_sym.detach())
        W = hermitian_project_3d(torch.randn_like(V_sym.detach()))
        assert abs(
            parseval_real_inner_3d(symmetrize_cubic(U, G), W).item()
            - parseval_real_inner_3d(U, symmetrize_cubic(W, G)).item()
        ) < 1e-13

    # Micelle Pi_n idempotence + gradcheck on GPU
    dm = 16
    ky = (torch.fft.fftfreq(dm, device=device) * dm).round().to(torch.long)
    kx = torch.arange(dm // 2 + 1, device=device, dtype=torch.long)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    disk = (xx * xx + yy * yy <= 36) & ((xx > 0) | (yy >= 0))
    kx_al, ky_al = xx[disk].contiguous(), yy[disk].contiguous()
    w_al = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float64)
    deflator = AnnularMicelleDeflator(
        torch.zeros((dm, dm, dm // 2 + 1), device=device, dtype=torch.complex64),
        kx_al, ky_al, w_al.float(), d0=dm, fov=dm * 4.0, band_A=(16.0, 50.0),
    )
    ctf_m = _sample_ctf(3, device, apix=4.0, seed=204, dtype=torch.float64)
    q_re, q_im, _ = build_micelle_basis(deflator, ctf_m, dtype=torch.float64)
    z = (
        torch.randn((3, kx_al.numel()), generator=g, dtype=torch.float64)
        + 1j * torch.randn((3, kx_al.numel()), generator=g, dtype=torch.float64)
    ).to(device).requires_grad_(True)
    z1 = micelle_deflate_residual(z, deflator, ctf_m, basis=(q_re, q_im))
    z2 = micelle_deflate_residual(z1, deflator, ctf_m, basis=(q_re, q_im))
    assert (z2 - z1).abs().max().item() < 1e-13
    assert gradcheck(
        lambda pred: micelle_deflated_loss(
            pred, torch.zeros_like(pred), w_al.sqrt(), deflator, ctf_m, basis=(q_re, q_im), reduction="sum"
        ),
        (z,),
        eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True, nondet_tol=1e-12,
    )

    # Op-2 ShiftProposalCNN gradcheck on GPU
    cnn = ShiftProposalCNN().to(device=device, dtype=torch.float64)
    coords_cnn = torch.stack((kx_al[1:17], ky_al[1:17]), dim=-1).double()
    y_cnn = (
        torch.randn((2, 16), generator=g, dtype=torch.float64)
        + 1j * torch.randn((2, 16), generator=g, dtype=torch.float64)
    ).to(device)
    ctf_cnn = torch.ones((2, 16), device=device, dtype=torch.float64)
    target_cnn = torch.ones((16,), device=device, dtype=torch.float64)
    prec_cnn = torch.ones((2, 16), device=device, dtype=torch.float64)

    def _cnn_eval(rad, rd):
        net = ShiftProposalCNN().to(device=device, dtype=torch.float64)
        net._parameters["radial"] = rad
        net._parameters["readout"] = rd
        return net(y_cnn, ctf_cnn, coords_cnn, target_cnn, prec_cnn, side=16)

    assert gradcheck(
        _cnn_eval,
        (cnn.radial.detach().clone().requires_grad_(True), cnn.readout.detach().clone().requires_grad_(True)),
        eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True, nondet_tol=1e-12,
    )
    print("  - All GPU gradchecks passed (core, D2/O, micelle Pi_n, ShiftProposalCNN)  [PASS]")


def benchmark_throughput_and_vram(
    device: torch.device, d: int, n: int, *, warmup: int = 3, iters: int = 12, rounds: int = 2
) -> dict:
    print(f"[3/5] GPU autograd forward+backward throughput & VRAM (D={d}, N={n}, warmup={warmup}, rounds={rounds}x{iters})...")
    r = d // 2 - 1
    rot = _random_so3(n, device, seed=301, dtype=torch.float32)
    shifts = torch.zeros((n, 2), device=device, dtype=torch.float32)
    v = _chiral_phantom(d, device, dtype=torch.float32).requires_grad_(True)
    y_target = torch.randn((n, d, d // 2 + 1), device=device, dtype=torch.complex64)
    m2 = parseval_multiplicity(d, device=device, dtype=torch.float32)

    out = {}
    for label, interp, acc_dtype in (
        ("linear_csr_fp32", "linear", torch.float32),
        ("linear_op8_fp64", "linear", torch.float64),
        ("cubic_catmull_rom", "cubic", torch.float32),
    ):
        rc = d // 2 - 2 if interp == "cubic" else r

        def _step():
            if v.grad is not None:
                v.grad = None
            s = project_3d_to_2d(
                _real_to_half(v), rot, shifts=shifts, fourier_radius_cutoff=rc, interpolation=interp, acc_dtype=acc_dtype
            )
            ((m2 * (s - y_target).abs().square()).sum()).backward()

        stats = tc.benchmark_operator_steady_state(
            _step, device=device, warmup=warmup, iters=iters, rounds=rounds
        )
        out[label] = stats
        print(
            f"  - {label:18s}: cold={stats['cold_first_call_ms']:7.1f} ms | "
            f"steady median={stats['steady_median_ms']:7.2f} ms (rounds={stats['round_medians_ms']}, "
            f"drift={stats['round_drift_pct']:.2f}%) | peak VRAM={stats['peak_alloc_mib']:6.1f} MiB"
        )
    return out


def demo_gpu_missing_cone_lbfgs(device: torch.device, d: int, n: int) -> dict:
    print(f"[4/5] GPU Demo A: Preferred-orientation missing-cone (tilt<=25 deg) L-BFGS + Huber-TV & kx=0 ablation (D={d}, N={n})...")
    r = d // 2 - 1
    v_true = _chiral_phantom(d, device, dtype=torch.float32)
    V_true = _real_to_half(v_true)
    rot = _random_so3(n, device, seed=401, dtype=torch.float32, max_tilt_deg=25.0)
    ctf = _sample_ctf(n, device, apix=2.0, seed=402, dtype=torch.float32)
    g = torch.Generator().manual_seed(403)
    m2 = parseval_multiplicity(d, device=device, dtype=torch.float32)
    ky_vals = (torch.fft.fftfreq(d, device=device) * d).round().to(torch.long)
    kx_vals = torch.arange(d // 2 + 1, device=device, dtype=torch.long)
    yy_f, xx_f = torch.meshgrid(ky_vals, kx_vals, indexing="ij")
    disk_full = (xx_f * xx_f + yy_f * yy_f) <= r * r
    with torch.no_grad():
        clean = project_3d_to_2d(V_true, rot, ctf_params=ctf, fourier_radius_cutoff=r)
        raw_noise = hermitian_project_2d(
            torch.randn(clean.shape, generator=g, dtype=torch.float32).to(device)
            + 1j * torch.randn(clean.shape, generator=g, dtype=torch.float32).to(device)
        ) * disk_full[None, :, :]
        clean_norm = torch.sqrt((m2 * (clean.real.square() + clean.imag.square())).sum()).clamp_min(1e-30)
        noise_norm = torch.sqrt((m2 * (raw_noise.real.square() + raw_noise.imag.square())).sum()).clamp_min(1e-30)
        obs = clean + (0.12 * clean_norm / noise_norm) * raw_noise
        obs_energy = (m2 * (obs.real.square() + obs.imag.square())).sum().clamp_min(1e-30)
        g_num, g_den = backproject_2d_to_3d(
            obs, rot, ctf_params=ctf, fourier_radius_cutoff=r, acc_dtype=torch.float64, return_weights=True
        )
        v_wiener = tc.wiener_reconstruct_3d(g_num, g_den, regularization=0.5)
        cc_wiener = _corr(v_wiener, v_true)

    def _run(acc_dtype: torch.dtype, break_kx0: bool) -> dict:
        # Warm up kernels before timing the L-BFGS optimization loop cleanly.
        v = v_wiener.detach().clone().requires_grad_(True)
        opt = torch.optim.LBFGS([v], lr=1.0, max_iter=45, line_search_fn="strong_wolfe")
        losses = []
        _sync()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        def closure():
            opt.zero_grad()
            pred = project_3d_to_2d(
                _real_to_half(v), rot, ctf_params=ctf, fourier_radius_cutoff=r, acc_dtype=acc_dtype
            )
            diff = pred - obs
            data_loss = 0.5 * (m2 * (diff.real.square() + diff.imag.square())).sum() / obs_energy
            reg_loss = 1.0e-3 * (_huber_tv_3d(v, eps=0.02) / float(d * d)) + 5.0 * torch.clamp(-v, min=0.0).square().mean()
            loss = data_loss + reg_loss
            loss.backward()
            if break_kx0:
                with torch.no_grad():
                    gf = _real_to_half(v.grad)
                    gf[:, :, 0] *= 0.5
                    v.grad.copy_(torch.fft.ifftshift(torch.fft.irfftn(gf, s=(d, d, d))))
            losses.append(float(loss.item()))
            return loss

        opt.step(closure)
        _sync()
        return {
            "cc": round(_corr(v.detach(), v_true), 4),
            "final_loss": losses[-1],
            "evals": len(losses),
            "wall_s": round(time.perf_counter() - t0, 3),
            "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        }

    # Warm up L-BFGS kernel path once so wall-clock timings exclude JIT compile.
    _w = v_wiener.detach().clone().requires_grad_(True)
    ((m2 * (project_3d_to_2d(_real_to_half(_w), rot, ctf_params=ctf, fourier_radius_cutoff=r) - obs).abs().square()).sum()).backward()
    _sync()

    res_fp32 = _run(torch.float32, break_kx0=False)
    res_fp64 = _run(torch.float64, break_kx0=False)
    res_broken = _run(torch.float64, break_kx0=True)
    print(f"  - Wiener baseline CC = {cc_wiener:.4f}")
    print(f"  - Exact CSR FP32 L-BFGS+TV:  {res_fp32}")
    print(f"  - Exact Op-8 FP64 L-BFGS+TV: {res_fp64}")
    print(f"  - Broken kx=0 ablation:      {res_broken}")
    assert res_fp32["cc"] > cc_wiener, f"CSR FP32 CC ({res_fp32['cc']}) <= Wiener ({cc_wiener:.4f})"
    assert res_fp64["cc"] > cc_wiener, f"Op-8 FP64 CC ({res_fp64['cc']}) <= Wiener ({cc_wiener:.4f})"
    assert res_fp64["final_loss"] < res_broken["final_loss"], (
        f"Exact Op-8 loss ({res_fp64['final_loss']:.4e}) should beat broken kx=0 ({res_broken['final_loss']:.4e})"
    )
    return {"wiener_cc": round(cc_wiener, 4), "csr_fp32": res_fp32, "op8_fp64": res_fp64, "broken_kx0": res_broken}


def demo_gpu_3dva_micelle(device: torch.device, d: int, n: int) -> dict:
    print(f"[5/5] GPU Demo B: Differentiable 3DVA + Rank-5 Micelle Deflation Pi_n (D={d}, N={n})...")
    fov = min(d * 4.0, max(96.0, d * 1.5))
    apix = fov / float(d)
    r = d // 2 - 2
    v0 = _chiral_phantom(d, device, dtype=torch.float32)
    ax = torch.linspace(-1.0, 1.0, d, device=device, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    u_true = (
        0.85 * torch.exp(-0.5 * ((xx - 0.38).square() + (yy - 0.16).square() + (zz + 0.10).square()) / (0.11 ** 2))
        - 0.85 * torch.exp(-0.5 * ((xx - 0.22).square() + (yy - 0.04).square() + (zz + 0.16).square()) / (0.11 ** 2))
    )
    V0, U_true = _real_to_half(v0), _real_to_half(u_true)
    g = torch.Generator().manual_seed(501)
    z_true = torch.linspace(-1.0, 1.0, n, device=device, dtype=torch.float32)
    rot = _random_so3(n, device, seed=502, dtype=torch.float32)
    ctf = _sample_ctf(n, device, apix=apix, seed=503, dtype=torch.float32)

    ky_vals = (torch.fft.fftfreq(d, device=device) * d).round().to(torch.long)
    kx_vals = torch.arange(d // 2 + 1, device=device, dtype=torch.long)
    yy_f, xx_f = torch.meshgrid(ky_vals, kx_vals, indexing="ij")
    disk = (xx_f * xx_f + yy_f * yy_f <= r * r) & ((xx_f > 0) | (yy_f >= 0))
    kx_al, ky_al = xx_f[disk].contiguous(), yy_f[disk].contiguous()
    w_al = torch.where((kx_al == 0) & (ky_al == 0), 0.0, 2.0).to(torch.float32)
    sqrt_w = w_al.sqrt()
    deflator = AnnularMicelleDeflator(V0, kx_al, ky_al, w_al, d0=d, fov=fov, band_A=(16.0, 50.0))
    q_re, q_im, _ = build_micelle_basis(deflator, ctf, dtype=torch.float32)

    with torch.no_grad():
        base_s = project_3d_to_2d(V0, rot, ctf_params=ctf, fourier_radius_cutoff=r)[:, disk]
        mode_s = project_3d_to_2d(U_true, rot, ctf_params=ctf, fourier_radius_cutoff=r)[:, disk]
        obs_clean = base_s + z_true[:, None] * mode_s
        mode_energy = ((mode_s * sqrt_w[None, :]).abs().square()).sum(dim=-1).mean().clamp_min(1e-30)
        n_basis = max(1, q_re.shape[-1] + q_im.shape[-1])
        mode_rms = torch.sqrt(mode_energy / float(n_basis))
        c_re = 4.0 * mode_rms * torch.randn((n, q_re.shape[-1], 1), generator=g, dtype=torch.float32).to(device)
        c_im = 4.0 * mode_rms * torch.randn((n, q_im.shape[-1], 1), generator=g, dtype=torch.float32).to(device)
        mic_re = torch.bmm(q_re, c_re).squeeze(-1) / sqrt_w[deflator.mic_idx][None, :]
        mic_im = torch.bmm(q_im, c_im).squeeze(-1) / sqrt_w[deflator.mic_idx][None, :]
        obs_mic = obs_clean.index_add(1, deflator.mic_idx, torch.complex(mic_re, mic_im))

    def _fit(use_deflation: bool) -> dict:
        # Differentiable Variable-Projection (VarPro) 3DVA through project_3d_to_2d & micelle_deflate_residual.
        gi = torch.Generator().manual_seed(599)
        u_est = (0.05 * torch.randn((d, d, d), generator=gi, dtype=torch.float32)).to(device).requires_grad_(True)
        opt = torch.optim.Adam([u_est], lr=0.05)
        with torch.no_grad():
            r_raw = (obs_mic - base_s) * sqrt_w[None, :]
            r_target = micelle_deflate_residual(r_raw, deflator, ctf, basis=(q_re, q_im)) if use_deflation else r_raw
        z_last = torch.zeros(n, device=device, dtype=torch.float32)
        _sync()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(120):
            opt.zero_grad()
            s_u = project_3d_to_2d(_real_to_half(u_est), rot, ctf_params=ctf, fourier_radius_cutoff=r)[:, disk] * sqrt_w[None, :]
            if use_deflation:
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
        _sync()
        return {
            "z_corr": round(abs(_corr(z_last, z_true)), 4),
            "mode_cc": round(abs(_corr(u_est.detach(), u_true)), 4),
            "wall_s": round(time.perf_counter() - t0, 3),
            "peak_alloc_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        }

    plain = _fit(use_deflation=False)
    defl = _fit(use_deflation=True)
    print(f"  - Plain L2 3DVA:          {plain}")
    print(f"  - Pi_n-deflated 3DVA:     {defl}")
    assert defl["z_corr"] > 0.85 and defl["z_corr"] > plain["z_corr"] + 0.10, (
        f"Expected Pi_n-deflated 3DVA ({defl['z_corr']}) to strongly beat plain ({plain['z_corr']})"
    )
    return {"plain": plain, "micelle_deflated": defl}


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU verification & benchmark for triton_cryoem.autograd")
    parser.add_argument("--box-size", type=int, default=64, help="Even box size D for GPU demos & timing")
    parser.add_argument("--n-particles", type=int, default=256, help="Particle count N for GPU demos & timing")
    parser.add_argument("--warmup", type=int, default=3, help="Steady-state warmup iterations before timing")
    parser.add_argument("--iters", type=int, default=12, help="Timed steady-state GPU event iterations per round")
    parser.add_argument("--rounds", type=int, default=2, help="Independent steady-state timing rounds")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA/ROCm GPU detected. Run benchmarks/scripts/verify_autograd_cpu.py on CPU.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    backend = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    print(f"TritonCryoEM v{tc.__version__} GPU autograd suite on {gpu_name} ({backend}, triton={tc._HAS_TRITON})")

    t0 = time.perf_counter()
    results = {
        "device": gpu_name,
        "backend": backend,
        "box_size": args.box_size,
        "n_particles": args.n_particles,
        "parity_and_adjoint": test_gpu_parity_and_adjoint(device),
    }
    test_gpu_gradchecks(device)
    results["throughput"] = benchmark_throughput_and_vram(
        device, args.box_size, args.n_particles, warmup=args.warmup, iters=args.iters, rounds=args.rounds
    )
    results["demo_missing_cone"] = demo_gpu_missing_cone_lbfgs(device, args.box_size, args.n_particles)
    results["demo_3dva_micelle"] = demo_gpu_3dva_micelle(device, args.box_size, args.n_particles)
    results["total_wall_s"] = round(time.perf_counter() - t0, 2)
    print(f"\nALL 5 GPU VERIFICATION SUITES PASSED in {results['total_wall_s']:.2f}s.")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.out}")


if __name__ == "__main__":
    main()

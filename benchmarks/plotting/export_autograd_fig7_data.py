"""Export exact D=128 GPU Demo A & Demo B slices and curves for Manuscript Figure 7.

Replicates the exact seeds, operators, and hyper-parameters of
``benchmarks/scripts/verify_autograd_gpu.py`` (D=128, N=512) so every plotted
orthogonal slice, L-BFGS trajectory, and 3DVA scatter matches the archived
``autograd_gpu_rtx4090_d128_{cold,warm}.json`` reports identically.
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

import numpy as np
import torch

import triton_cryoem as tc
from triton_cryoem.autograd import (
    backproject_2d_to_3d,
    build_micelle_basis,
    hermitian_project_2d,
    micelle_deflate_residual,
    parseval_multiplicity,
    project_3d_to_2d,
)
from triton_cryoem.micelle import AnnularMicelleDeflator

# Import exact helpers from verify_autograd_gpu so seeds & phantoms match 1:1
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
import verify_autograd_gpu as vag


def run_demo_a_export(device: torch.device, d: int = 128, n: int = 512) -> dict:
    r = d // 2 - 1
    v_true = vag._chiral_phantom(d, device, dtype=torch.float32)
    V_true = vag._real_to_half(v_true)
    rot = vag._random_so3(n, device, seed=401, dtype=torch.float32, max_tilt_deg=25.0)
    ctf = vag._sample_ctf(n, device, apix=2.0, seed=402, dtype=torch.float32)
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
        cc_wiener = vag._corr(v_wiener, v_true)

    def _run(acc_dtype: torch.dtype, break_kx0: bool):
        v = v_wiener.detach().clone().requires_grad_(True)
        opt = torch.optim.LBFGS([v], lr=1.0, max_iter=45, line_search_fn="strong_wolfe")
        losses = []
        ccs = []

        def closure():
            opt.zero_grad()
            pred = project_3d_to_2d(
                vag._real_to_half(v), rot, ctf_params=ctf, fourier_radius_cutoff=r, acc_dtype=acc_dtype
            )
            diff = pred - obs
            data_loss = 0.5 * (m2 * (diff.real.square() + diff.imag.square())).sum() / obs_energy
            reg_loss = 1.0e-3 * (vag._huber_tv_3d(v, eps=0.02) / float(d * d)) + 5.0 * torch.clamp(-v, min=0.0).square().mean()
            loss = data_loss + reg_loss
            loss.backward()
            if break_kx0:
                with torch.no_grad():
                    gf = vag._real_to_half(v.grad)
                    gf[:, :, 0] *= 0.5
                    v.grad.copy_(torch.fft.ifftshift(torch.fft.irfftn(gf, s=(d, d, d))))
            losses.append(float(loss.item()))
            with torch.no_grad():
                ccs.append(round(vag._corr(v.detach(), v_true), 5))
            return loss

        opt.step(closure)
        torch.cuda.synchronize()
        return v.detach(), losses, ccs, round(vag._corr(v.detach(), v_true), 4)

    v_fp32, loss_fp32, cc_fp32_hist, cc_fp32 = _run(torch.float32, False)
    v_fp64, loss_fp64, cc_fp64_hist, cc_fp64 = _run(torch.float64, False)
    v_broken, loss_broken, cc_broken_hist, cc_broken = _run(torch.float64, True)

    # Central XZ slice (at y = d // 2): v has shape [Z, Y, X], so v[:, d//2, :] is (Z, X)
    # Also compute projection along Y (mean across slab around center) for crisp visualization
    yc = d // 2
    return {
        "cc": {"wiener": round(cc_wiener, 4), "csr_fp32": cc_fp32, "op8_fp64": cc_fp64, "broken_kx0": cc_broken},
        "losses": {"csr_fp32": loss_fp32, "op8_fp64": loss_fp64, "broken_kx0": loss_broken},
        "cc_hist": {"csr_fp32": cc_fp32_hist, "op8_fp64": cc_fp64_hist, "broken_kx0": cc_broken_hist},
        "slices_xz": {
            "gt": v_true[:, yc, :].cpu().numpy(),
            "wiener": v_wiener[:, yc, :].cpu().numpy(),
            "exact_op8": v_fp64[:, yc, :].cpu().numpy(),
            "broken_kx0": v_broken[:, yc, :].cpu().numpy(),
        },
        "z_profile_center": {
            "gt": v_true[:, yc, d // 2].cpu().numpy(),
            "wiener": v_wiener[:, yc, d // 2].cpu().numpy(),
            "exact_op8": v_fp64[:, yc, d // 2].cpu().numpy(),
            "broken_kx0": v_broken[:, yc, d // 2].cpu().numpy(),
        },
    }


def run_demo_b_export(device: torch.device, d: int = 128, n: int = 512) -> dict:
    fov = min(d * 4.0, max(96.0, d * 1.5))
    apix = fov / float(d)
    r = d // 2 - 2
    v0 = vag._chiral_phantom(d, device, dtype=torch.float32)
    ax = torch.linspace(-1.0, 1.0, d, device=device, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    u_true = (
        0.85 * torch.exp(-0.5 * ((xx - 0.38).square() + (yy - 0.16).square() + (zz + 0.10).square()) / (0.11 ** 2))
        - 0.85 * torch.exp(-0.5 * ((xx - 0.22).square() + (yy - 0.04).square() + (zz + 0.16).square()) / (0.11 ** 2))
    )
    V0, U_true = vag._real_to_half(v0), vag._real_to_half(u_true)
    g = torch.Generator().manual_seed(501)
    z_true = torch.linspace(-1.0, 1.0, n, device=device, dtype=torch.float32)
    rot = vag._random_so3(n, device, seed=502, dtype=torch.float32)
    ctf = vag._sample_ctf(n, device, apix=apix, seed=503, dtype=torch.float32)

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

    def _fit(use_deflation: bool):
        gi = torch.Generator().manual_seed(599)
        u_est = (0.05 * torch.randn((d, d, d), generator=gi, dtype=torch.float32)).to(device).requires_grad_(True)
        opt = torch.optim.Adam([u_est], lr=0.05)
        with torch.no_grad():
            r_raw = (obs_mic - base_s) * sqrt_w[None, :]
            r_target = micelle_deflate_residual(r_raw, deflator, ctf, basis=(q_re, q_im)) if use_deflation else r_raw
        z_last = torch.zeros(n, device=device, dtype=torch.float32)
        for _ in range(120):
            opt.zero_grad()
            s_u = project_3d_to_2d(vag._real_to_half(u_est), rot, ctf_params=ctf, fourier_radius_cutoff=r)[:, disk] * sqrt_w[None, :]
            if use_deflation:
                s_u = micelle_deflate_residual(s_u, deflator, ctf, basis=(q_re, q_im))
            num = (s_u.real * r_target.real + s_u.imag * r_target.imag).sum(dim=-1)
            den = (s_u.real.square() + s_u.imag.square()).sum(dim=-1).clamp_min(1e-12)
            z_hat = num / den
            z_last = z_hat.detach()
            resid = r_target - z_hat[:, None] * s_u
            data_loss = (resid.real.square() + resid.imag.square()).sum(dim=-1).mean() / mode_energy
            reg = 5.0e-3 * (vag._huber_tv_3d(u_est, eps=0.02) / float(d * d))
            (data_loss + reg).backward()
            opt.step()
        torch.cuda.synchronize()
        # Sign-align u_est and z_last with ground truth (3DVA has global +/- sign ambiguity)
        u_det = u_est.detach()
        sgn = 1.0 if vag._corr(u_det, u_true) >= 0.0 else -1.0
        u_aligned = sgn * u_det
        z_aligned = sgn * z_last
        # Standardize z_aligned to zero-mean unit-std (or match z_true std) for clean scatter comparison
        z_std = z_aligned.std().clamp_min(1e-12)
        z_scaled = (z_aligned - z_aligned.mean()) / z_std * z_true.std()
        return u_aligned, z_scaled, round(abs(vag._corr(z_last, z_true)), 4), round(abs(vag._corr(u_det, u_true)), 4)

    u_plain, z_plain, zc_plain, mc_plain = _fit(False)
    u_defl, z_defl, zc_defl, mc_defl = _fit(True)

    # Slice plane intersecting the conformational dipole center (zz = -0.13 => index int((-0.13 + 1)/2 * (d-1)))
    z_idx = int(round((-0.13 + 1.0) * 0.5 * (d - 1)))
    return {
        "metrics": {
            "plain_z_corr": zc_plain, "plain_mode_cc": mc_plain,
            "defl_z_corr": zc_defl, "defl_mode_cc": mc_defl,
            "z_slice_idx": z_idx,
        },
        "z_true": z_true.cpu().numpy(),
        "z_plain": z_plain.cpu().numpy(),
        "z_defl": z_defl.cpu().numpy(),
        "slices_xy": {
            "u_true": u_true[z_idx, :, :].cpu().numpy(),
            "u_plain": u_plain[z_idx, :, :].cpu().numpy(),
            "u_defl": u_defl[z_idx, :, :].cpu().numpy(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--out-meta", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    t0 = time.perf_counter()
    da = run_demo_a_export(device, 128, 512)
    db = run_demo_b_export(device, 128, 512)
    print(f"Exported Demo A CC={da['cc']} | Demo B metrics={db['metrics']} in {time.perf_counter()-t0:.2f}s")

    np.savez_compressed(
        args.out_npz,
        a_gt_xz=da["slices_xz"]["gt"],
        a_wiener_xz=da["slices_xz"]["wiener"],
        a_exact_xz=da["slices_xz"]["exact_op8"],
        a_broken_xz=da["slices_xz"]["broken_kx0"],
        a_prof_gt=da["z_profile_center"]["gt"],
        a_prof_wiener=da["z_profile_center"]["wiener"],
        a_prof_exact=da["z_profile_center"]["exact_op8"],
        a_prof_broken=da["z_profile_center"]["broken_kx0"],
        b_z_true=db["z_true"],
        b_z_plain=db["z_plain"],
        b_z_defl=db["z_defl"],
        b_u_true_xy=db["slices_xy"]["u_true"],
        b_u_plain_xy=db["slices_xy"]["u_plain"],
        b_u_defl_xy=db["slices_xy"]["u_defl"],
    )
    meta = {
        "demo_a_cc": da["cc"],
        "demo_a_losses": da["losses"],
        "demo_a_cc_hist": da["cc_hist"],
        "demo_b_metrics": db["metrics"],
    }
    Path(args.out_meta).write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

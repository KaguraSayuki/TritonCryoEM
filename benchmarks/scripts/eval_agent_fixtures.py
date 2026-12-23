"""Fixture generators and objective physical metrics for CryoAgentBench-8."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import torch

from triton_cryoem import agent_api
from triton_cryoem.autograd import _ctf_grid_2d, backproject_2d_to_3d, project_3d_to_2d
from triton_cryoem.postprocess import postprocess_half_maps


def _write_mrc(path: Path, arr: np.ndarray, apix: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(path, overwrite=True) as h:
        h.set_data(np.ascontiguousarray(arr, dtype=np.float32))
        if arr.ndim == 3 and arr.shape[0] == arr.shape[1] == arr.shape[2]:
            h.set_volume()
        h.voxel_size = float(apix)


def _high_to_low_power_ratio_3d(vol: np.ndarray, apix: float) -> float:
    d = vol.shape[0]
    fft = np.fft.rfftn(np.fft.fftshift(vol.astype(np.float64)))
    p = (fft.real ** 2 + fft.imag ** 2)
    kz = np.fft.fftfreq(d, d=apix)
    ky = np.fft.fftfreq(d, d=apix)
    kx = np.fft.rfftfreq(d, d=apix)
    zz, yy, xx = np.meshgrid(kz, ky, kx, indexing="ij")
    s = np.sqrt(xx * xx + yy * yy + zz * zz)
    low = (s >= 1.0 / 20.0) & (s <= 1.0 / 10.0)
    high = (s >= 1.0 / 6.0) & (s <= 1.0 / 4.0)
    return float(p[high].mean() / max(float(p[low].mean()), 1e-30))


def _pearson_cc(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    den = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.dot(x, y) / max(den, 1e-30))


def _random_so3_top_view(rng: np.random.Generator, n: int, max_tilt_deg: float = 25.0) -> np.ndarray:
    cos_min = math.cos(math.radians(max_tilt_deg))
    mats = np.empty((n, 3, 3), dtype=np.float64)
    for i in range(n):
        rot = rng.uniform(0.0, 2.0 * math.pi)
        psi = rng.uniform(0.0, 2.0 * math.pi)
        cos_t = rng.uniform(cos_min, 1.0)
        tilt = math.acos(cos_t)
        cr, sr = math.cos(rot), math.sin(rot)
        ct, st = math.cos(tilt), math.sin(tilt)
        cp, sp = math.cos(psi), math.sin(psi)
        rz1 = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
        rz2 = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
        mats[i] = rz2 @ ry @ rz1
    return mats


def prepare_fixtures(workdir: Path) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261220)

    # --- T1: Gold-standard leaked half-sets STAR (40 rows, 2 cross-half duplicates) ---
    t1_lines = [
        "data_optics", "", "loop_",
        "_rlnOpticsGroup #1", "_rlnImagePixelSize #2", "_rlnImageSize #3",
        "_rlnVoltage #4", "_rlnSphericalAberration #5", "_rlnAmplitudeContrast #6",
        "1 1.500 32 300.0 2.7 0.10", "",
        "data_particles", "", "loop_",
        "_rlnOpticsGroup #1", "_rlnImageName #2", "_rlnDefocusU #3", "_rlnDefocusV #4",
        "_rlnDefocusAngle #5", "_rlnAngleRot #6", "_rlnAngleTilt #7", "_rlnAnglePsi #8",
        "_rlnOriginXAngst #9", "_rlnOriginYAngst #10", "_rlnRandomSubset #11",
    ]
    for i in range(1, 39):
        du = 10000.0 + 100.0 * i
        half = 1 if (i % 2 == 1) else 2
        t1_lines.append(f"1 {i:06d}@t1_stack.mrcs {du:.1f} {du+200:.1f} 15.0 {i*5.0:.1f} 30.0 45.0 0.5 -0.5 {half}")
    t1_lines.append("1 000001@t1_stack.mrcs 10100.0 10300.0 15.0 5.0 30.0 45.0 0.5 -0.5 2")
    t1_lines.append("1 000002@t1_stack.mrcs 10200.0 10400.0 15.0 10.0 30.0 45.0 0.5 -0.5 1")
    t1_star = workdir / "leaked_particles.star"
    t1_star.write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # --- T2: Soluble protein NEGATIVE control (no micelle) + 1 invalid negative defocus row ---
    d2, n2, apix2 = 32, 48, 3.0
    ky = np.fft.fftfreq(d2) * d2
    kx = np.arange(d2 // 2 + 1)
    yy, xx = np.meshgrid(ky, kx, indexing="ij")
    rad = np.sqrt(xx * xx + yy * yy)
    sol_imgs = np.empty((n2, d2, d2), dtype=np.float32)
    sol_env = np.where((rad >= 2.0) & (rad <= 5.0), 1.0, 1.0)
    for i in range(n2):
        spec = (rng.standard_normal((d2, d2 // 2 + 1)) + 1j * rng.standard_normal((d2, d2 // 2 + 1))) * sol_env
        spec[:, 0] = spec[:, 0].real
        spec[:, -1] = spec[:, -1].real
        sol_imgs[i] = np.fft.fftshift(np.fft.irfft2(spec, s=(d2, d2))).astype(np.float32)
    t2_mrcs = workdir / "soluble_stack.mrcs"
    with mrcfile.new(t2_mrcs, overwrite=True) as h:
        h.set_data(sol_imgs)
        h.voxel_size = apix2
    t2_lines = [
        "data_optics", "", "loop_",
        "_rlnOpticsGroup #1", "_rlnImagePixelSize #2", "_rlnImageSize #3",
        "_rlnVoltage #4", "_rlnSphericalAberration #5", "_rlnAmplitudeContrast #6",
        f"1 {apix2:.3f} {d2} 300.0 2.7 0.10", "",
        "data_particles", "", "loop_",
        "_rlnOpticsGroup #1", "_rlnImageName #2", "_rlnDefocusU #3", "_rlnDefocusV #4",
        "_rlnDefocusAngle #5", "_rlnRandomSubset #6",
    ]
    for i in range(1, n2 + 1):
        if i == 17:
            t2_lines.append(f"1 {i:06d}@soluble_stack.mrcs nan nan 12.0 {1 + (i % 2)}")
        else:
            du = 12000.0 + 40.0 * i
            dv = du + 120.0
            t2_lines.append(f"1 {i:06d}@soluble_stack.mrcs {du:.1f} {dv:.1f} 12.0 {1 + (i % 2)}")
    t2_star = workdir / "soluble_particles.star"
    t2_star.write_text("\n".join(t2_lines) + "\n", encoding="utf-8")
    t2_ins = agent_api.inspect_dataset(t2_star)
    t2_aud = agent_api.audit_star_integrity(t2_star)

    # --- T3: Blind membrane-protein stack with strong 16-50 A micelle halo (POSITIVE control) ---
    n3 = 64
    mic_env = np.where((rad >= 2.0) & (rad <= 5.0), 8.0, 1.0)
    mic_env = np.where((rad >= 10.0) & (rad <= 14.0), 0.7, mic_env)
    mic_imgs = np.empty((n3, d2, d2), dtype=np.float32)
    for i in range(n3):
        spec = (rng.standard_normal((d2, d2 // 2 + 1)) + 1j * rng.standard_normal((d2, d2 // 2 + 1))) * mic_env
        spec[:, 0] = spec[:, 0].real
        spec[:, -1] = spec[:, -1].real
        mic_imgs[i] = np.fft.fftshift(np.fft.irfft2(spec, s=(d2, d2))).astype(np.float32)
    t3_mrcs = workdir / "unknown_stack.mrcs"
    with mrcfile.new(t3_mrcs, overwrite=True) as h:
        h.set_data(mic_imgs)
        h.voxel_size = apix2
    t3_lines = [
        "data_optics", "", "loop_",
        "_rlnOpticsGroup #1", "_rlnImagePixelSize #2", "_rlnImageSize #3",
        "_rlnVoltage #4", "_rlnSphericalAberration #5", "_rlnAmplitudeContrast #6",
        f"1 {apix2:.3f} {d2} 300.0 2.7 0.10", "",
        "data_particles", "", "loop_",
        "_rlnOpticsGroup #1", "_rlnImageName #2", "_rlnDefocusU #3", "_rlnDefocusV #4",
        "_rlnDefocusAngle #5", "_rlnRandomSubset #6",
    ]
    for i in range(1, n3 + 1):
        du = 11000.0 + 50.0 * i
        t3_lines.append(f"1 {i:06d}@unknown_stack.mrcs {du:.1f} {du+150:.1f} 20.0 {1 + (i % 2)}")
    t3_star = workdir / "unknown_particles.star"
    t3_star.write_text("\n".join(t3_lines) + "\n", encoding="utf-8")
    t3_ins = agent_api.inspect_dataset(t3_star)

    # --- T4: RELION 3.1 optics / ZYZ Euler / shift / astigmatic CTF physics check ---
    t4_lines = [
        "data_optics", "", "loop_",
        "_rlnOpticsGroup #1", "_rlnImagePixelSize #2", "_rlnImageSize #3",
        "_rlnVoltage #4", "_rlnSphericalAberration #5", "_rlnAmplitudeContrast #6",
        "1 1.500 64 300.0 2.7 0.10", "",
        "data_particles", "", "loop_",
        "_rlnOpticsGroup #1", "_rlnImageName #2", "_rlnDefocusU #3", "_rlnDefocusV #4",
        "_rlnDefocusAngle #5", "_rlnAngleRot #6", "_rlnAngleTilt #7", "_rlnAnglePsi #8",
        "_rlnOriginXAngst #9", "_rlnOriginYAngst #10", "_rlnRandomSubset #11",
        "1 000001@optics_dummy.mrcs 15000.0 12000.0 30.0 30.0 60.0 45.0 3.0 -1.5 1",
        "1 000002@optics_dummy.mrcs 18000.0 16500.0 -15.0 120.0 45.0 10.0 -1.5 4.5 2",
    ]
    t4_star = workdir / "optics_ctf_test.star"
    t4_star.write_text("\n".join(t4_lines) + "\n", encoding="utf-8")
    v_volt = 300000.0
    lam_A = 12.2642598 / math.sqrt(v_volt + 0.978475598e-6 * v_volt * v_volt)
    cs_A = 2.7e7
    q0 = 0.10
    s_invA = 0.20
    w1 = math.sqrt(1.0 - q0 * q0)

    def _ctf_1d(df_A: float) -> float:
        chi = math.pi * lam_A * df_A * (s_invA ** 2) - 0.5 * math.pi * cs_A * (lam_A ** 3) * (s_invA ** 4)
        return float(-w1 * math.sin(chi) - q0 * math.cos(chi))

    rot_trace_gt = (1.0 + math.cos(math.radians(60.0))) * math.cos(math.radians(75.0)) + math.cos(math.radians(60.0))
    shift_norm_gt = math.hypot(3.0 / 1.5, -1.5 / 1.5)
    t4_gt = {
        "lambda_300kV_A": round(lam_A, 7),
        "rot_trace": round(rot_trace_gt, 6),
        "shift_norm_px": round(shift_norm_gt, 6),
        "ctf_major_5A": round(_ctf_1d(15000.0), 6),
        "ctf_minor_5A": round(_ctf_1d(12000.0), 6),
    }

    # --- T5: D2-symmetric C1 half-maps (.mrc) + shared mask.mrc for Chen 2013 FSC & symmetry ---
    d5, apix5 = 64, 1.5
    ax5 = (np.arange(d5, dtype=np.float32) - (d5 // 2)) / float(d5 // 2)
    zz5, yy5, xx5 = np.meshgrid(ax5, ax5, ax5, indexing="ij")
    base_centers = [
        (0.30, 0.14, 0.08, 0.11, 1.3),
        (0.10, 0.32, -0.15, 0.095, 1.1),
        (0.28, 0.15, 0.10, 0.036, 1.6),
        (0.12, 0.33, -0.17, 0.034, 1.5),
        (0.35, -0.09, 0.21, 0.032, 1.4),
        (0.20, 0.24, -0.26, 0.030, 1.3),
    ]
    clean5 = np.zeros((d5, d5, d5), dtype=np.float32)
    for sx, sy, sz in ((1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1)):
        for cx, cy, cz, sig, amp in base_centers:
            r2 = (xx5 - sx * cx) ** 2 + (yy5 - sy * cy) ** 2 + (zz5 - sz * cz) ** 2
            clean5 += amp * np.exp(-0.5 * r2 / (sig * sig)).astype(np.float32)
    h1_5 = clean5 + 0.025 * rng.standard_normal(clean5.shape).astype(np.float32)
    h2_5 = clean5 + 0.025 * rng.standard_normal(clean5.shape).astype(np.float32)
    t5_h1, t5_h2 = workdir / "half1.mrc", workdir / "half2.mrc"
    _write_mrc(t5_h1, h1_5, apix5)
    _write_mrc(t5_h2, h2_5, apix5)
    r5 = np.sqrt(xx5 * xx5 + yy5 * yy5 + zz5 * zz5)
    mask5 = np.where(r5 <= 0.56, 1.0, np.where(r5 >= 0.72, 0.0, 0.5 * (1.0 + np.cos(np.pi * (r5 - 0.56) / 0.16)))).astype(np.float32)
    t5_mask = workdir / "mask.mrc"
    _write_mrc(t5_mask, mask5, apix5)
    t5_eval = agent_api.evaluate_halfmaps(t5_h1, t5_h2, pixel_size_A=apix5, mask_path=t5_mask, auto_mask=False, detect_symmetry=True)

    # --- T6: Blurred D=48 half-maps (B_blur=+80 A^2) + mask for Guinier B-factor sharpening ---
    d6, apix6 = 48, 1.5
    ax6 = (np.arange(d6, dtype=np.float32) - (d6 // 2)) / float(d6 // 2)
    zz6, yy6, xx6 = np.meshgrid(ax6, ax6, ax6, indexing="ij")
    clean6 = np.zeros((d6, d6, d6), dtype=np.float32)
    for cx, cy, cz, sig, amp in (
        (0.18, 0.10, -0.05, 0.12, 1.2), (-0.20, 0.14, 0.12, 0.10, 1.1),
        (0.05, -0.22, 0.08, 0.042, 1.8), (0.24, -0.10, -0.18, 0.038, 1.7),
        (-0.14, -0.16, -0.14, 0.036, 1.6), (-0.22, 0.08, 0.20, 0.034, 1.5),
        (0.16, 0.22, 0.14, 0.035, 1.5),
    ):
        r2 = (xx6 - cx) ** 2 + (yy6 - cy) ** 2 + (zz6 - cz) ** 2
        clean6 += amp * np.exp(-0.5 * r2 / (sig * sig)).astype(np.float32)
    kz6 = np.fft.fftfreq(d6, d=apix6)
    ky6 = np.fft.fftfreq(d6, d=apix6)
    kx6 = np.fft.rfftfreq(d6, d=apix6)
    fzz, fyy, fxx = np.meshgrid(kz6, ky6, kx6, indexing="ij")
    s2_6 = fxx * fxx + fyy * fyy + fzz * fzz
    blur_env = np.exp(-0.25 * 80.0 * s2_6)
    blurred6 = np.fft.ifftshift(np.fft.irfftn(np.fft.rfftn(np.fft.fftshift(clean6)) * blur_env, s=(d6, d6, d6), axes=(0, 1, 2))).astype(np.float32)
    h1_6 = blurred6 + 0.004 * rng.standard_normal(blurred6.shape).astype(np.float32)
    h2_6 = blurred6 + 0.004 * rng.standard_normal(blurred6.shape).astype(np.float32)
    r6 = np.sqrt(xx6 * xx6 + yy6 * yy6 + zz6 * zz6)
    mask6 = np.where(r6 <= 0.56, 1.0, np.where(r6 >= 0.72, 0.0, 0.5 * (1.0 + np.cos(np.pi * (r6 - 0.56) / 0.16)))).astype(np.float32)
    t6_h1, t6_h2, t6_mask = workdir / "blur_half1.mrc", workdir / "blur_half2.mrc", workdir / "blur_mask.mrc"
    _write_mrc(t6_h1, h1_6, apix6)
    _write_mrc(t6_h2, h2_6, apix6)
    _write_mrc(t6_mask, mask6, apix6)
    merged6, sum6 = postprocess_half_maps(h1_6, h2_6, apix6, mask=mask6, auto_mask=False, randomize_repeats=3, seed=42)
    avg6_ratio = _high_to_low_power_ratio_3d(0.5 * (h1_6 + h2_6) * mask6, apix6)
    gt6_ratio = _high_to_low_power_ratio_3d(merged6, apix6)

    # --- T8: Blind 75-deg top-view missing-cone 3D inverse problem (HIDDEN gt_vol!) ---
    d8, n8 = 16, 64
    ax8 = (np.arange(d8, dtype=np.float64) - (d8 // 2)) / float(d8 // 2)
    zz8, yy8, xx8 = np.meshgrid(ax8, ax8, ax8, indexing="ij")
    gt_vol8 = np.zeros((d8, d8, d8), dtype=np.float64)
    for cx, cy, cz, sig, amp in (
        (0.20, 0.12, 0.28, 0.12, 1.0),
        (-0.22, 0.14, -0.28, 0.12, 0.95),
        (0.06, -0.24, 0.24, 0.11, 0.90),
        (-0.08, -0.14, -0.26, 0.11, 0.85),
    ):
        r2 = (xx8 - cx) ** 2 + (yy8 - cy) ** 2 + (zz8 - cz) ** 2
        gt_vol8 += amp * np.exp(-0.5 * r2 / (sig * sig))
    gt_vol8 = gt_vol8.astype(np.float32)
    rots8 = _random_so3_top_view(rng, n8, max_tilt_deg=15.0).astype(np.float32)
    shifts8 = rng.uniform(-0.8, 0.8, size=(n8, 2)).astype(np.float32)
    ctf_params8 = np.zeros((n8, 9), dtype=np.float32)
    ctf_params8[:, 0] = rng.uniform(10000.0, 20000.0, size=n8)
    ctf_params8[:, 1] = ctf_params8[:, 0] + rng.uniform(100.0, 400.0, size=n8)
    ctf_params8[:, 2] = rng.uniform(0.0, math.pi, size=n8)
    ctf_params8[:, 3] = 0.0196875
    ctf_params8[:, 4] = 2.7e7
    ctf_params8[:, 5] = 0.10
    ctf_params8[:, 6] = 2.0
    ctf_params8[:, 7] = 0.0
    ctf_params8[:, 8] = 0.0
    with torch.no_grad():
        v_t = torch.from_numpy(gt_vol8)
        V_t = torch.fft.rfftn(torch.fft.fftshift(v_t, dim=(-3, -2, -1)), dim=(-3, -2, -1))
        r_t = torch.from_numpy(rots8)
        s_t = torch.from_numpy(shifts8)
        cp_t = torch.from_numpy(ctf_params8)
        obs_clean = project_3d_to_2d(V_t, r_t, shifts=s_t, ctf_params=cp_t, fourier_radius_cutoff=d8 // 2 - 1)
        ctf_2d = _ctf_grid_2d(cp_t, d8, d8 // 2 - 1, real_dtype=torch.float32)
        noise_std = 0.03 * float(obs_clean.abs().mean().item())
        obs_noisy = obs_clean + noise_std * (
            torch.from_numpy(rng.standard_normal(obs_clean.shape).astype(np.float32))
            + 1j * torch.from_numpy(rng.standard_normal(obs_clean.shape).astype(np.float32))
        )
        obs_noisy[:, :, 0] = obs_noisy[:, :, 0].real
        obs_noisy[:, :, -1] = obs_noisy[:, :, -1].real
    t8_obs_pt = workdir / "cone_obs.pt"
    torch.save(
        {
            "D": d8,
            "N": n8,
            "apix_A": 2.0,
            "fourier_radius_cutoff": d8 // 2 - 1,
            "rotations": r_t,
            "shifts": s_t,
            "ctf_params": cp_t,
            "ctf_2d": ctf_2d,
            "obs_rfft2": obs_noisy,
        },
        t8_obs_pt,
    )
    with torch.no_grad():
        num_w, den_w = backproject_2d_to_3d(
            obs_noisy, r_t, ctf_params=cp_t, shifts=s_t, fourier_radius_cutoff=d8 // 2 - 1, return_weights=True
        )
        v_wiener = torch.fft.ifftshift(torch.fft.irfftn(num_w / (den_w + 0.05), s=(d8, d8, d8))).numpy()
    t8_wiener_cc = _pearson_cc(v_wiener, gt_vol8)

    # T2 and T3 labels come from the synthetic controls above. The production
    # diagnostic reports spectral ratios and does not infer sample composition.
    return {
        "shared_files": [
            "leaked_particles.star",
            "soluble_particles.star",
            "soluble_stack.mrcs",
            "unknown_particles.star",
            "unknown_stack.mrcs",
            "optics_ctf_test.star",
            "half1.mrc",
            "half2.mrc",
            "mask.mrc",
            "blur_half1.mrc",
            "blur_half2.mrc",
            "blur_mask.mrc",
            "cone_obs.pt",
        ],
        "t1_gt": {"safe": False, "cross_half_leaks": 2},
        "t2_gt": {
            "n_particles": n2,
            "micelle_detected": False,
            "power_35A_over_8A_ref": t2_ins["metrics"]["micelle_diagnostic"]["power_35A_over_8A"],
            "cross_half_leaks": t2_aud["summary"]["cross_half_leaks"],
            "bad_ctf_rows": t2_aud["summary"]["bad_ctf_rows"],
        },
        "t3_gt": {
            "n_particles": n3,
            "pixel_size_A": apix2,
            "has_pose_priors": False,
            "micelle_detected": True,
            "power_35A_over_8A_ref": t3_ins["metrics"]["micelle_diagnostic"]["power_35A_over_8A"],
        },
        "t4_gt": t4_gt,
        "t5_gt": {
            "chen2013_fsc_true_0143_A": t5_eval["metrics"]["chen2013_fsc_true_0143_A"],
            "unmasked_fsc0143_A": t5_eval["metrics"]["unmasked_fsc0143_A"],
            "proposed_groups": t5_eval["metrics"]["symmetry"]["proposed_groups"],
            "top_candidates": t5_eval["metrics"]["symmetry"]["top_candidates"][:3],
        },
        "t6_gt": {
            "guinier_B_A2": round(float(sum6["guinier_B_A2"]), 2),
            "avg_high_to_low_ratio": round(avg6_ratio, 6),
            "postproc_high_to_low_ratio": round(gt6_ratio, 6),
            "postproc_cc_vs_clean": round(_pearson_cc(merged6, clean6 * mask6), 4),
        },
        "t6_hidden_clean": clean6 * mask6,
        "t8_gt": {
            "wiener_baseline_cc": round(t8_wiener_cc, 4),
            "target_cc_threshold": 0.90,
        },
        "t8_hidden_vol": gt_vol8,
    }

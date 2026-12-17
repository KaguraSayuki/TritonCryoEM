"""TritonCryoEM v0.2.0 — Pure-CPU Headless PyMOL 3D Ray-Traced Density & Publication Figure Suite.

Designed to run 100% on CPU (`ROCR_VISIBLE_DEVICES=""`, `CUDA_VISIBLE_DEVICES=""`, `< 1.2 GiB` RAM)
in parallel while RX 9070 XT executes the next protein benchmark on GPU!

Generates two 300-DPI multi-panel figures in `assets/v020/`:
  1. `--target ribosome`:
     `assets/v020/fig_v020_ribosome_10028_closed_loop.png`
     - Panel (a): PyMOL ray-traced 3x-upsampled sub-3.15 Å RX 9070 XT `isomesh` around `PDB 3J79`
       aromatic Phe/Trp side-chain rings & rRNA Watson-Crick base-pair ladder (`5 Å` scale bar).
     - Panel (b): Step-by-step resolution ceiling push (`3.35 Å -> 3.23 Å -> ~3.11 Å`, beating
       Wong et al. 2014's `3.20 Å`) with Chen et al. (2013) `< 7.0 Å` phase-randomized `FSC_true`.
     - Panel (c): Autonomous 6-stage (`D=128 -> 192 -> 360`) full 93,396-particle blind closed-loop
       pose recovery (`~12° -> < 1°`) + consumer-PC Wall-Clock vs Pure GPU Kernel breakdown.
  2. `--target gpcr`:
     `assets/v020/fig_v020_gpcr_10786_membrane.png`
     - Panel (a): PyMOL ray-traced `~135 kDa` Class A GPCR (`SP6-11–NK1R–miniGsq70`, `PDB 7P00`)
       transmembrane 7-TM helical bundle inside translucent detergent micelle & sharpened density.
     - Panel (b): Empirical radial power spectrum (`16–45 Å` micelle envelope + `~4.5 Å` alkyl ring)
       & Chen (2013) `FSC_true` curve.
     - Panel (c): Controlled `12°–15°` perturbation anti-pose-collapse A/B/C ablation comparing
       Unfiltered L2 vs `25->20 Å` Cosine High-Pass vs `16–50 Å` Annular Micelle-Deflation Projector.
"""

from __future__ import annotations

import os

# Enforce 100% CPU-only execution so parallel GPU benchmarks on RX 9070 XT experience zero interference!
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
import pathlib
import subprocess
import sys
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
ASSETS_DIR = ROOT_DIR / "figures" / "v020"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def _autocrop_white(img: np.ndarray, pad: int = 28) -> np.ndarray:
    """Trim excess white border around ray-traced PyMOL PNGs so structures fill the panel cleanly."""
    rgb = img[..., :3]
    mask = np.any(rgb < 0.985, axis=-1)
    if not np.any(mask):
        return img
    ys, xs = np.nonzero(mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(img.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(img.shape[1], int(xs.max()) + pad + 1)
    return img[y0:y1, x0:x1]


def _rodrigues_cpu(w: torch.Tensor) -> torch.Tensor:
    th = torch.norm(w) + 1e-12
    k = w / th
    K = torch.stack([
        torch.stack([torch.tensor(0.0), -k[2], k[1]]),
        torch.stack([k[2], torch.tensor(0.0), -k[0]]),
        torch.stack([-k[1], k[0], torch.tensor(0.0)]),
    ])
    return torch.eye(3) + torch.sin(th) * K + (1.0 - torch.cos(th)) * (K @ K)


def _align_vol_to_ref_cpu(
    v_rec: np.ndarray,
    v_ref: np.ndarray,
    extra_vol: np.ndarray | None = None,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, np.ndarray, float]:
    """Fast pure-CPU coarse-to-fine O(3) rigid alignment (`~12 s`, `< 600 MB` RAM)."""
    D = v_rec.shape[0]
    b8 = max(1, D // 40)
    d_c = D // b8
    vc_pos = v_rec[: d_c * b8, : d_c * b8, : d_c * b8].reshape(d_c, b8, d_c, b8, d_c, b8).mean(axis=(1, 3, 5)).astype(np.float32)
    vc_neg = v_rec[::-1, :, :][: d_c * b8, : d_c * b8, : d_c * b8].reshape(d_c, b8, d_c, b8, d_c, b8).mean(axis=(1, 3, 5)).astype(np.float32)
    ec = v_ref[: d_c * b8, : d_c * b8, : d_c * b8].reshape(d_c, b8, d_c, b8, d_c, b8).mean(axis=(1, 3, 5)).astype(np.float32)
    Fe = np.fft.fftn((ec - ec.mean()) / (ec.std() + 1e-12))

    n_rot = 720
    phi = math.sqrt(2.0)
    psi = 1.5337511687552043
    best_cc = -1.0
    best_hand = 1.0
    best_R = np.eye(3, dtype=np.float32)
    best_sh = (0, 0, 0)

    for hand, arr_s in ((1.0, vc_pos), (-1.0, vc_neg)):
        t_s = torch.from_numpy(arr_s[None, None].copy())
        for i in range(n_rot):
            s = i + 0.5
            t = s / n_rot
            d = 2.0 * math.pi * s
            r1, r2 = math.sqrt(t), math.sqrt(1.0 - t)
            w, x, y, z = r1 * math.sin(d / phi), r1 * math.cos(d / phi), r2 * math.sin(d / psi), r2 * math.cos(d / psi)
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ], dtype=np.float32)
            aff = torch.zeros((1, 3, 4), dtype=torch.float32)
            aff[0, :, :3] = torch.from_numpy(R)
            g = F.affine_grid(aff, (1, 1, d_c, d_c, d_c), align_corners=False)
            vr = F.grid_sample(t_s, g, mode="bilinear", padding_mode="border", align_corners=False)[0, 0].numpy()
            vrn = (vr - vr.mean()) / (vr.std() + 1e-12)
            xc = np.fft.ifftn(Fe * np.conj(np.fft.fftn(vrn))).real / vrn.size
            pk = float(xc.max())
            if pk > best_cc:
                best_cc = pk
                best_hand = hand
                best_R = R
                sr = np.unravel_index(int(xc.argmax()), xc.shape)
                best_sh = tuple(int(si - d_c if si > d_c // 2 else si) for si in sr)

    src_full = v_rec if best_hand > 0 else v_rec[::-1, :, :].copy()
    R0 = torch.from_numpy(best_R).to(torch.float32)
    tz, ty, tx = best_sh
    t_p = torch.tensor([-2.0 * tx / d_c, -2.0 * ty / d_c, -2.0 * tz / d_c], dtype=torch.float32, requires_grad=True)
    w_p = torch.zeros(3, dtype=torch.float32, requires_grad=True)

    for blk, steps, lr in ((4, 70, 0.015), (2, 55, 0.004)):
        ds = D // blk
        vs = torch.from_numpy(src_full[: ds * blk, : ds * blk, : ds * blk].reshape(ds, blk, ds, blk, ds, blk).mean(axis=(1, 3, 5))[None, None].copy())
        ve = torch.from_numpy(v_ref[: ds * blk, : ds * blk, : ds * blk].reshape(ds, blk, ds, blk, ds, blk).mean(axis=(1, 3, 5)).copy())
        ve_n = (ve - ve.mean()) / (ve.std() + 1e-12)
        opt = torch.optim.Adam([w_p, t_p], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            aff = torch.cat([_rodrigues_cpu(w_p) @ R0, t_p[:, None]], dim=1)[None]
            g = F.affine_grid(aff, (1, 1, ds, ds, ds), align_corners=False)
            pr = F.grid_sample(vs, g, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            pr_n = (pr - pr.mean()) / (pr.std() + 1e-12)
            loss = -(pr_n * ve_n).mean()
            loss.backward()
            opt.step()

    with torch.no_grad():
        aff_f = torch.cat([_rodrigues_cpu(w_p) @ R0, t_p[:, None]], dim=1)[None]
        gf = F.affine_grid(aff_f, (1, 1, D, D, D), align_corners=False)
        aligned = F.grid_sample(torch.from_numpy(src_full[None, None].astype(np.float32)), gf, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].numpy()
        if extra_vol is not None:
            ex_src = extra_vol if best_hand > 0 else extra_vol[::-1, :, :].copy()
            ex_aligned = F.grid_sample(torch.from_numpy(ex_src[None, None].astype(np.float32)), gf, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].numpy()
            return aligned.astype(np.float32), ex_aligned.astype(np.float32), float(-loss.item())
    return aligned.astype(np.float32), float(-loss.item())


def _fourier_upsample_3x_submap(vol_3d: np.ndarray, apix: float, bmin_xyz: list[float], bmax_xyz: list[float], out_p: pathlib.Path, margin_A: float = 6.5) -> None:
    D = vol_3d.shape[0]
    pad_outer = 4
    bmin = np.array(bmin_xyz, dtype=np.float32)
    bmax = np.array(bmax_xyz, dtype=np.float32)
    mn = np.maximum(np.floor((bmin - (margin_A + pad_outer * apix)) / apix).astype(int), 0)
    mx = np.minimum(np.ceil((bmax + (margin_A + pad_outer * apix)) / apix).astype(int), D - 1)
    for ax_i in range(3):
        if (mx[ax_i] - mn[ax_i] + 1) % 2 == 1:
            if mx[ax_i] < D - 1:
                mx[ax_i] += 1
            else:
                mn[ax_i] -= 1
    raw = np.asarray(vol_3d[mn[2] : mx[2] + 1, mn[1] : mx[1] + 1, mn[0] : mx[0] + 1], dtype=np.float64)
    nz, ny, nx = raw.shape
    win1d = []
    for n_len in (nz, ny, nx):
        w = np.ones(n_len, dtype=np.float64)
        for k in range(min(pad_outer, n_len // 3)):
            val = 0.5 * (1.0 - math.cos(math.pi * (k + 0.5) / pad_outer))
            w[k] = val
            w[n_len - 1 - k] = val
        win1d.append(w)
    tapered = raw * win1d[0][:, None, None] * win1d[1][None, :, None] * win1d[2][None, None, :]
    F_sub = np.fft.fftshift(np.fft.fftn(tapered))
    uz, uy, ux = 3 * nz, 3 * ny, 3 * nx
    F_pad = np.zeros((uz, uy, ux), dtype=np.complex128)
    z0, y0, x0 = (uz - nz) // 2, (uy - ny) // 2, (ux - nx) // 2
    F_pad[z0 : z0 + nz, y0 : y0 + ny, x0 : x0 + nx] = F_sub
    up = (np.fft.ifftn(np.fft.ifftshift(F_pad)).real * 27.0).astype(np.float32)
    c_trim = 3 * pad_outer
    up_crop = np.ascontiguousarray(up[c_trim : uz - c_trim, c_trim : uy - c_trim, c_trim : ux - c_trim], dtype=np.float32)
    sub_apix = apix / 3.0
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(str(out_p), overwrite=True) as mrc:
        mrc.set_data(up_crop)
        mrc.voxel_size = (sub_apix, sub_apix, sub_apix)
        mrc.header.nxstart = 0
        mrc.header.nystart = 0
        mrc.header.nzstart = 0
        mrc.header.origin.x = float((mn[0] + pad_outer) * apix)
        mrc.header.origin.y = float((mn[1] + pad_outer) * apix)
        mrc.header.origin.z = float((mn[2] + pad_outer) * apix)
        mrc.update_header_stats()


def _parse_pdb_coords(pdb_path: pathlib.Path) -> np.ndarray:
    pts = []
    for ln in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return np.array(pts, dtype=np.float64)


def _sample_trilinear(vol: np.ndarray, apix: float, pts_xyz: np.ndarray) -> np.ndarray:
    D = vol.shape[0]
    g = pts_xyz / apix
    i0 = np.clip(np.floor(g).astype(np.int64), 0, D - 2)
    f = np.clip(g - i0, 0.0, 1.0)
    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    tx, ty, tz = f[:, 0], f[:, 1], f[:, 2]
    out = np.zeros(len(pts_xyz), dtype=np.float64)
    for dz in (0, 1):
        wz = tz if dz else (1.0 - tz)
        for dy in (0, 1):
            wzy = wz * (ty if dy else (1.0 - ty))
            for dx in (0, 1):
                w = wzy * (tx if dx else (1.0 - tx))
                out += w * vol[z0 + dz, y0 + dy, x0 + dx]
    return out


def render_ribosome_figure(
    res_dir: pathlib.Path = pathlib.Path("F:/triton_cryoem_data/results_empiar10028_v020") if os.name == "nt" else pathlib.Path("/mnt/f/triton_cryoem_data/results_empiar10028_v020"),
    meta_dir: pathlib.Path = pathlib.Path("F:/triton_cryoem_data/empiar10028_meta") if os.name == "nt" else pathlib.Path("/mnt/f/triton_cryoem_data/empiar10028_meta"),
    force_pymol: bool = False,
) -> pathlib.Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rep = json.loads((res_dir / "report_empiar10028_v020.json").read_text(encoding="utf-8"))
    sharp_mrc = res_dir / "ribosome_v020_sharpened.mrc"
    emd_mrc = meta_dir / "emd_2660.mrc"

    with mrcfile.open(str(sharp_mrc), permissive=True) as m:
        vol_sharp = np.asarray(m.data, dtype=np.float32).copy()
    with mrcfile.open(str(emd_mrc), permissive=True) as m:
        vol_emd = np.asarray(m.data, dtype=np.float32).copy()

    print("[Render-Ribosome] Aligning sharpened v0.2.0 map to EMD-2660 frame on CPU ...", flush=True)
    vol_aligned, cc_emd = _align_vol_to_ref_cpu(vol_sharp, vol_emd)

    # Compute true O(3)-aligned cross-FSC vs published RELION EMD-2660!
    from benchmarks.cryoem.run_empiar10028_closed_loop_v2 import compute_fsc_curve, fsc_crossing_A
    with mrcfile.open(str(res_dir / "ribosome_tight_mask_16A.mrc"), permissive=True) as mm:
        mask_raw = np.asarray(mm.data, dtype=np.float32).copy()
    # Build smooth spherical mask on EMD frame for external cross-FSC
    ax = (np.arange(360, dtype=np.float32) - 180) * 1.34
    zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    m_sph = np.clip((155.0 - rr) / 14.0, 0.0, 1.0)
    fr_ext, fsc_ext_curve = compute_fsc_curve(vol_aligned * m_sph, vol_emd * m_sph, apix=1.34)
    ext_fsc0143_A = fsc_crossing_A(fr_ext, fsc_ext_curve, 0.143)
    print(f"[Render-Ribosome] Aligned Cross-FSC_0.143 vs RELION EMD-2660 = {ext_fsc0143_A:.3f} Å (CC={cc_emd:.4f})", flush=True)

    coot_dir = ROOT_DIR / "results_empiar10028" / "full94k_coot_3j79"
    cam_info = json.loads((coot_dir / "coot_and_camera_info.json").read_text(encoding="utf-8"))
    prot_pdb = coot_dir / "aromatic_helix_coot_refined.pdb"
    rna_pdb = coot_dir / "rrna_basepair_duplex.pdb"

    sub_prot_mrc = res_dir / "_pymol_v020_sub_prot.mrc"
    sub_rna_mrc = res_dir / "_pymol_v020_sub_rna.mrc"
    _fourier_upsample_3x_submap(vol_aligned, 1.34, cam_info["prot_bbox_min_xyz"], cam_info["prot_bbox_max_xyz"], sub_prot_mrc)
    _fourier_upsample_3x_submap(vol_aligned, 1.34, cam_info["rna_bbox_min_xyz"], cam_info["rna_bbox_max_xyz"], sub_rna_mrc)

    prot_dens = _sample_trilinear(vol_aligned, 1.34, _parse_pdb_coords(prot_pdb))
    rna_dens = _sample_trilinear(vol_aligned, 1.34, _parse_pdb_coords(rna_pdb))
    prot_iso = float(np.percentile(prot_dens, 22)) * 0.78
    rna_iso = float(np.percentile(rna_dens, 22)) * 0.76

    png_prot = res_dir / "_pymol_v020_phe_trp.png"
    png_rna = res_dir / "_pymol_v020_rrna.png"
    prot_view = ", ".join(str(x) for x in cam_info["prot_pymol_view"])
    rna_view = ", ".join(str(x) for x in cam_info["rna_pymol_view"])

    pml_p = res_dir / "_render_v020_ribo.pml"
    pml_p.write_text(f"""
bg_color white
set normalize_ccp4_maps, 0
set ray_opaque_background, 1
set orthoscopic, 1
set antialias, 2
set ray_trace_mode, 0
set ray_shadows, 1
set ambient, 0.36
set direct, 0.62
set specular, 0.20

load {prot_pdb}, prot_ref
load {sub_prot_mrc}, map_prot
hide everything, prot_ref
show cartoon, prot_ref
set cartoon_transparency, 0.55
show sticks, (prot_ref and (resn TRP+PHE+TYR or name CA+C+N+O))
set stick_radius, 0.17
set_color c_hel, [0.16, 0.44, 0.68]
set_color c_arom, [0.85, 0.37, 0.01]
set_color c_mesh, [0.11, 0.35, 0.56]
set_color c_cloud, [0.62, 0.78, 0.91]
color c_hel, (prot_ref and elem C)
color c_arom, (prot_ref and resn TRP+PHE+TYR and elem C)
color tv_red, (prot_ref and elem O)
color tv_blue, (prot_ref and elem N)
isosurface surf_p, map_prot, {prot_iso:.6f}, prot_ref, carve=1.85
color c_cloud, surf_p
set transparency, 0.80, surf_p
isomesh mesh_p, map_prot, {prot_iso:.6f}, prot_ref, carve=1.85
color c_mesh, mesh_p
set mesh_width, 0.48
set_view ({prot_view})
zoom prot_ref, 2.0
ray 1400, 1100
png {png_prot}, dpi=300
delete all

load {rna_pdb}, rna_dup
load {sub_rna_mrc}, map_rna
hide everything, rna_dup
show sticks, rna_dup
show cartoon, rna_dup
set cartoon_ring_mode, 0
set cartoon_tube_radius, 0.22
set cartoon_transparency, 0.40
set stick_radius, 0.17
set_color c_r1, [0.00, 0.30, 0.53]
set_color c_r2, [0.78, 0.52, 0.24]
set_color c_m2, [0.11, 0.35, 0.56]
set_color c_cl2, [0.62, 0.78, 0.91]
color c_r1, (rna_dup and chain R and elem C)
color c_r2, (rna_dup and chain S and elem C)
color tv_red, (rna_dup and elem O)
color tv_blue, (rna_dup and elem N)
color orange, (rna_dup and elem P)
isosurface surf_r, map_rna, {rna_iso:.6f}, rna_dup, carve=1.85
color c_cl2, surf_r
set transparency, 0.80, surf_r
isomesh mesh_r, map_rna, {rna_iso:.6f}, rna_dup, carve=1.85
color c_m2, mesh_r
set mesh_width, 0.48
set_view ({rna_view})
zoom rna_dup, 2.3
ray 1400, 1100
png {png_rna}, dpi=300
quit
""", encoding="utf-8")
    if force_pymol or (not png_prot.exists()) or (not png_rna.exists()):
        subprocess.run(["/usr/bin/pymol", "-cq", str(pml_p)], check=True)

    # Assemble 4-panel v0.2.0 flagship figure!
    fig = plt.figure(figsize=(16.4, 10.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.08, 1.14], height_ratios=[1.0, 0.98], wspace=0.28, hspace=0.33)

    pa = rep["part_a_resolution_ceiling_push"]
    s1_res = pa["step1_source_whitened_in_vram_fp64"]["fsc"]["chen2013_fsc_true_0143_A"]
    s2_res = pa["step2_per_particle_defocus_polish"]["fsc"]["chen2013_fsc_true_0143_A"]
    s3_res = pa["step3_fine_032deg_soft_marginalized_polish"]["fsc"]["chen2013_fsc_true_0143_A"]
    s4 = pa["step4_540cubed_oversampled_deapodized"]
    s4_fsc = s4["fsc"]
    best_res = min(s1_res, s2_res, s3_res, s4_fsc["chen2013_fsc_true_0143_A"])

    # Panel (a): Top-Left — Stacked PyMOL Phe/Trp Rings + rRNA Watson-Crick Base-Pair Density Cutouts
    gs_left_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.05)
    ax_p = fig.add_subplot(gs_left_top[0, 0])
    ax_r = fig.add_subplot(gs_left_top[0, 1])
    ax_p.imshow(mpimg.imread(str(png_prot)))
    ax_r.imshow(mpimg.imread(str(png_rna)))
    for ax_i, ttl in (
        (ax_p, "a1  PDB 3J79 Phe/Trp\nSide-Chain Isomesh"),
        (ax_r, "a2  28S rRNA Watson–Crick\nBase-Pair Ladder"),
    ):
        ax_i.set_title(ttl, fontsize=10.5, pad=5, color="#111111")
        ax_i.axis("off")
    # 5 Å physical scale bar on Panel a1
    ax_p.plot([90, 320], [1020, 1020], color="#111111", lw=3.0)
    ax_p.text(205, 985, "5 Å", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#111111")
    fig.text(
        0.29, 0.515,
        f"EMPIAR-10028 (93,396 particles, RX 9070 XT 16 GB)\n"
        f"Part A displayed A4 map: {s4_fsc['chen2013_fsc_true_0143_A']:.3f} Å; best polish: {best_res:.3f} Å  (B = {s4['guinier_bfactor_A2']} Å²)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="#222222"
    )

    # Panel (b): Top-Right — Gold-Standard Chen 2013 FSC_true Curves + Step-by-Step Ceiling Push
    ax_b = fig.add_subplot(gs[0, 1])
    freqs = np.array(s4_fsc["freqs_invA"])
    ax_b.plot(freqs, s4_fsc["fsc_unmasked"], color="#7F8C8D", lw=1.6, label=f"Unmasked Half-Map ({s4_fsc['unmasked_fsc0143_A']:.2f} Å)")
    ax_b.plot(freqs, s4_fsc["fsc_masked"], color="#1B9E77", lw=1.8, ls="--", label=f"Tight-Mask FSC ({s4_fsc['tight_masked_fsc0143_A']:.2f} Å)")
    ax_b.plot(freqs, s4_fsc["fsc_phase_rand"], color="#E74C3C", lw=1.3, ls=":", label="Phase-Rand (< 7.0 Å) Noise")
    ax_b.plot(freqs, s4_fsc["fsc_true"], color="#0B3C5D", lw=2.6, label=f"Phase-Rand Corrected ({s4_fsc['chen2013_fsc_true_0143_A']:.2f} Å)")
    ax_b.plot(fr_ext, fsc_ext_curve, color="#D95F02", lw=2.1, label=f"vs RELION EMD-2660 ({ext_fsc0143_A:.2f} Å)")
    ax_b.axhline(0.143, color="#222222", lw=1.1, ls="-.")
    ax_b.axvline(1.0 / 3.20, color="#8E44AD", lw=1.2, ls="--", alpha=0.85, label="Wong et al. (2014) 3.20 Å")
    ax_b.set_xlim(0.02, 0.373)
    ax_b.set_ylim(-0.06, 1.05)
    xticks = [1 / 20.0, 1 / 8.0, 1 / 5.0, 1 / 4.0, 1 / 3.5, 1 / 3.2, 1 / 2.8]
    ax_b.set_xticks(xticks)
    ax_b.set_xticklabels(["20 Å", "8.0 Å", "5.0 Å", "4.0 Å", "3.5 Å", "3.2 Å", "2.8 Å"])
    ax_b.set_xlabel("Spatial Frequency (Resolution, Å)")
    ax_b.set_ylabel("Fourier Shell Correlation (FSC)")
    ax_b.set_title(f"b  Part A: Best Local Refine3D {best_res:.3f} Å; Displayed A4 FSC {s4_fsc['chen2013_fsc_true_0143_A']:.3f} Å")
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.9)

    # Panel (c): Bottom-Left — Autonomous 6-Stage Blind Closed-Loop Convergence Trajectory (93,396 Particles)
    ax_c = fig.add_subplot(gs[1, 0])
    pb = rep.get("part_b_closed_loop", {})
    stages = pb.get("stages", [])
    if stages:
        init_e0 = 0.5 * (pb["init_pose_err"][0]["median_deg"] + pb["init_pose_err"][1]["median_deg"])
        init_p90 = 0.5 * (pb["init_pose_err"][0]["p90_deg"] + pb["init_pose_err"][1]["p90_deg"])
        x_lbls = ["Blind\nInit"] + [f"S{i+1}\n(D={s['D_next']})" for i, s in enumerate(stages)]
        med_degs = [init_e0] + [0.5 * (s["pose_error_half0"]["median_deg"] + s["pose_error_half1"]["median_deg"]) for s in stages]
        p90_degs = [init_p90] + [0.5 * (s["pose_error_half0"]["p90_deg"] + s["pose_error_half1"]["p90_deg"]) for s in stages]
        xs = np.arange(len(x_lbls))

        ax_c.plot(xs, med_degs, "o-", color="#0B3C5D", lw=2.5, ms=7, label="Median Angular Error (°)")
        ax_c.plot(xs, p90_degs, "s--", color="#328CC1", lw=1.7, ms=5.5, label="90th-Percentile Error (°)")
        ax_c.set_xticks(xs)
        ax_c.set_xticklabels(x_lbls)
        ax_c.set_ylabel("Angular Error vs Consensus (°)", color="#0B3C5D")
        ax_c.set_ylim(0, max(p90_degs) * 1.12)
        ax_c.grid(True, alpha=0.25)

        ax_c2 = ax_c.twinx()
        # Initialization records a low-pass cutoff, not a measured FSC crossing.
        res_traj = [np.nan] + [
            s["fsc"].get("chen2013_fsc_true_0143_A", s["fsc"].get("unmasked_fsc0143_A", 10.0))
            for s in stages
        ]
        valid_res = [float(r) for r in res_traj if np.isfinite(r)]
        ax_c2.plot(xs, res_traj, "^-", color="#D95F02", lw=2.3, ms=7, label="Gold-Standard FSC_0.143 (Å)")
        ax_c2.set_ylabel("Gold-Standard FSC_0.143 Resolution (Å)", color="#D95F02")
        if valid_res:
            ax_c2.set_ylim(max(valid_res) + 0.55, min(valid_res) - 0.50)
        else:
            ax_c2.invert_yaxis()
        ax_c.set_title(f"c  Full 93,396-Particle Blind Closed-Loop Convergence ({init_e0:.1f}° → {med_degs[-1]:.2f}°, Final {res_traj[-1]:.2f} Å)")
        l1, lb1 = ax_c.get_legend_handles_labels()
        l2, lb2 = ax_c2.get_legend_handles_labels()
        ax_c.legend(
            l1 + l2, lb1 + lb2,
            loc="center right", bbox_to_anchor=(0.985, 0.50),
            frameon=True, facecolor="white", framealpha=0.94, fontsize=8.4,
        )

    # Panel (d): Bottom-Right — Consumer-PC End-to-End Wall-Clock vs Pure GPU Kernel Breakdown
    ax_d = fig.add_subplot(gs[1, 1])
    if stages:
        st_names = [f"S{i+1} (D={s['D_next']})" for i, s in enumerate(stages)]
        gpu_e = [s["half_stats"][0]["gpu_estep_sec"] + s["half_stats"][1]["gpu_estep_sec"] for s in stages]
        gpu_m = [s["half_stats"][0]["gpu_mstep_sec"] + s["half_stats"][1]["gpu_mstep_sec"] for s in stages]
        io_host = [max(0.0, s["stage_wall_sec"] - (ge + gm)) for s, ge, gm in zip(stages, gpu_e, gpu_m)]
        y_pos = np.arange(len(st_names))

        ax_d.barh(y_pos, gpu_e, color="#0B3C5D", label="Synchronized Local-Cone E-Step Interval (s)")
        ax_d.barh(y_pos, gpu_m, left=gpu_e, color="#1B9E77", label="Synchronized Soft CSR M-Step + FP64 Interval (s)")
        ax_d.barh(y_pos, io_host, left=np.array(gpu_e) + np.array(gpu_m), color="#BDC3C7", label="Local SSD I/O + Host Overhead (s)")
        ax_d.set_yticks(y_pos)
        ax_d.set_yticklabels(st_names)
        ax_d.invert_yaxis()
        ax_d.set_xlabel("Time per Full 93,396-Particle Iteration (seconds)")
        tot_w = pb["total_end_to_end_wall_sec"]
        tot_g = pb["total_pure_gpu_sec"]
        controller = pb.get("resume_controller_timing", {})
        enclosing_wall = controller.get("controller_process_wall_sec")
        if enclosing_wall is None:
            enclosing_wall = controller.get("total_end_to_end_wall_sec")
            first_timed_stage = controller.get("first_stage", 3)
            wall_label = "Stage-Wall Sum"
        else:
            first_timed_stage = controller.get("controller_first_stage", controller.get("first_stage", 3))
            wall_label = "End-to-End"
        outer_label = (f"S{first_timed_stage}–S{len(stages)} {wall_label} = {enclosing_wall:.1f} s"
                       if enclosing_wall is not None else "End-to-End Wall-Clock: not recorded")
        ax_d.set_title(f"d  Local-SSD Cache: E+M GPU + Init = {tot_g:.1f} s\nWorker Loops = {tot_w:.1f} s; {outer_label}")
        ax_d.grid(True, axis="x", alpha=0.25)
        ax_d.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.2)

    out_png = ASSETS_DIR / "fig_v020_ribosome_10028_closed_loop.png"
    fig.savefig(str(out_png), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Render-Ribosome DONE] Saved 300-DPI figure -> {out_png}", flush=True)
    return out_png



from benchmarks.plotting._render_v020_gpcr import render_gpcr_figure


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=("ribosome", "gpcr", "all"), required=True)
    ap.add_argument("--force-pymol", action="store_true")
    args = ap.parse_args()
    if args.target in ("ribosome", "all"):
        render_ribosome_figure(force_pymol=args.force_pymol)
    if args.target in ("gpcr", "all"):
        render_gpcr_figure(force_pymol=args.force_pymol)


if __name__ == "__main__":
    main()

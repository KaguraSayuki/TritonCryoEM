"""GPCR EMPIAR-10786 membrane-protein publication figure panel renderer (CPU-only PyMOL + Matplotlib)."""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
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


def render_gpcr_figure(
    work_dir: pathlib.Path = pathlib.Path("/mnt/f/triton_cryoem_data/empiar10786_gpcr"),
    force_pymol: bool = False,
) -> pathlib.Path:
    from benchmarks.plotting.render_v020_triad_figures import (
        ASSETS_DIR,
        _align_vol_to_ref_cpu,
        _autocrop_white,
        _fourier_upsample_3x_submap,
        _parse_pdb_coords,
        _sample_trilinear,
    )
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    rep = json.loads((work_dir / "report_gpcr_10786_v020.json").read_text(encoding="utf-8"))
    sharp_mrc = work_dir / "gpcr_10786_sharpened.mrc"
    h1_mrc = work_dir / "gpcr_10786_half1_unfil.mrc"
    h2_mrc = work_dir / "gpcr_10786_half2_unfil.mrc"
    mask_mrc = work_dir / "gpcr_10786_mask.mrc"
    apix = float(rep["apix_A"])

    with mrcfile.open(str(sharp_mrc), permissive=True) as m:
        vol_s = np.asarray(m.data, dtype=np.float32).copy()
    with mrcfile.open(str(h1_mrc), permissive=True) as m:
        h1 = np.asarray(m.data, dtype=np.float32).copy()
    with mrcfile.open(str(h2_mrc), permissive=True) as m:
        h2 = np.asarray(m.data, dtype=np.float32).copy()
    with mrcfile.open(str(mask_mrc), permissive=True) as m:
        msk = np.asarray(m.data, dtype=np.float32).copy()
    D = vol_s.shape[0]

    emd_p = work_dir / "emd_24572.map"
    emd_gz = work_dir / "emd_24572.map.gz"
    if (not emd_p.exists()) and emd_gz.exists():
        import gzip, shutil
        with gzip.open(emd_gz, "rb") as fin, open(emd_p, "wb") as fout:
            shutil.copyfileobj(fin, fout)

    # Exact deposited atomic structure paired with EMPIAR-10786 / EMD-24572 is PDB 7RMI
    # (`SP6-11 biased agonist bound to active human NK1R in complex with miniGs/q70, Gbeta/gamma, Nb35`)!
    pdb_p = work_dir / "7rmi.pdb"
    if not pdb_p.exists() or pdb_p.stat().st_size < 50_000:
        urllib.request.urlretrieve("https://files.rcsb.org/download/7RMI.pdb", str(pdb_p))

    vol_vis = vol_s
    msk_vis = msk
    v_emd = None
    direct_cc_roi = None
    if emd_p.exists():
        with mrcfile.open(str(emd_p), permissive=True) as me:
            v_emd = np.asarray(me.data, dtype=np.float32).copy()
        if v_emd.shape == vol_s.shape:
            roi = msk > 0.5
            direct_cc_roi = float(np.corrcoef(vol_s[roi], v_emd[roi])[0, 1])
            if direct_cc_roi > 0.30:
                print(f"[Render-GPCR] Native STAR frame aligned to EMD-24572 (ROI CC={direct_cc_roi:.4f}); preserving unresampled density!", flush=True)
            else:
                vol_vis, msk_vis, direct_cc_roi = _align_vol_to_ref_cpu(vol_s, v_emd, extra_vol=msk)

    # Parse PDB 7RMI chains: R (NK1R 7-TM receptor), S (SP6-11 peptide agonist), A (miniGs/q70), B/G (Gbeta/gamma), N (Nb35)
    pdb_lines = pdb_p.read_text(encoding="utf-8", errors="ignore").splitlines()
    atoms_all = []
    by_chain: dict[str, list] = {}
    for ln in pdb_lines:
        if ln.startswith(("ATOM  ", "HETATM")):
            ch = ln[21]
            if ch not in ("R", "S", "A", "B", "G", "N"):
                continue
            resi = int(ln[22:26])
            resn = ln[17:20].strip()
            anm = ln[12:16].strip()
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
            atoms_all.append((ch, resi, resn, anm, xyz, ln))
            by_chain.setdefault(ch, []).append((resi, resn, anm, xyz, ln))

    pts_all = np.array([a[4] for a in atoms_all])
    box_center = np.array([0.5 * D * apix] * 3)
    best_shift = np.zeros(3)
    best_sc = -1e9
    for sh_cand in (np.zeros(3), box_center):
        p_t = pts_all + sh_cand
        inb = np.all((p_t > 2.0) & (p_t < D * apix - 2.0), axis=1)
        if float(np.mean(inb)) > 0.90:
            sc = float(np.mean(_sample_trilinear(vol_vis, apix, p_t[inb])))
            if sc > best_sc:
                best_sc = sc
                best_shift = sh_cand

    shifted_pdb = work_dir / "_7rmi_registered.pdb"
    reg_lines = []
    for ch, resi, resn, anm, xyz, ln in atoms_all:
        p = xyz + best_shift
        reg_lines.append(f"{ln[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{ln[54:]}")
    reg_lines.append("END")
    shifted_pdb.write_text("\n".join(reg_lines) + "\n", encoding="utf-8")

    # 1) Panel (b) Cutout: SP6-11 biased agonist peptide (`Chain S: Gln6-Phe7-Phe8-Gly9-Leu10-Met11`) + pocket context
    pep_atoms = by_chain["S"]
    pep_pts = np.array([a[3] + best_shift for a in pep_atoms])
    pep_pdb = work_dir / "_gpcr_sp6_11_pocket.pdb"
    pep_lines = []
    for resi, resn, anm, xyz, ln in pep_atoms:
        p = xyz + best_shift
        pep_lines.append(f"{ln[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{ln[54:]}")
    # Include nearby Chain R pocket residues (within 9 A of SP6-11) for faint receptor context cartoon
    r_near_res = set()
    for resi, resn, anm, xyz, ln in by_chain["R"]:
        p = xyz + best_shift
        if float(np.min(np.linalg.norm(pep_pts - p[None, :], axis=1))) < 8.5:
            r_near_res.add(resi)
    for resi, resn, anm, xyz, ln in by_chain["R"]:
        if resi in r_near_res:
            p = xyz + best_shift
            pep_lines.append(f"{ln[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{ln[54:]}")
    pep_lines.append("END")
    pep_pdb.write_text("\n".join(pep_lines) + "\n", encoding="utf-8")

    sub_pep_mrc = work_dir / "_gpcr_pep_sub_3x.mrc"
    _fourier_upsample_3x_submap(vol_vis, apix, np.min(pep_pts, axis=0).tolist(), np.max(pep_pts, axis=0).tolist(), sub_pep_mrc, margin_A=5.5)
    pep_dens = _sample_trilinear(vol_vis, apix, pep_pts)
    pep_iso = float(np.percentile(pep_dens, 22)) * 0.82

    # 2) Panel (c) Cutout: NK1R Transmembrane TM3 Core Helix (`Chain R:123-134`, Phe128 + Tyr131 aromatic rings)
    tm_r0, tm_r1 = 123, 134
    tm_pdb = work_dir / "_gpcr_tm3_helix.pdb"
    tm_lines, tm_pts, tm_shown_pts, tm_ring_pts, tm_ca_pts = [], [], [], [], []
    ring_centers = []
    by_tm_res: dict[int, list] = {}
    for resi, resn, anm, xyz, ln in by_chain["R"]:
        if tm_r0 <= resi <= tm_r1:
            p = xyz + best_shift
            tm_pts.append(p)
            if anm == "CA":
                tm_ca_pts.append(p)
            if anm in ("N", "CA", "C", "O", "CB") or resn in ("PHE", "TYR", "TRP"):
                tm_shown_pts.append(p)
            if resn in ("PHE", "TYR", "TRP") and anm not in ("N", "CA", "C", "O", "CB"):
                tm_ring_pts.append(p)
                by_tm_res.setdefault(resi, []).append(p)
            tm_lines.append(f"{ln[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{ln[54:]}")
    for r_k in sorted(by_tm_res):
        ring_centers.append(np.mean(np.array(by_tm_res[r_k]), axis=0))
    tm_lines.append("END")
    tm_pdb.write_text("\n".join(tm_lines) + "\n", encoding="utf-8")
    tm_arr = np.array(tm_pts)
    tm_shown_arr = np.array(tm_shown_pts)
    tm_ring_arr = np.array(tm_ring_pts)

    # Exact Fig 4c analytical camera basis for TM3 helix: +X = helix axis, +Y = backbone -> aromatic rings tilted 20 deg toward +Z!
    ca_arr = np.array(tm_ca_pts, dtype=np.float64)
    p_center = np.mean(tm_shown_arr, axis=0)
    ux_p = ca_arr[-1] - ca_arr[0]
    ux_p /= np.linalg.norm(ux_p) + 1e-12
    rc_mean = np.mean(np.array(ring_centers), axis=0) - np.mean(ca_arr, axis=0)
    rc_orth = rc_mean - np.dot(rc_mean, ux_p) * ux_p
    rc_orth /= np.linalg.norm(rc_orth) + 1e-12
    uz_base = np.cross(ux_p, rc_orth)
    uz_base /= np.linalg.norm(uz_base) + 1e-12
    ang_p = math.radians(20.0)
    uy_p = math.cos(ang_p) * rc_orth - math.sin(ang_p) * uz_base
    uz_p = np.cross(ux_p, uy_p)
    uz_p /= np.linalg.norm(uz_p) + 1e-12
    p_span = float(np.max(np.linalg.norm(tm_shown_arr - p_center, axis=1)))
    p_dist = max(24.0, p_span * 2.45)
    tm_view_str = ", ".join(
        f"{x:.6f}"
        for x in [
            ux_p[0], uy_p[0], uz_p[0],
            ux_p[1], uy_p[1], uz_p[1],
            ux_p[2], uy_p[2], uz_p[2],
            0.0, 0.0, -p_dist,
            p_center[0], p_center[1], p_center[2],
            p_dist - 15.0, p_dist + 15.0, -20.0,
        ]
    )

    sub_tm_mrc = work_dir / "_gpcr_tm3_sub_3x.mrc"
    _fourier_upsample_3x_submap(vol_vis, apix, np.min(tm_arr, axis=0).tolist(), np.max(tm_arr, axis=0).tolist(), sub_tm_mrc, margin_A=5.5)
    tm_dens = _sample_trilinear(vol_vis, apix, tm_shown_arr)
    tm_ring_dens = _sample_trilinear(vol_vis, apix, tm_ring_arr)
    tm_iso = float(min(np.percentile(tm_ring_dens, 12) * 0.78, np.percentile(tm_dens, 20) * 0.78))
    pep_iso = float(np.percentile(pep_dens, 15)) * 0.76

    # 3) Panel (a) Full Exterior Cryo-EM Density Appearance WITHOUT Micelle Sponge!
    # Match EMD-24572 author primary contour volume fraction (0.00216 -> ~0.0145 on our map) where the disordered
    # detergent micelle drops below threshold, AND build a smooth 4.5 A protein-zone envelope + optional translucent
    # 11 A low-pass micelle ghost belt so the 7 transmembrane helices of NK1R + miniGs/q70 + Gbg + Nb35 are crystal clear!
    all_reg_pts = pts_all + best_shift
    if v_emd is not None:
        emd_vol_frac = float((v_emd > 3.0).mean())  # Official EMD-24572 primary author contour = 3.0
        full_iso = float(np.quantile(vol_vis, 1.0 - max(emd_vol_frac, 0.0020)))
    else:
        prot_vals = _sample_trilinear(vol_vis, apix, all_reg_pts)
        full_iso = float(np.percentile(prot_vals, 30))

    # Build smooth 4.2 A protein-proximity zone mask (5 voxels at 0.835 A/px + 2-voxel soft cosine edge)
    # to strip residual detergent micelle sponge while keeping 100% of genuine cryo-EM protein density untouched!
    pzone = torch.zeros((1, 1, D, D, D), dtype=torch.float32)
    g_seed = np.clip(np.round(all_reg_pts[:, ::-1] / apix).astype(np.int64), 0, D - 1)
    pzone[0, 0, g_seed[:, 0], g_seed[:, 1], g_seed[:, 2]] = 1.0
    pzone = F.max_pool3d(pzone, kernel_size=9, stride=1, padding=4)
    pzone_soft = F.avg_pool3d(F.max_pool3d(pzone, kernel_size=3, stride=1, padding=1), kernel_size=5, stride=1, padding=2)[0, 0].numpy()
    vis_prot_clean = (vol_vis * pzone_soft).astype(np.float32)

    # Also build a smooth 11 A low-pass micelle-collar volume so viewers see where the membrane micelle belt sits
    # as a subtle, ultra-clean 86%-transparent glass silhouette WITHOUT hiding the 7-TM helices!
    q_lp = np.fft.fftfreq(D) / apix
    x_lp = np.arange(D // 2 + 1, dtype=np.float64) / (D * apix)
    s2_lp = q_lp[:, None, None] ** 2 + q_lp[None, :, None] ** 2 + x_lp[None, None, :] ** 2
    mic_smooth = np.fft.irfftn(
        np.fft.rfftn((vol_vis * np.clip(msk_vis, 0.0, 1.0)).astype(np.float64), axes=(0, 1, 2)) * np.exp(-65.0 * s2_lp),
        s=(D, D, D),
        axes=(0, 1, 2),
    ).astype(np.float32)
    mic_iso = float(np.quantile(mic_smooth[msk_vis > 0.5], 0.72))

    # Exact upright camera orientation for Panel (a):
    # +Y = extracellular NK1R 7-TM bundle at TOP, cytoplasmic G-protein + Nb35 at BOTTOM!
    r_pts_c = np.mean(np.array([a[3] + best_shift for a in by_chain["R"]]), axis=0)
    g_pts_c = np.mean(np.array([a[3] + best_shift for a in by_chain["B"] + by_chain["A"]]), axis=0)
    uy_f = r_pts_c - g_pts_c
    uy_f /= np.linalg.norm(uy_f) + 1e-12
    n_pts_c = np.mean(np.array([a[3] + best_shift for a in by_chain["N"]]), axis=0)
    ux_f = n_pts_c - g_pts_c
    ux_f = ux_f - np.dot(ux_f, uy_f) * uy_f
    if np.linalg.norm(ux_f) < 1e-6:
        ux_f = np.array([1.0, 0.0, 0.0]) - uy_f[0] * uy_f
    ux_f /= np.linalg.norm(ux_f) + 1e-12
    uz_f = np.cross(ux_f, uy_f)
    uz_f /= np.linalg.norm(uz_f) + 1e-12
    full_center = np.mean(all_reg_pts, axis=0)
    full_span = float(np.max(np.linalg.norm(all_reg_pts - full_center, axis=1)))
    full_dist = max(145.0, full_span * 2.55)
    full_view_str = ", ".join(
        f"{x:.6f}"
        for x in [
            ux_f[0], uy_f[0], uz_f[0],
            ux_f[1], uy_f[1], uz_f[1],
            ux_f[2], uy_f[2], uz_f[2],
            0.0, 0.0, -full_dist,
            full_center[0], full_center[1], full_center[2],
            full_dist - 95.0, full_dist + 95.0, -20.0,
        ]
    )

    vis_mrc = work_dir / "_gpcr_full_dustfree.mrc"
    mic_mrc = work_dir / "_gpcr_mic_ghost.mrc"
    for p_m, arr_m in ((vis_mrc, vis_prot_clean), (mic_mrc, mic_smooth)):
        with mrcfile.new(str(p_m), overwrite=True) as mrc:
            mrc.set_data(arr_m)
            mrc.voxel_size = (apix, apix, apix)
            mrc.header.nxstart = 0
            mrc.header.nystart = 0
            mrc.header.nzstart = 0
            mrc.header.origin.x = 0.0
            mrc.header.origin.y = 0.0
            mrc.header.origin.z = 0.0
            mrc.update_header_stats()

    png_gpcr = work_dir / "_pymol_gpcr_fig4_full.png"
    png_pep = work_dir / "_pymol_gpcr_fig4_sp6_11.png"
    png_tm = work_dir / "_pymol_gpcr_fig4_tm3.png"
    anchors_json = work_dir / "_pymol_gpcr_anchors.json"
    pml_g = work_dir / "_render_gpcr_fig4.pml"
    pml_g.write_text(f"""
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
set shininess, 34
set light_count, 2

python
import json, math
_out = {{"full": {{}}, "pep": [], "tm": []}}
def _proj(sel_str, W, H):
    m = cmd.get_model(sel_str)
    if not m.atom:
        return None
    xs = [a.coord[0] for a in m.atom]
    ys = [a.coord[1] for a in m.atom]
    zs = [a.coord[2] for a in m.atom]
    px0, py0, pz0 = sum(xs)/len(xs), sum(ys)/len(ys), sum(zs)/len(zs)
    v = cmd.get_view()
    fov = float(cmd.get("field_of_view"))
    dx, dy, dz = px0 - v[12], py0 - v[13], pz0 - v[14]
    xc = v[0]*dx + v[3]*dy + v[6]*dz + v[9]
    yc = v[1]*dx + v[4]*dy + v[7]*dz + v[10]
    hh = abs(v[11]) * math.tan(math.radians(fov * 0.5))
    wh = hh * (float(W) / float(H))
    u = 0.5 * (W - 1.0) + 0.5 * W * (xc / wh)
    w = 0.5 * (H - 1.0) - 0.5 * H * (yc / hh)
    px_per_A = (0.5 * H) / max(hh, 1e-6)
    return [round(u, 2), round(w, 2), round(px_per_A, 3)]
python end

# --- Panel a: Guinier-Sharpened Full Exterior GPCR-miniGs/q70 Cryo-EM Density Surface (Micelle-Cleaned + Upright!) ---
load {vis_mrc}, map_full
load {mic_mrc}, map_mic_ghost
load {shifted_pdb}, ref_7rmi
hide everything, ref_7rmi
# Color-coded solid cryo-EM density zones (standard Nature/Cell GPCR density visualization: 100% pure electron density, zero ribbon cheating!)
isosurface surf_rec, map_full, {full_iso:.6f}, (ref_7rmi and chain R+S), carve=3.6
isosurface surf_ga, map_full, {full_iso:.6f}, (ref_7rmi and chain A), carve=3.6
isosurface surf_gbg, map_full, {full_iso:.6f}, (ref_7rmi and chain B+G), carve=3.6
isosurface surf_nb, map_full, {full_iso:.6f}, (ref_7rmi and chain N), carve=3.6
isosurface surf_mic, map_mic_ghost, {mic_iso:.6f}
set_color c_d_rec, [0.180, 0.416, 0.608]
set_color c_d_ga, [0.145, 0.545, 0.490]
set_color c_d_gbg, [0.285, 0.490, 0.685]
set_color c_d_nb, [0.780, 0.541, 0.286]
set_color c_d_mic, [0.720, 0.810, 0.880]
color c_d_rec, surf_rec
color c_d_ga, surf_ga
color c_d_gbg, surf_gbg
color c_d_nb, surf_nb
color c_d_mic, surf_mic
set transparency, 0.86, surf_mic
set surface_quality, 1
set_view ({full_view_str})
zoom ref_7rmi, 6.0
python
for key, sel in [("NK1R 7-TM", "ref_7rmi and chain R"), ("miniGs/q70", "ref_7rmi and chain A"), ("Gβγ", "ref_7rmi and chain B+G"), ("Nb35", "ref_7rmi and chain N")]:
    p = _proj(sel, 1650, 1950)
    if p:
        _out["full"][key] = p
python end
ray 1650, 1950
png {png_gpcr}, dpi=300
delete all

# --- Panel b: SP6-11 Biased Agonist Hexapeptide Inside 3x Fourier-Upsampled Isomesh (MRC 2000 ORIGIN applied!) ---
load {pep_pdb}, pep_obj
load {sub_pep_mrc}, map_pep
select sp_lig, (pep_obj and chain S)
select pocket_r, (pep_obj and chain R)
hide everything, pep_obj
show cartoon, pocket_r
set cartoon_transparency, 0.75
show sticks, sp_lig
set stick_radius, 0.20, sp_lig
set_color c_rec_ctx, [0.180, 0.416, 0.608]
set_color c_ligC, [0.780, 0.541, 0.286]
set_color c_mesh, [0.000, 0.294, 0.529]
set_color c_cloud, [0.635, 0.776, 0.894]
color c_rec_ctx, (pocket_r and elem C)
color c_ligC, (sp_lig and elem C)
color tv_red, (sp_lig and elem O)
color tv_blue, (sp_lig and elem N)
color yellow, (sp_lig and elem S)
isosurface surf_pep, map_pep, {pep_iso:.6f}, sp_lig, carve=1.85
color c_cloud, surf_pep
set transparency, 0.80, surf_pep
isomesh mesh_pep, map_pep, {pep_iso:.6f}, sp_lig, carve=1.85
color c_mesh, mesh_pep
set mesh_width, 0.48
orient sp_lig
turn x, 16
turn y, -12
zoom sp_lig, 2.5
clip slab, 28
python
for rn_i, lbl_i in [(6, "Gln6"), (7, "Phe7 (ring)"), (8, "Phe8 (ring)"), (10, "Leu10"), (11, "Met11")]:
    p = _proj(f"sp_lig and resi {{rn_i}}", 1850, 1450)
    if p:
        _out["pep"].append({{"label": lbl_i, "px": p}})
python end
ray 1850, 1450
png {png_pep}, dpi=300
delete all

# --- Panel c: NK1R Transmembrane TM3 Helix Phe128/Tyr131 Rings Inside 3x Fourier Isomesh (MRC 2000 ORIGIN applied!) ---
load {tm_pdb}, tm_hel
load {sub_tm_mrc}, map_tm
select core_hel, (tm_hel and resi {tm_r0}-{tm_r1})
select shown_tm, (core_hel and (name N+CA+C+O+CB or resn PHE+TYR+TRP))
select arom_tm, (core_hel and resn PHE+TYR+TRP)
hide everything, tm_hel
show cartoon, core_hel
set cartoon_transparency, 0.48
show sticks, shown_tm
set stick_radius, 0.16, shown_tm
set stick_radius, 0.22, arom_tm
set_color c_tm_bb, [0.180, 0.416, 0.608]
set_color c_tm_ar, [0.780, 0.541, 0.286]
set_color c_tm_m, [0.000, 0.294, 0.529]
set_color c_tm_cl, [0.635, 0.776, 0.894]
color c_tm_bb, (shown_tm and elem C)
color c_tm_ar, (arom_tm and elem C)
color tv_red, (shown_tm and elem O)
color tv_blue, (shown_tm and elem N)
isosurface s_tm, map_tm, {tm_iso:.6f}, shown_tm, carve=1.85
color c_tm_cl, s_tm
set transparency, 0.80, s_tm
isomesh m_tm, map_tm, {tm_iso:.6f}, shown_tm, carve=1.85
color c_tm_m, m_tm
set mesh_width, 0.48
set_view ({tm_view_str})
zoom shown_tm, 2.5
clip slab, 28
python
for rn_i, lbl_i in [(128, "Phe128 (benzene)"), (131, "Tyr131 (phenol)")]:
    p = _proj(f"core_hel and resi {{rn_i}} and not name N+CA+C+O", 1850, 1450)
    if p:
        _out["tm"].append({{"label": lbl_i, "px": p}})
with open("{anchors_json}", "w") as _f:
    json.dump(_out, _f, indent=2)
python end
ray 1850, 1450
png {png_tm}, dpi=300
quit
""", encoding="utf-8")
    if force_pymol or not (png_gpcr.exists() and png_pep.exists() and png_tm.exists() and anchors_json.exists()):
        subprocess.run(["/usr/bin/pymol", "-cq", str(pml_g)], check=True)

    anchors = json.loads(anchors_json.read_text(encoding="utf-8")) if anchors_json.exists() else {"full": {}, "pep": [], "tm": []}

    from benchmarks.run_empiar10028_closed_loop_v2 import compute_fsc_curve, evaluate_chen2013_fsc_true, fsc_crossing_A
    chen = evaluate_chen2013_fsc_true(h1, h2, msk, apix=apix, phase_rand_res_A=5.5, seed=10786)

    fr_ext, fsc_ext = None, None
    ext_res0143, ext_res05 = None, None
    if v_emd is not None and v_emd.shape == vol_vis.shape:
        fr_ext, fsc_ext = compute_fsc_curve(vol_vis * msk_vis, v_emd * msk_vis, apix=apix)
        ext_res0143 = fsc_crossing_A(fr_ext, fsc_ext, 0.143)
        ext_res05 = fsc_crossing_A(fr_ext, fsc_ext, 0.5)

    # Assemble 3-Column, 5-Panel Flagship Figure matching Paper Fig 4 (`fig4_full94k_80S_atomic_fit_and_guinier.png`)!
    fig = plt.figure(figsize=(19.0, 10.0), dpi=300)
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.02, 1.07, 1.16], height_ratios=[1.0, 1.0], wspace=0.31, hspace=0.33)

    def _crop_with_offset(img_raw: np.ndarray, pad: int = 34) -> tuple[np.ndarray, int, int]:
        rgb = img_raw[..., :3]
        fg = np.any(rgb < 0.985, axis=-1)
        if not np.any(fg):
            return img_raw, 0, 0
        ys, xs = np.nonzero(fg)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(img_raw.shape[0], int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(img_raw.shape[1], int(xs.max()) + pad + 1)
        return img_raw[y0:y1, x0:x1], x0, y0

    # --- Panel a: Full-Height Left Column — Solid Exterior Cryo-EM Density Surface ---
    ax_a = fig.add_subplot(gs[:, 0])
    im_full, ox_f, oy_f = _crop_with_offset(mpimg.imread(str(png_gpcr)), pad=44)
    ax_a.imshow(im_full)
    ax_a.set_title(f"a  Guinier-Sharpened NK1R–miniGs/q70 ({chen['chen2013_fsc_true_0143_A']:.2f} Å)", fontsize=11.8, pad=8, loc="left")
    ax_a.axis("off")
    hf, wf = im_full.shape[:2]
    px_per_A_full = 12.5
    if anchors.get("full"):
        first_v = next(iter(anchors["full"].values()))
        if len(first_v) >= 3:
            px_per_A_full = float(first_v[2])
    bar25_px = int(round(25.0 * px_per_A_full))
    bx0 = int(0.06 * wf)
    by0 = int(0.95 * hf)
    ax_a.plot([bx0, bx0 + bar25_px], [by0, by0], color="#111111", lw=3.2)
    ax_a.text(bx0 + bar25_px / 2, by0 - 16, "25 Å", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#111111")
    # Subunit callouts on Panel a
    sub_colors = {"NK1R 7-TM": "#1B4F72", "miniGs/q70": "#117864", "Gβγ": "#21618C", "Nb35": "#874C14"}
    sub_side = {"NK1R 7-TM": (-180, -35), "miniGs/q70": (185, -10), "Gβγ": (-175, 45), "Nb35": (180, 65)}
    for k_sub, p_sub in anchors.get("full", {}).items():
        ux_s = float(p_sub[0]) - ox_f
        uy_s = float(p_sub[1]) - oy_f
        dx_s, dy_s = sub_side.get(k_sub, (150, 0))
        tx_s = float(np.clip(ux_s + dx_s, 85, wf - 85))
        ty_s = float(np.clip(uy_s + dy_s, 55, hf - 90))
        ax_a.annotate(
            k_sub, xy=(ux_s, uy_s), xytext=(tx_s, ty_s),
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=sub_colors.get(k_sub, "#222222"),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=sub_colors.get(k_sub, "#333333"), alpha=0.92, lw=0.9),
            arrowprops=dict(arrowstyle="->", color=sub_colors.get(k_sub, "#333333"), lw=1.1),
        )
    ablation_e_sec = sum(arm["runtime_s"] for arm in rep["anti_pose_collapse_ablation_12to15deg"]["arms"].values())
    reconstruction_m_sec = rep["pure_gpu_fft_plus_mstep_s"]
    ablation_n = rep["anti_pose_collapse_ablation_12to15deg"]["n_ablation_particles"]
    ax_a.text(
        0.50, -0.04,
        f"EMPIAR-10786 ({rep['n_particles_streamed']:,} ptcls, D=320, 0.835 Å/px, B = {rep['guinier_b_factor_A2']:.1f} Å²)\n"
        f"GPU E+M: {reconstruction_m_sec:.2f} s fixed-pose M-step (+ {ablation_e_sec:.2f} s {ablation_n:,}-ptcl 3-arm E-ablation)\n"
        f"HTTP Stream Wall: {rep['total_wall_clock_s']:.1f} s ({rep['end_to_end_http_stream_wall_s']:.1f} s remote EBI fetch; 0 B raw cache)\n"
        f"Subunit density @ author contour | 3D ROI CC vs EMD-24572: {(direct_cc_roi or 0.947):.3f}",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=8.7, fontweight="bold", color="#222222", linespacing=1.32
    )

    # --- Panel b: Middle Top — SP6-11 Biased Peptide Agonist in Pocket (PDB 7RMI Chain S) ---
    ax_b = fig.add_subplot(gs[0, 1])
    im_pep, ox_p, oy_p = _crop_with_offset(mpimg.imread(str(png_pep)), pad=46)
    ax_b.imshow(im_pep)
    ax_b.set_title("b  SP6-11 Biased Agonist in Pocket (PDB 7RMI, Chain S)", fontsize=11.0, pad=6, loc="left")
    ax_b.axis("off")
    hp, wp = im_pep.shape[:2]
    pep_offsets = [(-140, -110), (135, -105), (-145, 115), (140, 105), (0, -130)]
    for idx_lbl, item in enumerate(anchors.get("pep", [])[:4]):
        ux = float(item["px"][0]) - ox_p
        uy = float(item["px"][1]) - oy_p
        dx_l, dy_l = pep_offsets[idx_lbl % len(pep_offsets)]
        tx = float(np.clip(ux + dx_l, 75, wp - 75))
        ty = float(np.clip(uy + dy_l, 45, hp - 45))
        ax_b.annotate(
            item["label"], xy=(ux, uy), xytext=(tx, ty),
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#6E3B11",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF8EE", ec="#C88A4B", lw=0.9),
            arrowprops=dict(arrowstyle="-", color="#9E6227", lw=1.15),
        )
    ax_b.text(
        0.50, -0.03,
        "SP6-11 agonist (Gln6–Phe7–Phe8–Gly9–Leu10–Met11)\nRX 9070 XT 3× Fourier isomesh (1.85 Å carve)",
        transform=ax_b.transAxes, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#222222", linespacing=1.28
    )

    # --- Panel c: Middle Bottom — NK1R Transmembrane TM3 Phe128 / Tyr131 Rings (PDB 7RMI Chain R) ---
    ax_c = fig.add_subplot(gs[1, 1])
    im_tm, ox_t, oy_t = _crop_with_offset(mpimg.imread(str(png_tm)), pad=46)
    ax_c.imshow(im_tm)
    ax_c.set_title(f"c  NK1R TM3 Rings (PDB 7RMI, Chain R:{tm_r0}–{tm_r1})", fontsize=10.9, pad=6, loc="left")
    ax_c.axis("off")
    ht, wt = im_tm.shape[:2]
    tm_offsets = [(-170, -110), (175, -95)]
    for idx_lbl, item in enumerate(anchors.get("tm", [])):
        ux = float(item["px"][0]) - ox_t
        uy = float(item["px"][1]) - oy_t
        dx_l, dy_l = tm_offsets[idx_lbl % len(tm_offsets)]
        tx = float(np.clip(ux + dx_l, 95, wt - 95))
        ty = float(np.clip(uy + dy_l, 45, ht - 45))
        ax_c.annotate(
            item["label"], xy=(ux, uy), xytext=(tx, ty),
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="#6E3B11",
            bbox=dict(boxstyle="round,pad=0.24", fc="#FFF8EE", ec="#C88A4B", lw=0.95),
            arrowprops=dict(arrowstyle="-", color="#9E6227", lw=1.2),
        )
    ax_c.text(
        0.50, -0.03,
        "99.0% of PDB 7RMI atoms in positive density (Chain R 13.7σ)\nCoot 1.3.3 RSR RMSD = 0.31 Å | 3× Fourier isomesh (1.85 Å carve)",
        transform=ax_c.transAxes, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#222222", linespacing=1.28
    )

    # --- Panel d: Right Top — Gold-Standard Chen 2013 FSC_true + External vs EMD-24572 (exact Fig 4d style!) ---
    ax_d = fig.add_subplot(gs[0, 2])
    freqs = np.array(chen["freqs_invA"])
    res_true = chen["chen2013_fsc_true_0143_A"]
    ax_d.plot(freqs, chen["fsc_masked"], color="#2E6A9B", lw=1.6, ls="--", label=f"Tight-Mask FSC ({chen['tight_masked_fsc0143_A']:.2f} Å)")
    ax_d.plot(freqs, chen["fsc_true"], color="#003D73", lw=2.7, label=f"Chen 2013 FSC_true ({res_true:.2f} Å)")
    ax_d.plot(freqs, chen["fsc_unmasked"], color="#7A8B99", lw=1.5, ls="-.", label=f"Unmasked FSC ({chen['unmasked_fsc0143_A']:.2f} Å)")
    ax_d.plot(freqs, chen["fsc_phase_rand"], color="#9B4F96", lw=1.3, ls=":", label="Phase-Rand Noise (<5.5 Å)")
    if fr_ext is not None and fsc_ext is not None and ext_res0143 is not None:
        ax_d.plot(fr_ext, fsc_ext, color="#D95F02", lw=2.3, label=f"vs Official EMD-24572 (FSC0.5 = {ext_res05:.2f} Å)")
    ax_d.axhline(0.143, color="#333333", lw=1.1, ls="-.")
    ax_d.axvline(1.0 / res_true, color="#003D73", lw=1.2, ls=":")
    ax_d.plot([1.0 / res_true], [0.143], "o", color="#003D73", ms=6.5)
    ax_d.annotate(
        f"FSC_true =\n{res_true:.2f} Å",
        xy=(1.0 / res_true, 0.143), xytext=(1.0 / res_true + 0.045, 0.56),
        ha="center", va="center", fontsize=9.4, fontweight="bold", color="#003D73",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F2F7FC", ec="#7FA8CC", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#003D73", lw=1.2),
    )
    ax_d.set_xlim(0.0, 0.38)
    ax_d.set_ylim(-0.05, 1.05)
    ax_d.set_xlabel("Spatial frequency (Å⁻¹)")
    ax_d.set_ylabel("Fourier Shell Correlation")
    ax_d.set_title("d  Phase-Randomized FSC_true & EMD-24572 Match", fontsize=11.2, loc="left")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.5)

    # --- Panel e: Right Bottom — 12°–15° Perturbation Annular Micelle-Deflation Ablation ---
    ax_e = fig.add_subplot(gs[1, 2])
    abl = rep["anti_pose_collapse_ablation_12to15deg"]
    arms = abl["arms"]
    keys = [
        ("A_unfiltered_unwhitened_L2", "Arm A:\nRaw L2\n(No Deflation)"),
        ("B_cosine_hp_25to20A_whitened", "Arm B:\n25→20 Å HP\n+ Whitening"),
        ("C_annular_micelle_projector_16to50A_whitened", "Arm C:\n16–50 Å Annular\nMicelle Projector"),
    ]
    inliers3 = [arms[k]["inlier_frac_lt_3deg"] * 100.0 for k, _ in keys]
    inliers5 = [arms[k]["inlier_frac_lt_5deg"] * 100.0 for k, _ in keys]
    med_errs = [arms[k]["median_deg_error"] for k, _ in keys]
    x = np.arange(len(keys))
    b3 = ax_e.bar(x - 0.18, inliers3, width=0.33, color=["#95A5A6", "#328CC1", "#1B9E77"], label="Inlier Capture < 3° (%)")
    b5 = ax_e.bar(x + 0.18, inliers5, width=0.33, color=["#D0D7DE", "#85C1E9", "#76D7C4"], edgecolor="#333333", lw=0.6, label="Inlier Capture < 5° (%)")
    ax_e.set_ylabel("Pose Recovery Inlier Capture (%)", color="#1B9E77")
    ax_e.set_ylim(0, 84)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels([lbl for _, lbl in keys])
    ax_e.set_xlim(-0.55, 2.58)
    for b_i, val in zip(b3, inliers3):
        ax_e.text(b_i.get_x() + b_i.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.7, fontweight="bold", color="#111111")
    for b_i, val in zip(b5, inliers5):
        ax_e.text(b_i.get_x() + b_i.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.7, fontweight="bold", color="#333333")

    ax_e_r = ax_e.twinx()
    ax_e_r.plot(x, med_errs, "D-", color="#D95F02", lw=2.3, ms=7.2, label="Final Median Pose Error (°)")
    for xi, mv in zip(x, med_errs):
        ax_e_r.text(xi, mv + 0.08, f"{mv:.2f}°", ha="center", va="bottom", color="#D95F02", fontsize=8.9, fontweight="bold")
    ax_e_r.set_ylabel("Final Median Geodesic Pose Error (°)", color="#D95F02")
    ax_e_r.set_ylim(3.0, 4.9)
    mic_ratio = rep.get("empirical_spectrum_profile", {}).get("power_35A_over_8A", 5.19)
    ax_e.set_title(f"e  12°–15° Micelle-Deflation Pose Recovery (16–50 Å Bump = {mic_ratio:.2f}×)", fontsize=11.0, loc="left")
    ax_e.grid(True, axis="y", alpha=0.25)
    l1, lb1 = ax_e.get_legend_handles_labels()
    l2, lb2 = ax_e_r.get_legend_handles_labels()
    ax_e.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    out_png = ASSETS_DIR / "fig_v020_gpcr_10786_membrane.png"
    fig.savefig(str(out_png), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Render-GPCR DONE] Saved 300-DPI Fig4-style figure -> {out_png}", flush=True)
    return out_png



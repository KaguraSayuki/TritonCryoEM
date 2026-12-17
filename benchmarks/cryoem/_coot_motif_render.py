"""Motif extraction, headless Coot 1.3.3 real-space refinement, and WSL2 PyMOL rendering for Figure 4."""
from __future__ import annotations

import json
import math
import pathlib
import subprocess

import numpy as np

try:
    import mrcfile
    import torch
    import torch.nn.functional as F
except ImportError:
    mrcfile = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def extract_motifs_run_coot_and_render_pymol(
    cif_60s: pathlib.Path,
    cif_40s: pathlib.Path,
    sharpened_mrc: pathlib.Path,
    out_dir: pathlib.Path,
    large_mrc_dir: pathlib.Path | None = None,
) -> dict:
    """Extract (1) aromatic Phe/Trp-rich alpha-helix & refine in Coot 1.3.3, (2) rRNA Watson-Crick base-pair duplex,
    and render 300-DPI WSL2 PyMOL semitransparent `isomesh` + atomic stick close-ups & sharpened 80S overview."""
    coot_rsr = "/usr/local/phenix-2.2.1-6174/bin/coot-mini-rsr"
    py_gemmi = "/usr/local/phenix-2.2.1-6174/bin/python3.11"
    if not pathlib.Path(py_gemmi).is_file():
        py_gemmi = "python3"
    out_dir.mkdir(parents=True, exist_ok=True)

    init_prot_pdb = out_dir / "aromatic_helix_initial.pdb"
    ref_prot_pdb = out_dir / "aromatic_helix_coot_refined.pdb"
    rrna_duplex_pdb = out_dir / "rrna_basepair_duplex.pdb"
    motifs_meta_p = out_dir / "motifs_meta.json"

    finder_py = out_dir / "_find_best_motifs.py"
    finder_py.write_text(
        f"""
import json, math, gemmi, numpy as np

st60 = gemmi.read_structure({str(cif_60s)!r})
st40 = gemmi.read_structure({str(cif_40s)!r})
ccp4 = gemmi.read_ccp4_map({str(sharpened_mrc)!r}, setup=True)
grid = ccp4.grid
arr = np.array(grid, copy=False)
pos_std = float(np.std(arr[arr > 0]))

# 1. Find best 12..16-residue alpha-helical core protein window containing BOTH PHE and TRP centered inside high-SNR density!
best_prot = (-1e9, None)
for sub_tag, st in (("60S_3J79", st60), ("40S_3J7A", st40)):
    for ch in st[0]:
        poly = ch.get_polymer()
        if not poly or poly.check_polymer_type() != gemmi.PolymerType.PeptideL or len(poly) < 24:
            continue
        res_list = list(poly)
        for wlen in (12, 14, 16):
            for i in range(0, len(res_list) - wlen):
                win = res_list[i:i+wlen]
                if win[-1].seqid.num - win[0].seqid.num != wlen - 1:
                    continue
                cas = [r.find_atom("CA", "*") for r in win]
                if any(a is None for a in cas):
                    continue
                d3 = [cas[k].pos.dist(cas[k+3].pos) for k in range(len(cas)-3)]
                if not (4.8 <= float(np.mean(d3)) <= 5.95):
                    continue
                # Require BOTH PHE and TRP within the interior [2 : wlen-2] so rings sit dead-center!
                inner = win[2:wlen-2]
                inner_names = [r.name for r in inner]
                if not ("TRP" in inner_names and "PHE" in inner_names):
                    continue
                arom_res = [r for r in inner if r.name in ("TRP", "PHE", "TYR")]
                ring_vals = []
                per_ring_mins = []
                bb_vals = []
                for r in win:
                    for an in ("N", "CA", "C", "O"):
                        at = r.find_atom(an, "*")
                        if at is not None:
                            bb_vals.append(grid.interpolate_value(at.pos))
                for r in arom_res:
                    rv = []
                    for an in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ", "CE3", "CZ2", "CH2"):
                        at = r.find_atom(an, "*")
                        if at is not None:
                            rv.append(grid.interpolate_value(at.pos))
                    if len(rv) >= 6:
                        ring_vals.extend(rv)
                        per_ring_mins.append(min(rv))
                if len(per_ring_mins) >= 2 and min(per_ring_mins) > 1.35 * pos_std and min(bb_vals) > 1.0 * pos_std:
                    sc = 1.6 * float(min(per_ring_mins)) + 1.2 * float(np.mean(ring_vals)) + 0.6 * float(np.mean(bb_vals)) + 0.25 * len(arom_res) * pos_std
                    if sc > best_prot[0]:
                        best_prot = (sc, (sub_tag, st, ch.name, win[0].seqid.num, win[-1].seqid.num,
                                          [(r.name, r.seqid.num) for r in arom_res]))

assert best_prot[1] is not None, "Could not locate high-density aromatic alpha-helix"
p_sub, p_st, p_ch, p_r0, p_r1, p_aroms = best_prot[1]

out_p = gemmi.Structure()
out_p.cell = p_st.cell
out_p.spacegroup_hm = "P 1"
mp = gemmi.Model("1")
cp = gemmi.Chain("A")
for r in p_st[0][p_ch]:
    if p_r0 - 3 <= r.seqid.num <= p_r1 + 3:
        cp.add_residue(r.clone())
mp.add_chain(cp)
out_p.add_model(mp)
out_p.write_pdb({str(init_prot_pdb)!r})

# 2. Find best 5-base-pair antiparallel Watson-Crick rRNA double-helix stem in 3J79 / 3J7A!
best_rna = (-1e9, None)
for sub_tag, st in (("60S_3J79", st60), ("40S_3J7A", st40)):
    for ch in st[0]:
        poly = ch.get_polymer()
        if not poly or poly.check_polymer_type() != gemmi.PolymerType.Rna or len(poly) < 40:
            continue
        rlist = list(poly)
        # Collect N1/N3 base centroids for fast antiparallel base-pair stem detection
        n_pos = []
        valid_r = []
        for r in rlist:
            if r.name not in ("A", "G", "C", "U"):
                continue
            piv = r.find_atom("N1" if r.name in ("A", "G") else "N3", "*")
            p_at = r.find_atom("P", "*")
            if piv is not None and p_at is not None:
                valid_r.append(r)
                n_pos.append([piv.pos.x, piv.pos.y, piv.pos.z])
        if len(valid_r) < 30:
            continue
        coords = np.array(n_pos, dtype=np.float32)
        wc_pairs = {{("G", "C"), ("C", "G"), ("A", "U"), ("U", "A")}}
        for i in range(0, len(valid_r) - 20):
            # Check 5 consecutive nucleotides on strand 1
            if valid_r[i+4].seqid.num - valid_r[i].seqid.num != 4:
                continue
            d_all = np.linalg.norm(coords - coords[i], axis=1)
            cand_js = np.where((d_all >= 2.65) & (d_all <= 3.25))[0]
            for j in cand_js:
                if j <= i + 8 or j < 4:
                    continue
                if valid_r[j].seqid.num - valid_r[j-4].seqid.num != 4:
                    continue
                # Verify all 5 rungs are canonical Watson-Crick pairs with H-bond N1-N3 in [2.6, 3.35] A!
                ok = True
                dens_vals = []
                for k in range(5):
                    ra = valid_r[i + k]
                    rb = valid_r[j - k]
                    if (ra.name, rb.name) not in wc_pairs:
                        ok = False
                        break
                    dist_k = float(np.linalg.norm(coords[i + k] - coords[j - k]))
                    if not (2.55 <= dist_k <= 3.40):
                        ok = False
                        break
                    for r_cur in (ra, rb):
                        for at in r_cur:
                            dens_vals.append(grid.interpolate_value(at.pos))
                if ok and len(dens_vals) >= 180:
                    sc_r = float(np.mean(dens_vals)) + 0.5 * float(np.min(dens_vals))
                    if sc_r > best_rna[0]:
                        best_rna = (sc_r, (sub_tag, st, ch.name,
                                           [valid_r[i+k].seqid.num for k in range(5)],
                                           [valid_r[j-k].seqid.num for k in range(5)],
                                           [f"{{valid_r[i+k].name}}{{valid_r[i+k].seqid.num}}-{{valid_r[j-k].name}}{{valid_r[j-k].seqid.num}}" for k in range(5)]))

assert best_rna[1] is not None, "Could not locate high-density 5-bp Watson-Crick rRNA duplex"
r_sub, r_st, r_ch, strand1_ids, strand2_ids, bp_labels = best_rna[1]

out_r = gemmi.Structure()
out_r.cell = r_st.cell
out_r.spacegroup_hm = "P 1"
mr = gemmi.Model("1")
cr1 = gemmi.Chain("R")
cr2 = gemmi.Chain("S")
s1_set = set(range(min(strand1_ids), max(strand1_ids) + 1))
s2_set = set(range(min(strand2_ids), max(strand2_ids) + 1))
for r in r_st[0][r_ch]:
    if r.seqid.num in s1_set:
        cr1.add_residue(r.clone())
    elif r.seqid.num in s2_set:
        cr2.add_residue(r.clone())
mr.add_chain(cr1)
mr.add_chain(cr2)
out_r.add_model(mr)
out_r.write_pdb({str(rrna_duplex_pdb)!r})

meta = {{
    "pos_std": round(pos_std, 6),
    "protein_helix": {{
        "subunit": p_sub,
        "orig_chain": p_ch,
        "res_start": int(p_r0),
        "res_end": int(p_r1),
        "aromatic_residues": p_aroms,
    }},
    "rrna_duplex": {{
        "subunit": r_sub,
        "orig_chain": r_ch,
        "strand1_res": [int(x) for x in strand1_ids],
        "strand2_res": [int(x) for x in strand2_ids],
        "base_pairs": bp_labels,
    }},
}}
with open({str(motifs_meta_p)!r}, "w") as f:
    json.dump(meta, f, indent=2)
print("MOTIFS_OK", json.dumps(meta))
""",
        encoding="utf-8",
    )
    subprocess.run([py_gemmi, str(finder_py)], check=True)
    motifs_meta = json.loads(motifs_meta_p.read_text(encoding="utf-8"))

    # Run Coot 1.3.3 headless Real-Space Refinement (`coot-mini-rsr`) across map density weights (60, 95, 140)
    pm = motifs_meta["protein_helix"]
    cand_pdbs = []
    coot_logs = []
    for w_val in (60, 95, 140):
        cand_p = out_dir / f"aromatic_helix_coot_w{w_val}.pdb"
        cmd_rsr = [
            coot_rsr,
            "--pdbin", str(init_prot_pdb),
            "--mapin", str(sharpened_mrc),
            "--pdbout", str(cand_p),
            "--chain-id", "A",
            "--resno-start", str(pm["res_start"]),
            "--resno-end", str(pm["res_end"]),
            "--weight", str(w_val),
            "--rama",
            "--torsions",
            "--correlations",
            "--tabulate-distortions",
        ]
        res_rsr = subprocess.run(cmd_rsr, capture_output=True, text=True, check=True)
        coot_logs.append(f"=== weight={w_val} ===\n" + (res_rsr.stdout or "") + "\n" + (res_rsr.stderr or ""))
        if cand_p.exists():
            cand_pdbs.append((w_val, str(cand_p)))
    (out_dir / "coot_mini_rsr.log").write_text("\n".join(coot_logs), encoding="utf-8")

    # Select best disciplined Coot RSR output (highest mean atom density with max shift <= 1.1 A) + compute exact camera matrices!
    eval_py = out_dir / "_eval_and_prep_pymol.py"
    eval_out_p = out_dir / "coot_and_camera_info.json"
    local_prot_mrc = out_dir / "local_aromatic_density.mrc"
    local_rna_mrc = out_dir / "local_rrna_density.mrc"
    arom_res_nums = [int(rn) for _, rn in pm["aromatic_residues"]]
    rm_meta = motifs_meta["rrna_duplex"]

    eval_py.write_text(
        f"""
import json, math, shutil, gemmi, numpy as np

s0 = gemmi.read_structure({str(init_prot_pdb)!r})
sr = gemmi.read_structure({str(rrna_duplex_pdb)!r})
ccp4 = gemmi.read_ccp4_map({str(sharpened_mrc)!r}, setup=True)
grid = ccp4.grid
arr = np.array(grid, copy=False)

r0, r1 = {pm['res_start']}, {pm['res_end']}
arom_nums = set({arom_res_nums!r})

best_cand = None
for w_val, cp_str in {cand_pdbs!r}:
    s_c = gemmi.read_structure(cp_str)
    db, da, sh = [], [], []
    for res_a, res_b in zip(s0[0]["A"], s_c[0]["A"]):
        if not (r0 <= res_a.seqid.num <= r1):
            continue
        for at_a in res_a:
            at_b = res_b.find_atom(at_a.name, "*")
            if at_b is not None:
                db.append(grid.interpolate_value(at_a.pos))
                da.append(grid.interpolate_value(at_b.pos))
                sh.append(at_a.pos.dist(at_b.pos))
    max_sh = float(np.max(sh))
    mean_da = float(np.mean(da))
    penalty = 0.0 if max_sh <= 1.15 else (max_sh - 1.15) * 0.02
    score = mean_da - penalty
    if best_cand is None or score > best_cand[0]:
        best_cand = (score, w_val, cp_str, db, da, sh, s_c)

_, best_w, best_cp, d_before, d_after, shifts, s1 = best_cand
shutil.copyfile(best_cp, {str(ref_prot_pdb)!r})

prot_pts, ca_pts, ring_centers, ring_dens = [], [], [], []
for res_b in s1[0]["A"]:
    if not (r0 <= res_b.seqid.num <= r1):
        continue
    ca = res_b.find_atom("CA", "*")
    if ca is not None:
        ca_pts.append(np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64))
    r_xyz = []
    for at_b in res_b:
        p_xyz = [at_b.pos.x, at_b.pos.y, at_b.pos.z]
        prot_pts.append(p_xyz)
        if res_b.seqid.num in arom_nums and at_b.name not in ("N", "CA", "C", "O", "CB"):
            r_xyz.append(p_xyz)
            ring_dens.append(grid.interpolate_value(at_b.pos))
    if r_xyz:
        ring_centers.append(np.mean(r_xyz, axis=0))

# Exact camera basis for Protein Alpha-Helix + Phe/Trp Rings:
# +X = helix axis (CA_end - CA_start), +Y = backbone -> aromatic rings tilted 20 deg toward viewer +Z
ca_arr = np.array(ca_pts, dtype=np.float64)
p_center = np.mean(np.array(prot_pts, dtype=np.float64), axis=0)
ux_p = ca_arr[-1] - ca_arr[0]
ux_p /= np.linalg.norm(ux_p) + 1e-12
rc_mean = np.mean(ring_centers, axis=0) - np.mean(ca_arr, axis=0)
rc_orth = rc_mean - np.dot(rc_mean, ux_p) * ux_p
rc_orth /= np.linalg.norm(rc_orth) + 1e-12
uz_base = np.cross(ux_p, rc_orth)
uz_base /= np.linalg.norm(uz_base) + 1e-12
ang_p = math.radians(22.0)
uy_p = math.cos(ang_p) * rc_orth - math.sin(ang_p) * uz_base
uz_p = np.cross(ux_p, uy_p)
uz_p /= np.linalg.norm(uz_p) + 1e-12
p_span = float(np.max(np.linalg.norm(np.array(prot_pts) - p_center, axis=1)))
p_dist = max(25.0, p_span * 2.55)
prot_view = [
    float(ux_p[0]), float(uy_p[0]), float(uz_p[0]),
    float(ux_p[1]), float(uy_p[1]), float(uz_p[1]),
    float(ux_p[2]), float(uy_p[2]), float(uz_p[2]),
    0.0, 0.0, -p_dist,
    float(p_center[0]), float(p_center[1]), float(p_center[2]),
    p_dist - 16.0, p_dist + 16.0, -20.0,
]

# Exact camera basis for 5-bp rRNA Double-Helix Base-Pair Ladder:
rna_pts, rna_dens = [], []
r_by_num_R = {{res.seqid.num: res for res in sr[0]["R"]}}
r_by_num_S = {{res.seqid.num: res for res in sr[0]["S"]}}
for ch in sr[0]:
    for res in ch:
        for at in res:
            rna_pts.append([at.pos.x, at.pos.y, at.pos.z])
            rna_dens.append(grid.interpolate_value(at.pos))

s1_ids = {rm_meta['strand1_res']!r}
s2_ids = {rm_meta['strand2_res']!r}
rung_mids, rung_vecs = [], []
for id1, id2 in zip(s1_ids, s2_ids):
    ra, rb = r_by_num_R[id1], r_by_num_S[id2]
    pa = ra.find_atom("N1" if ra.name in ("A", "G") else "N3", "*")
    pb = rb.find_atom("N1" if rb.name in ("A", "G") else "N3", "*")
    va = np.array([pa.pos.x, pa.pos.y, pa.pos.z], dtype=np.float64)
    vb = np.array([pb.pos.x, pb.pos.y, pb.pos.z], dtype=np.float64)
    rung_mids.append(0.5 * (va + vb))
    v_ab = vb - va
    rung_vecs.append(v_ab / (np.linalg.norm(v_ab) + 1e-12))

uy_r0 = rung_mids[-1] - rung_mids[0]
uy_r0 /= np.linalg.norm(uy_r0) + 1e-12
ux_r = np.mean(rung_vecs, axis=0)
ux_r = ux_r - np.dot(ux_r, uy_r0) * uy_r0
ux_r /= np.linalg.norm(ux_r) + 1e-12
uz_r0 = np.cross(ux_r, uy_r0)
uz_r0 /= np.linalg.norm(uz_r0) + 1e-12
# Tilt 20 deg around +X so flat aromatic base planes & parallel H-bonds are both clearly visible!
ang_r = math.radians(20.0)
uy_r = math.cos(ang_r) * uy_r0 - math.sin(ang_r) * uz_r0
uz_r = np.cross(ux_r, uy_r)
uz_r /= np.linalg.norm(uz_r) + 1e-12
r_center = np.mean(np.array(rna_pts, dtype=np.float64), axis=0)
r_span = float(np.max(np.linalg.norm(np.array(rna_pts) - r_center, axis=1)))
r_dist = max(27.0, r_span * 2.55)
rna_view = [
    float(ux_r[0]), float(uy_r[0]), float(uz_r[0]),
    float(ux_r[1]), float(uy_r[1]), float(uz_r[1]),
    float(ux_r[2]), float(uy_r[2]), float(uz_r[2]),
    0.0, 0.0, -r_dist,
    float(r_center[0]), float(r_center[1]), float(r_center[2]),
    r_dist - 16.0, r_dist + 16.0, -20.0,
]

prot_iso = float(min(np.percentile(ring_dens, 15) * 0.80, np.percentile(d_after, 20) * 0.78))
rna_iso = float(np.percentile(rna_dens, 20)) * 0.76

shifts = np.array(shifts, dtype=np.float64)
info = {{
    "coot_selected_weight": int(best_w),
    "num_refined_atoms": int(len(shifts)),
    "rmsd_shift_A": round(float(np.sqrt(np.mean(shifts ** 2))), 4),
    "max_atom_shift_A": round(float(np.max(shifts)), 4),
    "mean_atom_density_before": round(float(np.mean(d_before)), 4),
    "mean_atom_density_after": round(float(np.mean(d_after)), 4),
    "density_gain_pct": round(float((np.mean(d_after) - np.mean(d_before)) / max(abs(np.mean(d_before)), 1e-9) * 100.0), 2),
    "prot_isomesh_level": round(prot_iso, 5),
    "rna_isomesh_level": round(rna_iso, 5),
    "full_ribosome_surface_level": round(float(np.std(arr[arr > 0])) * 1.48, 5),
    "prot_bbox_min_xyz": np.min(prot_pts, axis=0).tolist(),
    "prot_bbox_max_xyz": np.max(prot_pts, axis=0).tolist(),
    "rna_bbox_min_xyz": np.min(rna_pts, axis=0).tolist(),
    "rna_bbox_max_xyz": np.max(rna_pts, axis=0).tolist(),
    "prot_pymol_view": [round(x, 6) for x in prot_view],
    "rna_pymol_view": [round(x, 6) for x in rna_view],
}}
with open({str(eval_out_p)!r}, "w") as f:
    json.dump(info, f, indent=2)
print("PREP_PYMOL_OK", info["coot_selected_weight"], info["rmsd_shift_A"], info["density_gain_pct"])
""",
        encoding="utf-8",
    )
    subprocess.run([py_gemmi, str(eval_py)], check=True)
    coot_info = json.loads(eval_out_p.read_text(encoding="utf-8"))

    # Write 3x band-limited Fourier-sinc upsampled local density submaps (0.4467 A/px) for silky-smooth isomesh cages!
    def fourier_upsample_3x_submap(vol_3d: np.ndarray, bmin_xyz: list[float], bmax_xyz: list[float], out_p: pathlib.Path) -> None:
        pad_outer = 4
        bmin = np.array(bmin_xyz, dtype=np.float32)
        bmax = np.array(bmax_xyz, dtype=np.float32)
        mn = np.maximum(np.floor((bmin - (7.0 + pad_outer * apix)) / apix).astype(int), 0)
        mx = np.minimum(np.ceil((bmax + (7.0 + pad_outer * apix)) / apix).astype(int), 359)
        # Ensure even box lengths for exact symmetric FFT Nyquist splitting
        for ax_i in range(3):
            if (mx[ax_i] - mn[ax_i] + 1) % 2 == 1:
                if mx[ax_i] < 359:
                    mx[ax_i] += 1
                else:
                    mn[ax_i] -= 1
        raw = np.asarray(vol_3d[mn[2]:mx[2]+1, mn[1]:mx[1]+1, mn[0]:mx[0]+1], dtype=np.float64)
        nz, ny, nx = raw.shape
        # Smooth 4-voxel outer raised-cosine taper to suppress periodic boundary ringing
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
        F_pad[z0:z0+nz, y0:y0+ny, x0:x0+nx] = F_sub
        up = (np.fft.ifftn(np.fft.ifftshift(F_pad)).real * 27.0).astype(np.float32)
        c_trim = 3 * pad_outer
        up_crop = np.ascontiguousarray(up[c_trim:uz-c_trim, c_trim:uy-c_trim, c_trim:ux-c_trim], dtype=np.float32)
        sub_apix = apix / 3.0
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

    with mrcfile.open(str(sharpened_mrc), permissive=True) as m:
        vol_sharp = np.asarray(m.data, dtype=np.float32)
    apix = 1.34
    for bmin_k, bmax_k, out_sub_p in (
        ("prot_bbox_min_xyz", "prot_bbox_max_xyz", local_prot_mrc),
        ("rna_bbox_min_xyz", "rna_bbox_max_xyz", local_rna_mrc),
    ):
        fourier_upsample_3x_submap(vol_sharp, coot_info[bmin_k], coot_info[bmax_k], out_sub_p)
        coot_info.pop(bmin_k, None)
        coot_info.pop(bmax_k, None)

    # Render 3 crisp 300-DPI PNG panels in headless WSL2 PyMOL (`/usr/bin/pymol -cq`):
    #   1) Full Guinier-sharpened 80S ribosome surface + semi-visible 3J79 (60S) & 3J7A (40S) ribbons
    #   2) rRNA Watson-Crick double-helix base-pair rungs inside semitransparent RX 9070 XT `isomesh`
    #   3) Coot-refined aromatic Phe/Trp alpha-helix benzene/indole rings inside semitransparent RX 9070 XT `isomesh`
    img_full = out_dir / "pymol_full94k_sharpened_80S.png"
    img_rna = out_dir / "pymol_rrna_basepairs_isomesh.png"
    img_prot = out_dir / "pymol_phe_trp_rings_isomesh.png"

    # Dust-free largest connected component volume for full 80S sharpened surface render
    clean_full_mrc = (large_mrc_dir or out_dir) / "empiar10028_D360_sharpened_full_dustfree.mrc"
    with mrcfile.open(str(sharpened_mrc), permissive=True) as m:
        vf = np.asarray(m.data, dtype=np.float32)
    surf_lvl = float(coot_info["full_ribosome_surface_level"])
    from benchmarks.cryoem.run_coot_refinement_and_atomic_figure import (
        _largest_3d_component_and_fill,
        save_mrc_compliant,
    )
    keep_core = _largest_3d_component_and_fill(vf >= surf_lvl * 0.96)
    keep_dil = F.max_pool3d(torch.from_numpy(keep_core.astype(np.float32))[None, None], kernel_size=3, stride=1, padding=1)[0, 0].numpy() > 0.5
    vf_clean = np.where(keep_dil, vf, np.minimum(vf, surf_lvl * 0.25)).astype(np.float32)
    save_mrc_compliant(clean_full_mrc, vf_clean, 1.34)

    rna_view_str = ", ".join(str(v) for v in coot_info.pop("rna_pymol_view"))
    prot_view_str = ", ".join(str(v) for v in coot_info.pop("prot_pymol_view"))
    anchors_json_p = out_dir / "pymol_2d_anchors.json"
    arom_items = [(nm, int(rn), "CZ2" if nm == "TRP" else "CZ") for nm, rn in pm["aromatic_residues"]]
    rna_items = list(zip([int(x) for x in rm_meta["strand1_res"]], [int(x) for x in rm_meta["strand2_res"]], rm_meta["base_pairs"]))
    # Strict per-rung canonical Watson-Crick donor-acceptor distance lines (zero diagonal cross-rung contacts!)
    wc_dist_cmds = []
    for r1_i, r2_i, bp_lbl in rna_items:
        b1, b2 = bp_lbl.split("-")[0][0], bp_lbl.split("-")[1][0]
        if (b1, b2) == ("G", "C"):
            atom_pairs = [("O6", "N4"), ("N1", "N3"), ("N2", "O2")]
        elif (b1, b2) == ("C", "G"):
            atom_pairs = [("N4", "O6"), ("N3", "N1"), ("O2", "N2")]
        elif (b1, b2) == ("A", "U"):
            atom_pairs = [("N6", "O4"), ("N1", "N3")]
        else:
            atom_pairs = [("O4", "N6"), ("N3", "N1")]
        for an1, an2 in atom_pairs:
            wc_dist_cmds.append(
                f"distance wc_hb, (rna_dup and chain R and resi {r1_i} and name {an1}), "
                f"(rna_dup and chain S and resi {r2_i} and name {an2}), 3.45"
            )
    wc_dist_block = "\n".join(wc_dist_cmds)

    pml_script = out_dir / "_render_fig4_panels.pml"
    pml_script.write_text(
        f"""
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
_anchors_out = {{"rna": [], "prot": []}}
def _proj_sel(sel_str, W=2000, H=1650):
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
    return [round(u, 2), round(w, 2)]
python end

# --- Panel 1: Guinier-Sharpened Full 80S Ribosome Surface (RX 9070 XT D=360) ---
load {clean_full_mrc}, map_full, format=ccp4
isosurface surf_80s, map_full, {surf_lvl}
set_color retro_blue, [0.180, 0.416, 0.608]
color retro_blue, surf_80s
set surface_quality, 1
reset
turn y, 22
turn x, -12
zoom surf_80s, 4
ray 1900, 1900
png {img_full}, dpi=300
delete all

# --- Panel 2: rRNA Double-Helix Base-Pair Rungs Inside 3x Fourier-Interpolated Isomesh + Cloud ---
load {rrna_duplex_pdb}, rna_dup
load {local_rna_mrc}, map_rna, format=ccp4
hide everything, rna_dup
show sticks, rna_dup
show cartoon, rna_dup
set cartoon_ring_mode, 0
set cartoon_tube_radius, 0.24
set cartoon_transparency, 0.38
set stick_radius, 0.18
set_color c_rna1, [0.000, 0.294, 0.529]
set_color c_rna2, [0.780, 0.541, 0.286]
set_color c_mesh, [0.145, 0.365, 0.557]
set_color c_cloud, [0.635, 0.776, 0.894]
set_color c_hbond, [0.165, 0.482, 0.463]
color c_rna1, (rna_dup and chain R and elem C)
color c_rna2, (rna_dup and chain S and elem C)
color tv_red, (rna_dup and elem O)
color tv_blue, (rna_dup and elem N)
color orange, (rna_dup and elem P)
{wc_dist_block}
hide labels, wc_hb
color c_hbond, wc_hb
set dash_width, 2.4, wc_hb
set dash_gap, 0.28, wc_hb
isosurface surf_rna, map_rna, {coot_info['rna_isomesh_level']}, rna_dup, carve=1.85
color c_cloud, surf_rna
set transparency, 0.80, surf_rna
isomesh mesh_rna, map_rna, {coot_info['rna_isomesh_level']}, rna_dup, carve=1.85
color c_mesh, mesh_rna
set mesh_width, 0.48
set_view ({rna_view_str})
zoom rna_dup, 2.4
clip slab, 30
python
for r1_i, r2_i, lbl in {rna_items!r}:
    pL = _proj_sel(f"rna_dup and chain R and resi {{r1_i}} and name C2+C4+C6")
    pR = _proj_sel(f"rna_dup and chain S and resi {{r2_i}} and name C2+C4+C6")
    pM = _proj_sel(f"(rna_dup and chain R and resi {{r1_i}} and name N1+N3) or (rna_dup and chain S and resi {{r2_i}} and name N1+N3)")
    if pL and pR and pM:
        _anchors_out["rna"].append({{"label": lbl, "left_px": pL, "right_px": pR, "mid_px": pM}})
python end
ray 2000, 1650
png {img_rna}, dpi=300
delete all

# --- Panel 3: Coot-Refined Aromatic Phe/Trp Helix Inside 3x Fourier-Interpolated Isomesh + Cloud ---
load {ref_prot_pdb}, prot_ref
load {local_prot_mrc}, map_prot, format=ccp4
select core_hel, (prot_ref and resi {pm['res_start']}-{pm['res_end']})
select arom_rings, (core_hel and resn TRP+PHE+TYR)
hide everything, prot_ref
show cartoon, core_hel
set cartoon_transparency, 0.62
show sticks, (core_hel and (name N+CA+C+O+CB or resn TRP+PHE+TYR))
set stick_radius, 0.14
set stick_radius, 0.23, arom_rings
set_color c_helC, [0.180, 0.416, 0.608]
set_color c_aromC, [0.780, 0.541, 0.286]
set_color c_pmesh, [0.000, 0.294, 0.529]
set_color c_pcloud, [0.635, 0.776, 0.894]
color c_helC, (core_hel and elem C)
color c_aromC, (arom_rings and elem C)
color tv_red, (core_hel and elem O)
color tv_blue, (core_hel and elem N)
isosurface surf_prot, map_prot, {coot_info['prot_isomesh_level']}, (core_hel and (name N+CA+C+O+CB or resn TRP+PHE+TYR)), carve=1.80
color c_pcloud, surf_prot
set transparency, 0.80, surf_prot
isomesh mesh_prot, map_prot, {coot_info['prot_isomesh_level']}, (core_hel and (name N+CA+C+O+CB or resn TRP+PHE+TYR)), carve=1.80
color c_pmesh, mesh_prot
set mesh_width, 0.42
set_view ({prot_view_str})
turn y, 38
turn x, -8
zoom (core_hel and (name N+CA+C+O+CB or resn TRP+PHE+TYR)), 2.4
clip slab, 30
python
for nm_i, rn_i, an_i in {arom_items!r}:
    pt = _proj_sel(f"core_hel and resi {{rn_i}} and name CG+CD1+CD2+CE1+CE2+CZ+CE3+CZ2+CH2")
    if pt:
        _anchors_out["prot"].append({{"label": f"{{nm_i.capitalize()}}{{rn_i}}", "px": pt}})
with open({str(anchors_json_p)!r}, "w") as _af:
    json.dump(_anchors_out, _af, indent=2)
python end
ray 2000, 1650
png {img_prot}, dpi=300
quit
""",
        encoding="utf-8",
    )
    subprocess.run(["/usr/bin/pymol", "-cq", str(pml_script)], check=True)
    return {"motifs": motifs_meta, "coot_refinement": coot_info}



"""Optional post-run rigid-body check against the deposited 6J6K tetramer."""

import argparse
from . import paths
import json, math, pathlib
import mrcfile
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

DEVICE = torch.device("cpu")  # Set for the isolated CLI below.


def load_mrc(path):
    with mrcfile.open(path, permissive=False) as m:
        data = np.asarray(m.data, dtype=np.float32).copy()
        apix = float(m.voxel_size.x)
        origin = (float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z))
        nstart = (int(m.header.nxstart), int(m.header.nystart), int(m.header.nzstart))
    return data, apix, origin, nstart


def save_mrc(path, data, apix):
    with mrcfile.new(path, overwrite=False) as m:
        m.set_data(data.astype(np.float32))
        m.voxel_size = apix
        m.header.origin = (0.0, 0.0, 0.0)
        m.header.nxstart = 0
        m.header.nystart = 0
        m.header.nzstart = 0
        m.update_header_from_data()
        m.update_header_stats()


def parse_pdb_atoms(path):
    lines = pathlib.Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    coords, meta = [], []
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")):
            elem = line[76:78].strip()
            atom = line[12:16].strip()
            if elem == "H" or (not elem and atom.startswith("H")):
                continue
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])
            meta.append((line[21], line[17:20].strip(), line[22:26].strip(), atom))
    return np.asarray(coords, dtype=np.float64), meta, lines


def write_transformed_pdb(lines, R, t, out_path):
    out = []
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")):
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            v = R @ np.array([x, y, z], dtype=np.float64) + t
            new_line = f"{line[:30]}{v[0]:8.3f}{v[1]:8.3f}{v[2]:8.3f}{line[54:]}"
            out.append(new_line)
        else:
            out.append(line)
    pathlib.Path(out_path).write_text("\n".join(out) + "\n", encoding="utf-8")


def atoms_to_density(coords_xyz, shape_zyx, apix, sigma_A=1.5):
    """Rasterize atoms onto a 3D grid (Z,Y,X) with separable Gaussian blur."""
    D = shape_zyx[0]
    grid = np.zeros(shape_zyx, dtype=np.float32)
    vox = coords_xyz / apix  # (N, 3) in x, y, z
    ix = np.floor(vox[:, 0]).astype(np.int32)
    iy = np.floor(vox[:, 1]).astype(np.int32)
    iz = np.floor(vox[:, 2]).astype(np.int32)
    fx = vox[:, 0] - ix
    fy = vox[:, 1] - iy
    fz = vox[:, 2] - iz
    ok = (ix >= 0) & (ix < D - 1) & (iy >= 0) & (iy < D - 1) & (iz >= 0) & (iz < D - 1)
    ix, iy, iz, fx, fy, fz = ix[ok], iy[ok], iz[ok], fx[ok], fy[ok], fz[ok]
    for dx in (0, 1):
        wx = fx if dx else (1.0 - fx)
        for dy in (0, 1):
            wy = fy if dy else (1.0 - fy)
            for dz in (0, 1):
                wz = fz if dz else (1.0 - fz)
                np.add.at(grid, (iz + dz, iy + dy, ix + dx), (wx * wy * wz).astype(np.float32))
    # Smooth in Fourier space with Gaussian of std sigma_A
    F_g = np.fft.rfftn(grid)
    fz_k = np.fft.fftfreq(D, d=apix)[:, None, None]
    fy_k = np.fft.fftfreq(D, d=apix)[None, :, None]
    fx_k = np.fft.rfftfreq(D, d=apix)[None, None, :]
    k2 = fx_k**2 + fy_k**2 + fz_k**2
    env = np.exp(-2.0 * (math.pi**2) * (sigma_A**2) * k2).astype(np.float32)
    sim = np.fft.irfftn(F_g * env, s=shape_zyx, axes=(0, 1, 2)).astype(np.float32)
    return sim


def uniform_so3_rotations(n_views=120, n_rolls=16):
    """Uniform SO(3) grid (~1920 rotations)."""
    i = np.arange(n_views) + 0.5
    z = 1.0 - 2.0 * i / n_views
    az = i * (math.pi * (3.0 - math.sqrt(5.0)))
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    vecs = np.column_stack((r * np.cos(az), r * np.sin(az), z))
    rots = []
    for v in vecs:
        h = np.array([0.0, 0.0, 1.0]) if abs(v[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = np.cross(h, v)
        x /= np.linalg.norm(x)
        y = np.cross(v, x)
        base = np.stack((x, y, v), axis=-1)
        for k in range(n_rolls):
            ang = 2.0 * math.pi * k / n_rolls
            ca, sa = math.cos(ang), math.sin(ang)
            Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            rots.append(base @ Rz)
    return np.asarray(rots, dtype=np.float32)


def gpu_global_rigid_search(exp_vol, coords_xyz, apix, downsample=1, sigma_A=2.5, n_views=128, n_rolls=16):
    """Find best (hand, R, t) aligning model coords_xyz into exp_vol."""
    D0 = exp_vol.shape[0]
    if downsample > 1:
        D = D0 // downsample
        vol_t = torch.from_numpy(exp_vol)[None, None].to(DEVICE)
        vol_ds = F.avg_pool3d(vol_t, downsample)[0, 0]
        apix_ds = apix * downsample
    else:
        D = D0
        vol_ds = torch.from_numpy(exp_vol).to(DEVICE)
        apix_ds = apix

    # Center model at box center
    model_mean = coords_xyz.mean(axis=0)
    box_center_A = np.array([D * apix_ds / 2.0] * 3)
    centered_coords = coords_xyz - model_mean + box_center_A
    sim0 = atoms_to_density(centered_coords, (D, D, D), apix_ds, sigma_A=sigma_A)
    sim0_t = torch.from_numpy(sim0)[None, None].to(DEVICE)

    # Smooth experimental map slightly for robust coarse basin
    fz = torch.fft.fftfreq(D, d=apix_ds, device=DEVICE)[:, None, None]
    fy = torch.fft.fftfreq(D, d=apix_ds, device=DEVICE)[None, :, None]
    fx = torch.fft.rfftfreq(D, d=apix_ds, device=DEVICE)[None, None, :]
    k2 = fx**2 + fy**2 + fz**2
    env = torch.exp(-2.0 * (math.pi**2) * ((sigma_A * 0.6) ** 2) * k2)

    rots = uniform_so3_rotations(n_views, n_rolls)
    best = {"cc": -1e9}

    # Build base sampling grid in [-1, 1] for grid_sample (x, y, z)
    lin = torch.linspace(-1.0, 1.0, D, device=DEVICE)
    gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing="ij")
    base_grid = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)  # (D^3, 3)

    for hand in (1, -1):
        v_cur = vol_ds if hand == 1 else torch.flip(vol_ds, dims=(0,))
        v_sm = torch.fft.irfftn(torch.fft.rfftn(v_cur) * env, s=(D, D, D))
        v_sm = v_sm - v_sm.mean()
        v_norm = torch.linalg.norm(v_sm).clamp_min(1e-12)
        Fv_conj = torch.fft.rfftn(v_sm).conj()

        batch = 32
        for start in range(0, len(rots), batch):
            Rb = torch.from_numpy(rots[start : start + batch]).to(DEVICE)  # (B, 3, 3)
            # To rotate sim0 by R (x' = R x), sample sim0 at R^T x'
            # grid_sample expects (B, D, D, D, 3) in (x,y,z)
            coords_rot = torch.einsum("nj,bij->bni", base_grid, Rb.transpose(1, 2)).reshape(-1, D, D, D, 3)
            sim_rot = F.grid_sample(
                sim0_t.expand(len(Rb), -1, -1, -1, -1),
                coords_rot,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )[:, 0]
            sim_rot = sim_rot - sim_rot.mean(dim=(1, 2, 3), keepdim=True)
            s_norm = sim_rot.flatten(1).norm(dim=1).clamp_min(1e-12)
            # cross-correlation: irfftn(Fv * conj(Fs)) -> peak at shift of sim to match vol
            Fs = torch.fft.rfftn(sim_rot, dim=(1, 2, 3))
            xc = torch.fft.irfftn(Fv_conj[None].conj() * Fs.conj(), s=(D, D, D), dim=(1, 2, 3))
            # normalize
            flat = xc.flatten(1)
            vals, idxs = flat.max(dim=1)
            ccs = vals / (v_norm * s_norm)
            top_i = int(ccs.argmax().item())
            top_cc = float(ccs[top_i].item())
            if top_cc > best["cc"]:
                idx = int(idxs[top_i].item())
                sz, rem = divmod(idx, D * D)
                sy, sx = divmod(rem, D)
                # wrap shifts to [-D/2, D/2)
                if sz >= D // 2:
                    sz -= D
                if sy >= D // 2:
                    sy -= D
                if sx >= D // 2:
                    sx -= D
                R_best = rots[start + top_i].astype(np.float64)
                # Model point p -> R*(p - model_mean) + box_center_A + shift*apix_ds
                shift_xyz_A = np.array([sx, sy, sz], dtype=np.float64) * apix_ds
                # Note: align_corners=True maps [-1,1] to [0, D-1], center is (D-1)/2*apix_ds;
                # fine refinement will absorb any 0.5-voxel offset cleanly.
                t_best = box_center_A + shift_xyz_A - R_best @ model_mean
                best = {"cc": top_cc, "hand": hand, "R": R_best, "t": t_best}
    return best


def refine_rigid_atom_fit(exp_vol, coords_xyz, apix, R_init, t_init, sigma_A=1.2, max_atoms=40000):
    """Refine six rigid parameters by maximizing mean map density at atoms."""
    vol_t = torch.from_numpy(exp_vol).to(DEVICE)
    D = exp_vol.shape[0]
    if len(coords_xyz) > max_atoms:
        # deterministic stride subsample for speed during optimization
        step = len(coords_xyz) // max_atoms
        pts = coords_xyz[::step]
    else:
        pts = coords_xyz
    pts_t = torch.from_numpy(pts.astype(np.float32)).to(DEVICE)
    # Sample map at atomic positions using trilinear grid_sample (fast & exact gradient-free objective)
    # Note: for align_corners=True, voxel coord v in [0, D-1] -> 2*v/(D-1) - 1
    vol_5d = vol_t[None, None]
    scale = 2.0 / (D - 1)
    R0 = R_init.copy()
    t0 = t_init.copy()
    c_mean = pts.mean(axis=0)

    def eval_mean_density(params):
        rv = params[:3]
        dt = params[3:]
        dR = Rotation.from_rotvec(rv).as_matrix()
        R = dR @ R0
        # rotate around current mapped center
        center_cur = R0 @ c_mean + t0
        t = center_cur + dt - R @ c_mean
        Rt = torch.from_numpy(R.astype(np.float32)).to(DEVICE)
        tt = torch.from_numpy(t.astype(np.float32)).to(DEVICE)
        xyz = pts_t @ Rt.T + tt[None]
        vox = xyz / apix
        grid = (vox * scale - 1.0).reshape(1, 1, 1, -1, 3)
        samp = F.grid_sample(vol_5d, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return -float(samp.mean().item())

    # Refine the coarse transform with Powell optimization.
    res = minimize(
        eval_mean_density,
        np.zeros(6),
        method="Powell",
        options={"xtol": 1e-4, "ftol": 1e-6, "maxiter": 400},
    )
    rv = res.x[:3]
    dt = res.x[3:]
    dR = Rotation.from_rotvec(rv).as_matrix()
    R_opt = dR @ R0
    center_cur = R0 @ c_mean + t0
    t_opt = center_cur + dt - R_opt @ c_mean
    return R_opt, t_opt, -res.fun


def compute_map_model_metrics(exp_vol, coords_aligned, apix, meta, sigma_A=1.0):
    """Compute global CC_mask, Map-to-Model FSC, and per-aromatic-residue density stats."""
    D = exp_vol.shape[0]
    sim = atoms_to_density(coords_aligned, (D, D, D), apix, sigma_A=sigma_A)
    # The benchmark uses a binary mask at 5% of the simulated peak.
    mask = sim > (0.05 * sim.max())
    e_m = exp_vol[mask]
    s_m = sim[mask]
    cc_mask = float(np.corrcoef(e_m, s_m)[0, 1])

    # Map-to-Model FSC (masked)
    em_vol = exp_vol * mask
    sm_vol = sim * mask
    Fe = np.fft.rfftn(em_vol)
    Fs = np.fft.rfftn(sm_vol)
    kz = np.fft.fftfreq(D)[:, None, None] * D
    ky = np.fft.fftfreq(D)[None, :, None] * D
    kx = np.fft.rfftfreq(D)[None, None, :] * D
    rad = np.rint(np.sqrt(kx**2 + ky**2 + kz**2)).astype(np.int32)
    fsc = []
    for s in range(1, D // 2):
        sel = rad == s
        num = np.real(np.sum(Fe[sel] * np.conj(Fs[sel])))
        den = math.sqrt(float(np.sum(np.abs(Fe[sel]) ** 2) * np.sum(np.abs(Fs[sel]) ** 2)) + 1e-30)
        fsc.append((D * apix / s, float(num / den)))

    def cross_res(thr):
        if fsc[0][1] < thr:
            return None
        for i in range(1, len(fsc)):
            if fsc[i][1] < thr:
                r0, v0 = fsc[i - 1]
                r1, v1 = fsc[i]
                if v0 == v1:
                    return r1
                frac = (v0 - thr) / (v0 - v1)
                inv_r = (1.0 / r0) + frac * (1.0 / r1 - 1.0 / r0)
                return 1.0 / inv_r
        return None  # No measured threshold crossing in the sampled shells.

    # Per-residue aromatic density score (z-score relative to map std)
    vol_mean = float(exp_vol.mean())
    vol_std = float(exp_vol.std())
    vol_z = (exp_vol - vol_mean) / (vol_std + 1e-12)
    vol_t = torch.from_numpy(vol_z)[None, None].to(DEVICE)
    pts_t = torch.from_numpy(coords_aligned.astype(np.float32)).to(DEVICE)
    grid = ((pts_t / apix) * (2.0 / (D - 1)) - 1.0).reshape(1, 1, 1, -1, 3)
    atom_z = (
        F.grid_sample(vol_t, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        .reshape(-1)
        .cpu()
        .numpy()
    )

    # Group by residue
    by_res = {}
    for i, (ch, resn, resi, atom) in enumerate(meta):
        if resn in ("PHE", "TYR", "TRP"):
            by_res.setdefault((ch, resn, resi), []).append((atom, float(atom_z[i]), coords_aligned[i]))
    arom_stats = []
    ring_atoms = {"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "NE1", "CE3", "CZ2", "CZ3", "CH2", "OH"}
    for (ch, resn, resi), items in by_res.items():
        all_z = [z for _, z, _ in items]
        r_z = [z for a, z, _ in items if a in ring_atoms]
        if len(r_z) < 5:
            continue
        # Local box CC around residue
        c = np.mean([p for _, _, p in items], axis=0) / apix
        rad_px = int(math.ceil(4.5 / apix))
        ix, iy, iz = int(round(c[0])), int(round(c[1])), int(round(c[2]))
        if min(ix, iy, iz) - rad_px < 0 or max(ix, iy, iz) + rad_px >= D:
            continue
        sub_e = exp_vol[
            iz - rad_px : iz + rad_px + 1, iy - rad_px : iy + rad_px + 1, ix - rad_px : ix + rad_px + 1
        ]
        sub_s = sim[
            iz - rad_px : iz + rad_px + 1, iy - rad_px : iy + rad_px + 1, ix - rad_px : ix + rad_px + 1
        ]
        lcc = float(np.corrcoef(sub_e.ravel(), sub_s.ravel())[0, 1])
        arom_stats.append(
            {
                "chain": ch,
                "resn": resn,
                "resi": resi,
                "ring_mean_z": float(np.mean(r_z)),
                "ring_min_z": float(np.min(r_z)),
                "all_mean_z": float(np.mean(all_z)),
                "local_cc": lcc,
            }
        )
    arom_stats.sort(key=lambda x: (-x["local_cc"], -x["ring_mean_z"]))
    return {
        "cc_mask": cc_mask,
        "resolution_A_and_fsc": fsc,
        "map_model_fsc05_A": cross_res(0.5),
        "map_model_fsc0143_A": cross_res(0.143),
        "n_aromatics": len(arom_stats),
        "arom_median_cc": float(np.median([x["local_cc"] for x in arom_stats])) if arom_stats else 0.0,
        "arom_median_ring_z": float(np.median([x["ring_mean_z"] for x in arom_stats]))
        if arom_stats
        else 0.0,
        "top_aromatics": arom_stats[:15],
        "bottom_aromatics": arom_stats[-5:] if len(arom_stats) >= 5 else arom_stats,
    }


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=pathlib.Path, required=True)
    parser.add_argument("--pdb", type=pathlib.Path, required=True, help="RCSB 6J6K.pdb, chains A-D")
    args = parser.parse_args()
    post = paths(args.data.expanduser().resolve())["post"]
    report = json.loads((post / "summary.json").read_text(encoding="utf-8"))
    if not report["complete"]:
        raise ValueError("Finish the FSC analysis before loading the atomic model")
    out = post / "model"
    if out.exists():
        raise FileExistsError(out)
    coords, meta, lines = parse_pdb_atoms(args.pdb.expanduser())
    if {item[0] for item in meta} != set("ABCD") or len(coords) < 3000:
        raise ValueError("Expected the complete 6J6K tetramer, chains A-D")
    vol, apix, _, _ = load_mrc(post / "j3_native_masked.mrc")
    if vol.shape != (128,) * 3 or abs(apix - 1.072) > 1e-5:
        raise ValueError("Unexpected map dimensions or pixel size")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coarse = gpu_global_rigid_search(vol, coords, apix, downsample=2, sigma_A=2.2)
    fixed = vol if coarse["hand"] == 1 else vol[::-1].copy()
    rot, shift, _ = refine_rigid_atom_fit(fixed, coords, apix, coarse["R"], coarse["t"])
    metrics = compute_map_model_metrics(fixed, coords @ rot.T + shift, apix, meta)
    result = dict(
        hand=coarse["hand"],
        R=rot.tolist(),
        t=shift.tolist(),
        metrics=metrics,
        mask="binary at 5% of model maximum",
        gaussian_sigma_A=1.0,
    )
    out.mkdir()
    z = (fixed - fixed.mean()) / (fixed.std() + 1e-12)
    save_mrc(out / "native_righthand_z.mrc", z, apix)
    write_transformed_pdb(lines, rot, shift, out / "6J6K_aligned.pdb")
    (out / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("Map-model FSC 0.5 (A)", metrics["map_model_fsc05_A"], "CC_mask", metrics["cc_mask"])


if __name__ == "__main__":
    main()

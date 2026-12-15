"""Fixed Phase1 references for the guarded Stage0 benchmark."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from triton_cryoem.ab_initio import apply_spherical_support, recenter_fourier_volume
from triton_cryoem.legacy.fixed_projection import central_planes, fit_band
from triton_cryoem.polar_ring_fft import PolarRingGrid


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class FixedPhase1:
    """Keep the map, projection angles and calibrated per-band gains immutable."""

    def __init__(self, source, classes, d, pixel, *, profile=None):
        if not getattr(sys, "_fused_blind_guard", False):
            raise RuntimeError("The blind data guard must be active")
        source = Path(source).resolve()
        done = read(source / "complete.json")
        cfg = read(source / "config.json")
        step = int(done["step"])
        model = source / f"original_{step}.pt"
        sha = digest(model)
        if not done["guard_active"] or not cfg["guard_active"] or done["sha256"] != sha:
            raise ValueError("Expected a verified blind Phase1 model")
        if profile is None:
            final = min(float(cfg["radii"][-1]), d * pixel / 6.)
            if not 16 < final < d / 2:
                raise ValueError("Unexpected final Phase1 bandwidth")
            self.radii = [9., 12., 16., final, final, final]
            self.rows = 11402
        else:
            if (cfg["profile"] != profile.metadata() or cfg["radii"] != profile.radii
                    or (d, pixel, classes) != (profile.box, profile.pixel, profile.classes)):
                raise ValueError("Preliminary model and input geometry differ")
            self.radii = profile.fixed_radii
            self.rows = profile.rows
        self.source, self.sha, self.d = model, sha, d
        self.name = f"stage0_k{classes}_fixed_projection_{sha[:12]}"
        self.group = None
        sym, switch = done["symmetry"], int(done["switched_after"])
        if sym == "C1" and switch == 0:
            self.frames = PolarRingGrid(d, radius=self.radii[0], n_phi=256, device="cpu").fibonacci_frames(classes)
            directions = "fibonacci"
        elif sym == "D2" and 0 < switch < step:
            from triton_cryoem.polar_symmetry import _domain_frames, lattice_subgroup
            evidence = read(source / f"verify{switch}.json")
            if not evidence["passed"] or evidence["selected_group"] != sym:
                raise ValueError("D2 verification failed")
            group = lattice_subgroup(torch.tensor(evidence["map_group"], dtype=torch.float64))
            if (len(group) != 4 or not torch.equal(group, torch.diag_embed(group.diagonal(dim1=1, dim2=2)))
                    or not torch.all(torch.linalg.det(group) == 1)):
                raise ValueError("Expected the verified D2 group in map coordinates")
            # Keep K distinct directions in the asymmetric unit. The general SO(3)
            # bank pads small grids to 128 for its kernels, which is inappropriate here.
            frames = _domain_frames(classes, tuple(group.numpy().ravel()))
            self.frames = torch.tensor(frames, dtype=torch.float32)
            self.group = group
            directions = "equal_area_D2_domain"
        else:
            raise ValueError("Expected C1 or verified D2")
        self.info = dict(method="fixed_phase1_global_scale_v1", model=str(model), sha256=sha,
                         symmetry=sym, step=step, n_input=cfg["all_rows"],
                         support=cfg["E_mask_cosine_px"], directions=directions,
                         calibration_n=64, calibration_seed=10335064)
        if profile is not None:
            self.info.update(calibration_n=min(64, profile.rows), calibration_seed=profile.seed+2)
        if self.group is not None:
            self.info.update(switched_after=switch, map_group=self.group.tolist(),
                             verification_sha256=digest(source / f"verify{switch}.json"))

    def configure(self, cfg):
        cfg.update(initialization=self.info, initial_particles_per_class=0, radii=self.radii,
                   epochs=len(self.radii), freeze_epoch=0, center_freeze_epoch=0,
                   recenter_max_px=0., centering="fixed_3d", transport="none",
                   positive_centroid=False, update_scheme="fixed_projection_output_only_pcg",
                   reliability_start=len(self.radii)-2)
        for key in ("min_updates", "stop_after", "stop_recenter_px", "stop_shift_p90_px", "stop_change"):
            cfg.pop(key, None)

    @torch.no_grad()
    def prepare(self, path, cfg, obs, cp, noise, tau, anchors, make_grid, precisions, jsave, resume):
        target = path / "projection_bank.npz"
        meta = path / "projection.json"
        if resume:
            rec = read(meta)
            if rec["source"] != self.info or digest(target) != rec["bank_sha256"]:
                raise ValueError("Frozen projection bank changed since checkpoint")
            with np.load(target, allow_pickle=False) as a:
                self.bank = {float(r): torch.from_numpy(t).to(obs.device)
                             for r, t in zip(a["radii"], a["templates"], strict=True)}
            return
        data = torch.load(self.source, map_location="cpu", weights_only=True)
        v = data["V"]
        if (v.shape != (self.d, self.d, self.d//2+1) or data["symmetry"] != self.info["symmetry"]
                or data["switched_after"] != self.info.get("switched_after", 0)
                or data["step"] != self.info["step"] or not torch.isfinite(v).all()):
            raise ValueError("Invalid Phase1 volume")
        if self.group is None:
            v, delta = recenter_fourier_volume(v, radius=self.radii[0])
        else:
            # D2 transport has already moved the symmetry center to the origin.
            delta = v.real.new_zeros(3)
        inner, outer = self.info["support"]
        v = apply_spherical_support(v, inner, soft_edge=outer-inner, negative_scale=None)
        symmetry_error = None
        if self.group is not None:
            from triton_cryoem.symmetry import symmetrize_halfspace_cubic_exact
            projected, _ = symmetrize_halfspace_cubic_exact(
                v.to(torch.complex128), torch.zeros_like(v.real, dtype=torch.float64),
                self.group, average=True)
            symmetry_error = float((v-projected).norm() / v.norm())
            if not np.isfinite(symmetry_error) or symmetry_error > 1e-5:
                raise ValueError("Phase1 map failed the D2 symmetry check")
        planes, radial = central_planes(v, self.frames, self.radii[-1])
        planes, radial = planes.to(obs.device), radial.to(obs.device)
        gen = torch.Generator().manual_seed(self.info["calibration_seed"])
        ids = torch.randperm(len(obs), generator=gen)[:self.info["calibration_n"]]
        centers = anchors[ids].to(obs.device)
        sample = ids.to(obs.device)
        self.bank, bands = {}, []
        for r in dict.fromkeys(self.radii):
            grid = make_grid(r)
            precision, _ = precisions(grid.coords, noise, 1.,
                                      diameter_angstrom=cfg["search_diameter_angstrom"])
            templates, report = fit_band(
                planes, radial, grid, tau, obs[sample], cp[sample], centers, precision,
                sigma=cfg["sigma_px"], extent=cfg["extent_px"], expanded_extent=cfg["expanded_extent_px"])
            self.bank[r] = templates
            bands.append(report)
            print("Fixed projection calibration", r, report["gain"], flush=True)
        np.savez(target, frames=self.frames.numpy(), radii=np.array(list(self.bank)),
                 templates=torch.stack(list(self.bank.values())).cpu().numpy(),
                 raw=planes.cpu().numpy(), calibration_ids=ids.numpy())
        jsave(meta, dict(source=self.info, bands=bands, shift_xyz=delta, symmetry_error=symmetry_error,
                         bank_sha256=digest(target)))

    def finish(self, path, elapsed, jsave):
        traj = read(path / "trajectory.json")
        if not (read(path / "metrics.json")["complete"] and len(traj) == len(self.radii)
                and all(t["frozen"] and t["class_recenter_max_px"] == 0. for t in traj)
                and [t["radius"] for t in traj] == self.radii
                and [t["average_output"] for t in traj] == [False]*(len(traj)-1)+[True]):
            raise RuntimeError("Fixed projection run did not finish cleanly")
        with np.load(path / "centering.npz", allow_pickle=False) as a:
            p = a["class_prob"]
            if (p.shape != (self.rows, len(self.frames)) or not np.allclose(p.sum(1), 1., atol=1e-5)
                    or not np.isfinite(a["shifts"]).all() or not np.array_equal(p.argmax(1), a["class_id"])):
                raise ValueError("Invalid assignment output")
        jsave(path / "operator_check.json", dict(complete=True, elapsed_s=elapsed,
              stage0_args=sys.argv[1:], guard_active=bool(sys._fused_blind_guard),
              reference_or_oracle_accessed=False, model_sha256=self.sha))
        files = ["trajectory.json", "metrics.json", "config.json", "environment.json", "coarse.npz",
                 "projection_bank.npz", "projection.json", "classes.mrc", "references.mrc",
                 "centering.npz", "operator_check.json", "checkpoint.pt"]
        if (path / "pose_consistency.npz").is_file():
            files.append("pose_consistency.npz")
        if (path / "inputs.json").is_file():
            files.append("inputs.json")
        files.extend(f"centering_epoch_{j+1:02d}.npz" for j in range(len(traj)))
        jsave(path / "frozen.json", {str(path / name): digest(path / name) for name in files})
        print("Frozen", digest(path / "frozen.json"), "seconds", round(elapsed, 2), flush=True)

"""Inherit the Phase 1 D2 frame, search disjoint halves and save Phase 3 inputs."""
from __future__ import annotations

import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.cryoem import empiar10335_fused_refine as r
from benchmarks.cryoem import run_empiar10335_fused_blind as reader
from benchmarks.cryoem.run_empiar10335_fused_blind import D, PIXEL, jsave, real, save_map
from triton_cryoem.polar_symmetry import domain_size, lattice_subgroup

from . import FOV, SCHEDULE
from ._operators import Monitor, operators


def _start(paths, verification, timer, device):
    state = torch.load(paths.source, map_location="cpu", weights_only=True)
    if (state["step"] != 600 or state["symmetry"] != "D2"
            or state["switched_after"] != verification["t"]):
        raise ValueError("Phase 1 checkpoint does not match the D2 verification")
    if state["V"].shape != (D, D, D // 2 + 1) or not torch.isfinite(state["V"]).all():
        raise ValueError("Invalid Phase 1 volume")
    means = state["S_mean"].to(device=device, dtype=torch.float32).contiguous()
    if (means.shape != (11402, 2) or not torch.isfinite(means).all()
            or state["visits"].numel() != len(means) or state["visits"].min().item() <= 0):
        raise ValueError("Missing Phase 1 shift estimates")
    seed = r.window_and_lowpass(state["V"].to(device), FOV / 6)
    group = torch.as_tensor(verification["map_group"], device=device, dtype=seed.real.dtype)
    if (group.shape != (4, 3, 3) or len(lattice_subgroup(group)) != 4
            or group.mean(0).abs().max().item() >= 1e-6):
        raise ValueError("Expected D2 in the aligned Phase 1 lattice frame")
    with timer.section("seed_validate_inherited_D2"):
        projected = r._symmetrize(seed, group, FOV / 6)
        error = float((seed - projected).norm() / seed.norm())
        if not error < 1e-5:
            raise ValueError(f"Phase 1 D2 projection error {error}")
        seed = r.strict_lowpass(projected, FOV / 6)
        jsave(paths.output / "seed_symmetry.json", dict(
            selected_group="D2", mode="inherit_phase1", source=paths.source,
            phase1_screen=paths.phase1 / "screen360.json",
            phase1_validation=paths.phase1 / f"verify{verification['t']}.json",
            switched_after=verification["t"], relative_error=error, center_xyz_px=[0., 0., 0.],
            U_map=torch.eye(3), map_group=group,
            note="The input is already in the Phase 1 D2 frame. No additional alignment."))
    if torch.count_nonzero(seed[r.radial_grid(D, device) > FOV / 6]):
        raise ArithmeticError("Nonzero seed power beyond the 6 Å cutoff")
    return seed, group, means


def _provenance(paths, group, switched_after):
    jsave(paths.output / "provenance.json", dict(
        blind=False, diagnostic_only=True, source=paths.source, phase1_used_oracle_shifts=False,
        translation_prior=dict(
            source="phase1_600.pt:S_mean", units="detector yx px", rotation_transfer=False,
            fixed_across_rounds=True, weight=.95, sigma_px=2., broad_weight=.05,
            broad_sigma_px=10., broad_center=[0, 0], normalization="joint over all unique choices",
            grid_changed=False, prior_multiplied_by_previous=False),
        calibration_before_jitter=True, particle_input=paths.jitter, half_ids=paths.halves,
        reference_transform_used=False, guard_active=True, centering_version=r._CENTERING_VERSION,
        row_topk_group=8, E_mask_px=[32, 42], mask_profile="cosine", M="scatter64 fp64, D2 statistics average",
        alignment_noise_control=True, shift_peaks=4, peak_minimum_px=4.5, peak_rounds=list(r.PEAK_ROUNDS),
        peak_selection="Rescore four stencils in passes 2–4. Use the highest-mass region for pass 5.",
        fold_energy=True, shift_wmma_v2=True, fused_builder=True, initial_symmetry="D2",
        automatic_screen=False, inherit_phase1_symmetry=True, phase1_switched_after=switched_after,
        symmetry="D2", source_frame="seed_symmetry.json", view_reduction=True, lattice_order=len(group),
        full_schedule=SCHEDULE, domain_check="per E template", map_group=group, mirror_cosine=True,
        seed_recentering_px=[0., 0., 0.], schedule=[(a, domain_size(v, len(group)), c) for a, v, c in SCHEDULE],
        D=D, batch=32))


def _search(paths, verification, timer):
    with patch.object(reader, "INPUT", paths.jitter):
        obs, ctf, noise, tau = r.load_inputs(timer)
    halves = np.load(paths.halves, allow_pickle=False)
    if halves.shape != (len(obs),) or [(halves == h).sum() for h in (0, 1)] != [5701, 5701]:
        raise ValueError("Expected two equal halves of 5,701 particles")
    ids = [torch.as_tensor(np.flatnonzero(halves == h), device=obs.device) for h in (0, 1)]
    seed, group, means = _start(paths, verification, timer, obs.device)
    timer.group = group
    timer.report(stage="initializing", auto=False, inherited=True, peak_count=4)
    _provenance(paths, group, verification["t"])
    out = paths.output
    timer.render(seed, "seed", 0)
    save_map(out / "seed_6A.mrc", real(seed))
    r._snapshot(out / "seed_6A.pt", dict(V=seed))

    # Share the low-frequency seed only. All later template updates stay within a half.
    maps = [seed.clone(), seed.clone()]
    templates = maps.copy()
    peaks = torch.zeros((len(obs), 4, 3), device=obs.device)
    rot = torch.eye(3, device=obs.device).expand(len(obs), 3, 3).clone()
    shifts = torch.zeros((len(obs), 2), device=obs.device)
    anchors = [None, None]
    history = []
    for k, (radius, views, step) in enumerate(SCHEDULE):
        cycle = k + 1
        row = dict(pass_index=k, halves=[])
        options = r.peak_pass_options(peaks, cycle)
        for h, indices in enumerate(ids):
            timer.report(stage="running", cycle=cycle, half=h + 1, n=0, total=len(indices),
                         cutoff=round(FOV / radius, 2), views=domain_size(views, len(group)),
                         full_views=views, orbit=len(group), mass=None)
            timer.last = 0
            nxt = torch.empty_like(maps[h])
            maps[h], info = r.global_pass(
                templates[h], indices, obs, ctf, rot, shifts, noise, tau, radius=radius, views=views,
                shift_step=step, wide=k == 0, batch=32, timer=timer, path=out / f"global_{k}_half{h+1}.pt",
                anchor=anchors[h], group=group, prior_means=means, fundamental_domain=True,
                factorized_estep=False, alignment_out=nxt, mstep_method="scatter64", **options)
            templates[h] = nxt
            if k >= 2:
                if not info["alignment_noise_bands"]:
                    raise RuntimeError("Missing within-half noise control")
                save_map(out / f"pass{cycle}_template_half{h+1}.mrc", real(nxt))
            if options["peak_round"]:
                bank = peaks[indices]
                if not torch.isfinite(bank).all() or (bank[:, :, :2].abs().sum((1, 2)) == 0).any():
                    raise RuntimeError("Missing translation peaks")
                jsave(out / f"peaks_{cycle}_half{h+1}.json", dict(
                    n=len(bank), kept=bank.shape[1],
                    peak0_best=float((bank[:, :, 2].argmax(1) == 0).float().mean()),
                    median_best_mass=float(bank[:, :, 2].max(1).values.exp().median())))
            if (info["peak_round"] != options["peak_round"]
                    or (k and info["shift_count"] != (100 if options["peak_round"] else 25))
                    or info["centering"]["method"] != "symmetry_origin"):
                raise RuntimeError("Unexpected shift search or symmetry origin")
            error = float((maps[h] - r._symmetrize(maps[h], group, radius)).norm() / maps[h].norm())
            if not error < 1e-5:
                raise RuntimeError("Lost D2 symmetry")
            rec = timer.dispatch[cycle, h + 1]
            if rec["particles"] != len(indices):
                raise RuntimeError("Incomplete M-step coverage")
            info.update(applied_group="D2", symmetry_error=error, m_dispatch=rec.copy())
            jsave(out / f"m_{cycle}_half{h+1}.json", rec)
            if k == 0:
                anchors[h] = r._make_centering_anchor(maps[h])
            row["halves"].append(info)
            timer.render(maps[h], "half", len(indices))
            timer.report(n=len(indices), mass=info["captured_mass_median"])
            save_map(out / f"pass{cycle}_half{h+1}.mrc", real(maps[h]))
        a, b = [real(v).cpu().numpy() for v in maps]
        row["unmasked_fsc"] = r.shell_fsc(a, b)
        history.append(row)
        r._snapshot(out / "state.pt", dict(
            symmetry="D2", map_group=group, fundamental_domain=True, V=maps, V_alignment=templates,
            noise_control=True, peak_round=min(cycle, r.PEAK_ROUNDS[-1]), shift_peaks=peaks,
            R=rot, S=shifts, history=history, anchors=anchors, centering_version=r._CENTERING_VERSION,
            completed_passes=cycle, operators=timer.records))
        jsave(out / "trajectory.json", history)
        save_map(out / f"pass{cycle}_average.mrc", real((maps[0] + maps[1]) / 2))

    timer.render((maps[0] + maps[1]) / 2, "average", len(obs))
    timer.report(stage="fsc")
    fsc = r.gold_standard_fsc(a, b)
    fsc["independence"] = (
        "Diagnostic only. Calibrated particles with synthetic 4 px jitter. No shift labels used in fitting. "
        "Shared 6 Å D2 seed and Phase 1 shift prior, disjoint Phase 2 halves.")
    jsave(out / "internal_fsc.json", fsc)
    diagnostic = r._phase2_gate(maps, fsc)
    elapsed = time.monotonic() - timer.started
    r.save_noise_controlled_average(out, maps, SCHEDULE[-1][0])
    jsave(out / "metrics.json", dict(
        complete=True, symmetry="D2", fundamental_domain=True,
        actual_views=[[i["views"] for i in row["halves"]] for row in history],
        blind=False, em_counts=timer.counts, noise_control=True, peak_rounds=list(r.PEAK_ROUNDS),
        peak_count=4, auto_screen=False, inherit_phase1_symmetry=True, initial_symmetry="D2",
        operators=timer.records, diagnostic=diagnostic, resolutions_A=fsc["resolutions_A"], seconds=elapsed))
    timer.report(stage="done", fsc=fsc["resolutions_A"]["FSC_true"]["0.143"])


@torch.no_grad()
def run(paths, verification):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm device unavailable")
    if getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx1201":
        raise RuntimeError("The recorded Phase 2 shift WMMA path requires gfx1201")
    if (reader.INPUT != paths.halves.parent or r.load_inputs is not reader.load_inputs
            or not getattr(sys, "_fused_blind_guard", False) or D != 128 or PIXEL != 1.072
            or r.PEAK_ROUNDS != (1, 2, 3, 4)):
        raise RuntimeError("Incompatible EMPIAR-10335 driver or working root")
    paths.output.mkdir(exist_ok=False)
    timer = Monitor(paths.output)
    timer.report()
    try:
        with operators(timer):
            _search(paths, verification, timer)
    except BaseException as exc:
        timer.report(stage="failed", error=f"{type(exc).__name__} {str(exc)[:140]}")
        raise

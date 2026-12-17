"""Stage 0 blind 2D classification, centering, and CNN shift-proposal helpers for EMPIAR-10335."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from triton_cryoem.ab_initio import _beta, _phase, evaluate_ctf, fourier_coordinates
from triton_cryoem.bayesian import strict_lowpass
from triton_cryoem.protein_size import (
    DEFAULT_SUPPORT_RADIUS_SCALE,
    protein_diameter_angstrom,
    size_search_weight,
    size_support_fractions,
)

_ACTIVE_WF = None


def _wf():
    if _ACTIVE_WF is not None:
        return _ACTIVE_WF
    mod = sys.modules.get("benchmarks.cryoem.run_empiar10335_fused_blind")
    if mod is None:
        from benchmarks.cryoem import run_empiar10335_fused_blind as mod
    return mod


def stage0_contrast(rho, window):
    """Measure signed density relative to the background outside the support."""
    background_ring = window < 0.05
    background = (rho*background_ring).sum((-2, -1), keepdim=True)/background_ring.sum()
    return rho - background


def mask_stage0_templates(templates, window, radial, radius):
    """Constrain signed, origin-centered spectra to the picked-particle support."""
    D = templates.shape[-2]
    band = radial <= radius
    rho = torch.fft.fftshift(torch.fft.irfft2(templates*band, s=(D, D)), dim=(-2, -1))
    rho = stage0_contrast(rho, window)*window
    result = torch.fft.rfft2(torch.fft.ifftshift(rho, dim=(-2, -1)))*band
    result[:, 0, 0] = 0
    return result


def center_stage0_templates(templates, window, centroid_window, radial, radius, cfg):
    # The PCG solution and the previous template are already band limited.
    # With a local centroid, taper only after the shift to avoid applying W².
    pre_mask = centroid_window is None or cfg.get("wide_local_centroid", False)
    if pre_mask:
        templates = mask_stage0_templates(templates, window, radial, radius)
    centered, translation = _wf().recenter_classes(
        templates, max_shift_px=cfg["recenter_max_px"],
        positive_centroid=cfg.get("positive_centroid", False),
        centroid_window=centroid_window,
        template_window=None if pre_mask else window)
    return mask_stage0_templates(centered, window, radial, radius), translation


def stable_stage0_update(templates, window, radial, radius, cfg, probes, *, gauge=None):
    """Use a single early centering rule, then keep the class frame fixed."""
    D = templates.shape[-2]
    from triton_cryoem.class2d import stable_class_center_shift
    delta = templates.real.new_zeros((len(templates), 2))
    diagnostics = {}
    if gauge is not None:
        delta, diagnostics = gauge
        delta = delta.to(templates.real)
        templates = _wf().translate_classes(templates, delta)
    elif probes is not None:
        rho = torch.fft.fftshift(torch.fft.irfft2(templates, s=(D, D)), dim=(-2, -1))
        delta, diagnostics = stable_class_center_shift(
            stage0_contrast(rho, window), probes, max_shift_px=cfg["recenter_max_px"],
            deadband_px=cfg["stop_recenter_px"])
        templates = _wf().translate_classes(templates, delta)
    # Apply the support once, after moving the signed map, even when frozen.
    return mask_stage0_templates(templates, window, radial, radius), delta, diagnostics


def next_stage0_centers(means, order, pose_batches, translations, angles):
    """Pose samples are checkpointed in acquisition order, means by particle ID."""
    from triton_cryoem.class2d import transport_class_centers
    centers = torch.empty_like(means)
    centers[order] = transport_class_centers(
        means[order], translations.cpu(), torch.cat(pose_batches), angles)
    return centers


def initialize_stage0_templates(obs, cp, noise, tau, cart_coords, radial, shell, window, cfg, gen):
    """Seed centered classes from disjoint, unshifted CTF/Wiener subset averages."""
    D = obs.shape[-2]
    # Tiny synthetic pilots may have fewer particles than classes; only then
    # reuse the available seeds. The production subsets are all disjoint.
    count = min(cfg["classes"], len(obs))
    subset_size = min(cfg["initial_particles_per_class"], len(obs)//count)
    ids = torch.randperm(len(obs), generator=gen)[:count*subset_size].reshape(count, subset_size)
    seeds = []
    for subset in ids:
        gid = subset.to(obs.device)
        ctf = evaluate_ctf(cp[gid], cart_coords, D).reshape(-1, D, D//2+1)
        numerator = (ctf.conj()*obs[gid]).sum(0)
        denominator = ctf.abs().square().sum(0)+noise[shell]/tau[shell]
        seeds.append(numerator/denominator)
    radius = cfg["initial_radius"]
    templates = mask_stage0_templates(torch.stack(seeds), window, radial, radius)
    band = (radial > 0) & (radial <= radius)
    # One scale per class preserves its CTF-corrected spectral shape, while
    # matching the signal-prior RMS used by the likelihood and Wiener update.
    rms = templates[:, band].abs().square().mean(-1).sqrt().clamp_min(1e-12)
    templates *= (tau[shell][band].mean().sqrt()/rms)[:, None, None]
    return templates[torch.arange(cfg["classes"], device=obs.device) % count]


def stage0_precisions(coords, noise, search_low_shell_weight, *, diameter_angstrom=None,
                      box_angstrom=None):
    if box_angstrom is None:
        wf = _wf()
        box_angstrom = wf.D * wf.PIXEL
    radius = coords.norm(dim=-1)
    shell = radius.round().long()
    precision = 1 / noise[shell]
    if diameter_angstrom is not None:
        if search_low_shell_weight != 1.0:
            raise ValueError("select one Stage0 search weighting method")
        taper = size_search_weight(radius, diameter_angstrom=diameter_angstrom,
                                   box_angstrom=box_angstrom)
        return precision * taper, precision
    if search_low_shell_weight == 1.0:
        return precision, precision
    # Polar quadrature excludes DC. Samples below 0.5 use shell 1's noise
    # calibration, so attenuate them along with shells 1 through 3 in search.
    search = torch.where(shell <= 3, precision * search_low_shell_weight, precision)
    return search, precision


def stage0_support_scale(args):
    if getattr(args, "search_mass_kda", None) is None or not getattr(args, "size_support", True):
        return None
    scale = getattr(args, "support_radius_scale", None)
    return DEFAULT_SUPPORT_RADIUS_SCALE if scale is None else scale


def load_cnn_weights(filename):
    from triton_cryoem.cnn_center import ShiftProposalCNN
    try:
        payload = json.loads(Path(filename).read_text(encoding="utf-8"))
        if payload is None:
            raise ValueError("empty weights")
        return ShiftProposalCNN(payload).export_weights()
    except (OSError, ValueError, TypeError, RuntimeError, OverflowError) as exc:
        raise argparse.ArgumentTypeError(f"invalid CNN weights: {exc}") from exc


def stage0_proposal_config(args):
    cfg = dict(coarse_center="sphere_proposal_v3", coarse_grid=[32, 4],
               coarse_fit_radius=9., coarse_score_shell=5)
    if args.stage0_search == "cnn":
        from triton_cryoem.cnn_center import ShiftProposalCNN
        weights = getattr(args, "cnn_weights", None)
        cnn = ShiftProposalCNN(weights)
        cfg.update(coarse_center=cnn.version, cnn_weights=cnn.export_weights(),
                   cnn_initialization="analytic" if weights is None else "external")
    return cfg


@torch.no_grad()
def stage0_proposals(obs, cp, noise, cart_coords, radial, cfg, path, timer):
    from triton_cryoem.coarse_center import translation_proposals
    D = obs.shape[-2]
    with timer.section("coarse_likelihood"):
        cnn = None
        if cfg.get("stage0_search") == "cnn":
            from triton_cryoem.cnn_center import ShiftProposalCNN
            cnn = ShiftProposalCNN(cfg["cnn_weights"]).to(
                device=obs.device, dtype=obs.real.dtype).eval()
        band = (radial > 0) & (radial <= cfg["coarse_fit_radius"])
        coord = cart_coords[band.flatten()]
        extent, step = cfg["coarse_grid"]
        wf = _wf()
        info, diagnostics = translation_proposals(
            obs[:, band], evaluate_ctf(cp, coord, D).to(obs.real.dtype), coord, noise,
            box_size=D, pixel_size=cfg.get("pixel_angstrom", wf.PIXEL), diameter_angstrom=cfg["search_diameter_angstrom"],
            sigma_px=cfg["sigma_px"], grid=wf.shifts_grid(step, extent, device=obs.device),
            score_shell=cfg["coarse_score_shell"], cnn=cnn, sigma_limit_px=cfg.get("reliability_px"))
        info = {k: v.cpu() for k, v in info.items()}
    np.savez(path / "coarse.npz", **{k: v.numpy() for k, v in info.items()})
    wf.jsave(path / "coarse.json", dict(n=len(obs), proposed=int(info["proposed"].sum()),
          edge=int((info["boundary"] >= .05).sum()), sigma_median=float(info["sigma"].median()),
          seconds=timer.records["coarse_likelihood"]["wall_seconds"], **diagnostics))
    return info["anchor"]


def _pose_bands(model, cp, precision, cfg, path):
    from triton_cryoem.pose_consistency import PoseConsistency, frequency_groups
    grid = model.scorer.grid
    ctf2 = torch.zeros_like(precision)
    for ct in cp.split(128):
        values = evaluate_ctf(ct.to(grid.coords.dtype), grid.coords.reshape(-1, 2), grid.box_size)
        ctf2.add_(values.reshape(len(ct), *precision.shape).square().sum(0))
    masks, fractions = frequency_groups(model.scorer, precision, ctf2 / len(cp),
                                        cfg["pose_consistency"]["bands"])
    _wf().jsave(path / "frequency_groups.json", dict(radii=grid.radii.tolist(),
        group=masks.long().argmax(0).tolist(), information_fractions=fractions.tolist()))
    return PoseConsistency(model.scorer, masks)


def _stage0_impl(wf, args, *, profile=None, destination=None):
    global _ACTIVE_WF
    prev_wf = _ACTIVE_WF
    _ACTIVE_WF = wf
    try:
        return _stage0_body(wf, args, profile=profile, destination=destination)
    finally:
        _ACTIVE_WF = prev_wf


def _stage0_body(wf, args, *, profile=None, destination=None):
    from functools import partial
    box, pixel = (wf.D, wf.PIXEL) if profile is None else (profile.box, profile.pixel)
    make_grid = wf.polar_grid if profile is None else partial(wf.polar_grid, D=box)
    precisions = partial(stage0_precisions, box_angstrom=box*pixel)
    from triton_cryoem.class2d import (
        PolarClass2D, PolarClass2DNormal, box_outer_window, adaptive_shift_grid, centroid_probe_kernels,
    )
    fixed = getattr(args, "fixed_model", None)
    path = wf.stage0_directory(args) if destination is None else destination
    path.mkdir(parents=True, exist_ok=True)
    cfg = dict(classes=getattr(args, "classes", 32), epochs=10, batch=args.batch, samples=15, angles=256,
               shift_convention="cartesian-shift-v1",
               radii=[9., 9., 12., 16., 20., 20.] + [box*pixel/5.5]*4,
               seed=10335060, sigma_px=10., extent_px=24., expanded_extent_px=32.,
               update_scheme="polar_normal_pcg_v6", freeze_epoch=8,
               pcg_iterations=20, pcg_rtol=1e-4,
               refine_epoch=2, recenter_max_px=4.,
               particle_window=[.55, .70], initial_particles_per_class=32, initial_radius=9.,
               shift_chunk_size=64, view_chunk_size=32, pose_chunk_size=480,
               positivity=False, matrix_dtype="float16")
    if getattr(args, "positive_centroid", True):
        cfg["positive_centroid"] = True
    search_low_shell_weight = getattr(args, "search_low_shell_weight", 1.0)
    if search_low_shell_weight != 1.0:
        cfg["search_low_shell_weight"] = search_low_shell_weight
    mass_kda = getattr(args, "search_mass_kda", None)
    if mass_kda is not None:
        diameter = protein_diameter_angstrom(mass_kda)
        cfg.update(search_mass_kda=mass_kda, search_diameter_angstrom=diameter,
                   search_characteristic_shell=box * pixel / diameter, search_taper="disk_power_v1")
        scale = stage0_support_scale(args)
        if scale is not None:
            template, centroid = size_support_fractions(diameter_angstrom=diameter,
                                                        box_angstrom=box * pixel, radius_scale=scale)
            cfg.update(size_support="cosine_v1", support_radius_scale=scale,
                       particle_window=list(template), centroid_window=list(centroid))
    search = getattr(args, "stage0_search", None)
    stable_center = bool(search and not getattr(args, "legacy_local_centroid", False))
    if search:
        cfg.update(stage0_search=search, refine_epoch=0, half_angle=True, fold_energy=True,
                   min_updates=14, freeze_epoch=18, epochs=20,
                   stop_after=2, stop_recenter_px=.5, stop_shift_p90_px=1., stop_change=.02)
        cfg["radii"] += [cfg["radii"][-1]] * (cfg["epochs"] - len(cfg["radii"]))
        if stable_center:
            cfg.update(centering="wide_linear_feedback_v1", transport="sampled_ht_rotation_v1",
                       center_freeze_epoch=cfg["radii"].index(max(cfg["radii"])))
        else:
            _, centroid = size_support_fractions(diameter_angstrom=diameter,
                                                box_angstrom=box * pixel, radius_scale=1.10)
            cfg.update(wide_local_centroid=True, centroid_window=list(centroid))
        if getattr(args, "stage0_real_fft", False):
            cfg["real_fft"] = True
        if getattr(args, "pose_consistency", False):
            cfg["pose_consistency"] = dict(method="joint_shell_energy_v1", bands=3,
                                           tolerance_px=4., pass_name="last_frozen")
        if getattr(args, "pose_gauge", False):
            cfg.update(centering="posterior_five_moments_v1", recenter_max_px=1.,
                       pose_gauge=dict(edge_limit=.05, min_half_mass=16.))
        if getattr(args, "harmonic_reuse", False):
            cfg["harmonic_reuse"] = "raw_precision_static_taper_v1"
        if search in ("proposal", "cnn"):
            cfg.update(stage0_proposal_config(args))
    if profile is not None:
        profile.configure(cfg)
    if fixed is not None:
        fixed.configure(cfg)
    freeze_epoch = cfg["freeze_epoch"]
    epoch_limit = cfg["epochs"]
    anchor = previous_classes = None
    timer = wf.Timer()
    if profile is None:
        obs, cp, noise, tau = wf.load_inputs(timer)
    else:
        with timer.section("preload_spectra_once"):
            obs, cp, noise, tau = profile.load("cuda")
    n = len(obs)
    radial, shell = wf.shell_grid(2, box)
    window = box_outer_window(box, ndim=2, inner_fraction=cfg["particle_window"][0],
                              outer_fraction=cfg["particle_window"][1], device=obs.device)
    probes = centroid_probe_kernels(window) if stable_center and "pose_gauge" not in cfg else None
    grid_centers = None
    centroid_window = None
    if "centroid_window" in cfg:
        inner, outer = cfg["centroid_window"]
        centroid_window = box_outer_window(box, inner_fraction=inner, outer_fraction=outer,
                                           device=obs.device)
    ky = wf.detector_axis(box, device="cuda")
    yy, xx = torch.meshgrid(ky, torch.arange(box//2+1, device="cuda", dtype=ky.dtype), indexing="ij")
    cart_coords = torch.stack((xx.flatten(), yy.flatten()), -1)
    gen = torch.Generator().manual_seed(cfg["seed"])
    checkpoint = path / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["config"] != cfg:
            raise ValueError("Stage0 checkpoint configuration mismatch; start centered stage0 in a fresh output directory")
        templates = state["templates"].cuda()
        epoch, cursor, draws = state["epoch"], state["cursor"], state["draws"]
        order, history, total = state["order"], state["history"], state["compute_seconds"]
        means, sigmas, reliability = state["means"], state["sigmas"], state["reliable"]
        previous_epoch_means = state["previous_epoch_means"]
        stable_epochs = state["stable_epochs"]
        expanded = state["expanded"]
        class_prob = state["class_prob"]
        edge_mass = state["edge_mass"]
        partial_stats = state["epoch_polar_stats"]
        gen.set_state(state["rng"])
        timer.records = state["operators"]
        epoch_diagnostics = state["epoch_diagnostics"]
        if search:
            anchor = state["anchor"]
            if stable_center:
                grid_centers = state["grid_centers"]
            previous_classes = state["previous_classes"]
            freeze_epoch = state["freeze_epoch"]
            epoch_limit = cfg["epochs"] if fixed is not None else freeze_epoch + 2
        del state
    else:
        if search in ("proposal", "cnn"):
            anchor = stage0_proposals(obs, cp, noise, cart_coords, radial, cfg, path, timer)
        if fixed is None:
            with timer.section("centered_data_initialization"):
                templates = initialize_stage0_templates(
                    obs, cp, noise, tau, cart_coords, radial, shell, window, cfg, gen)
        else:
            # Match the old initializer's RNG advance, keeping the batch order paired.
            torch.randperm(n, generator=gen)
        epoch, cursor, draws, total = 0, 0, 0, 0.
        order = torch.randperm(n, generator=gen)
        history = []
        means = torch.zeros(n, 2)
        sigmas = torch.full((n,), cfg["sigma_px"])
        reliability = torch.zeros(n, dtype=torch.bool)
        previous_epoch_means = means.clone()
        stable_epochs = torch.zeros(n, dtype=torch.int64)
        expanded = torch.zeros(n, dtype=torch.bool)
        class_prob = torch.zeros(n, cfg["classes"])
        edge_mass = torch.zeros(n)
        partial_stats = None
        epoch_diagnostics = dict(weight_sums=[], masses=[], ess_values=[])
    if fixed is not None:
        with timer.section("phase1_fixed_projection"):
            fixed.prepare(path, cfg, obs, cp, noise, tau, anchor, make_grid,
                          precisions, wf.jsave, checkpoint.exists())
    wf.jsave(path / "config.json", cfg)
    start, first_draw = time.perf_counter(), draws
    torch.cuda.reset_peak_memory_stats()
    while epoch < epoch_limit and draws-first_draw < args.steps:
        if (path / "STOP").exists():
            return 76
        radius = cfg["radii"][epoch]
        if fixed is not None:
            templates = fixed.bank[radius]
        average_output = fixed is not None and epoch + 1 == epoch_limit
        move_centers = stable_center and epoch < cfg["center_freeze_epoch"] and epoch < freeze_epoch
        use_gauge = move_centers and "pose_gauge" in cfg
        reuse = epoch < freeze_epoch and "harmonic_reuse" in cfg
        # Larger ring banks need different FFT workspace and phase buffers.
        # Release cached blocks at size transitions, never in the batch loop.
        if epoch and cursor == 0 and radius != cfg["radii"][epoch-1]:
            torch.cuda.empty_cache()
        grid = make_grid(radius)
        with timer.section("direct_2d_template_bank"):
            model = PolarClass2D(templates, grid=grid, matrix_dtype=torch.float16)
        search_precision, ring_precision = precisions(
            grid.coords, noise, search_low_shell_weight,
            diameter_angstrom=cfg.get("search_diameter_angstrom"))
        if reuse:
            from triton_cryoem.harmonic_reuse import tapered_model, reuse_statistics
            # Leave the observations at raw noise precision for the normal
            # equations. Both frozen passes use the original search path.
            with timer.section("static_search_taper"):
                taper = size_search_weight(grid.radii, diameter_angstrom=cfg["search_diameter_angstrom"],
                                           box_angstrom=box * pixel)
                model = tapered_model(model, taper)
                search_precision = ring_precision
        if use_gauge:
            from triton_cryoem.pose_consistency import pose_moments
            from triton_cryoem.pose_gauge import gauge_center_shift
        diagnostic = None
        if "pose_consistency" in cfg and epoch >= freeze_epoch and epoch + 1 == epoch_limit:
            with timer.section("pose_band_setup"):
                diagnostic = _pose_bands(model, cp, search_precision, cfg, path)
            agreement = epoch_diagnostics.setdefault("agreement", {})
        update = None
        if epoch < freeze_epoch or average_output:
            update = PolarClass2DNormal(model.scorer.grid, cfg["classes"],
                oversample=model.scorer.oversample, interpolation=model.scorer.interpolation,
                half_angle=cfg.get("half_angle"))
            if cursor:
                update.cross.copy_(partial_stats["cross"])
                update.energy.copy_(partial_stats["energy"])
                partial_stats = None
        stopped = False
        while cursor < n and draws-first_draw < args.steps:
            if (path / "STOP").exists():
                stopped = True
                break
            ids = order[cursor:min(n, cursor+cfg["batch"])]
            cursor += len(ids)
            gid = ids.cuda()
            images, ct = obs[gid], cp[gid]
            # Refine one block of the full global quadrature. No pre-shift,
            # additional prior, restricted batch or extra class contribution.
            centers = anchor if epoch == 0 else grid_centers
            if centers is None:
                centers = previous_epoch_means
            shifts, lp, edge = adaptive_shift_grid(
                centers[ids].cuda(), expanded[ids].cuda(),
                refine=epoch >= cfg["refine_epoch"], sigma=cfg["sigma_px"],
                extent=cfg["extent_px"], expanded_extent=cfg["expanded_extent_px"])
            with timer.section("prepare_polar_observations"):
                # Score and accumulate on exactly the same detector samples.
                ctf = wf.evaluate_ctf(ct.to(images.real.dtype), grid.coords.reshape(-1, 2), box).reshape(
                    images.shape[0], grid.n_rings, grid.n_phi)
                prepared = model.prepare_observations(images, ctf=ctf,
                    shifts=shifts, weights=search_precision, shift_chunk_size=cfg["shift_chunk_size"],
                    fold_energy=cfg.get("fold_energy", False), real_fft=cfg.get("real_fft", False))
            with timer.section("fused_class2d_gumbel"):
                summary, rows = model.score_online_lse(None, prepared_observations=prepared,
                    topk=cfg["samples"], return_pose_marginals=True,
                    shift_log_prior=lp, gumbel_seed=cfg["seed"]+draws,
                    view_chunk_size=cfg["view_chunk_size"])
                cls, alpha, selected = model.decode_poses(summary, shifts)
                if diagnostic is None and not (reuse or use_gauge):
                    del prepared
            if move_centers:
                # Keep the joint draw. Angle has already been summed out of rows.
                poses = torch.stack((cls, alpha, summary.normalized_weights.float()), -1)
                epoch_diagnostics.setdefault("frame_samples", []).append(poses.cpu())
            if update is not None:
                with timer.section("class2d_polar_statistics"):
                    if reuse:
                        reuse_statistics(prepared, summary, update)
                    else:
                        update.accumulate(None, ctf, ring_precision, cls, alpha, selected,
                            summary.ht_weights, pose_chunk_size=cfg["pose_chunk_size"],
                            raw_particles=images)
            del ctf
            if use_gauge:
                with timer.section("class_pose_moments"):
                    moments = pose_moments(model.scorer, prepared, rows, shifts)
                    epoch_diagnostics.setdefault("pose_moments", []).append(moments.cpu())
                    del moments
            if reuse or use_gauge:
                del prepared
            # Exact marginalization on this grid, independent of pose samples.
            w = rows.logsumexp(2).softmax(1)
            class_prob[ids] = rows.logsumexp(1).softmax(1).float().cpu()
            mean = (shifts*w[..., None]).sum(1)
            if diagnostic is not None:
                with timer.section("pose_band_agreement"):
                    result = diagnostic(prepared, lp, rows, shifts, mean,
                                        tolerance=cfg["pose_consistency"]["tolerance_px"])
                    del prepared
                    for key, value in result.items():
                        if key not in agreement:
                            agreement[key] = torch.empty((n, *value.shape[1:]), dtype=value.dtype)
                        agreement[key][ids] = value.cpu()
                    del result
            distance2 = (shifts-mean[:, None]).square().sum(-1)
            variance = .5*(distance2*w).sum(1)
            sigma = variance.clamp_min(0).sqrt()
            ess = 1/summary.normalized_weights.square().sum(1)
            boundary = (edge*w).sum(1)
            edge_mass[ids] = boundary.float().cpu()
            expanded[ids] |= edge_mass[ids] >= .05
            tolerance = cfg.get("reliability_px", 4.)
            local_mass = (w*(distance2 <= tolerance**2)).sum(1)
            means[ids], sigmas[ids] = mean.float().cpu(), sigma.float().cpu()
            # Require posterior support near the mean, not just two stable modes.
            prior_mean = previous_epoch_means[ids]
            stable = (mean.cpu()-prior_mean).norm(dim=-1) < tolerance/2
            plausible = ((sigma <= tolerance) & (local_mass >= .5) & (boundary < .05)).cpu() & stable & (epoch >= cfg.get("reliability_start", freeze_epoch))
            stable_epochs[ids] = torch.where(plausible, stable_epochs[ids]+1, 0)
            reliability[ids] = stable_epochs[ids] >= 2
            epoch_diagnostics["weight_sums"].append(summary.ht_weights.sum(1).cpu())
            epoch_diagnostics["masses"].append(summary.captured_mass.cpu())
            epoch_diagnostics["ess_values"].append(ess.cpu())
            draws += 1
            print("Class2D", epoch, cursor, "R", round(radius, 2), "batch", draws, flush=True)
        if stopped and cursor == 0:
            return 76
        del model
        with timer.section("polar_class_normal_update"):
            class_translation = templates.real.new_zeros((cfg["classes"], 2))
            center_diagnostics = {}
            relative = None
            averages = None
            if cursor >= n and average_output:
                # Pure data estimate. Neither the warm start nor any pseudo-observation
                # is taken from the reference. Never replace a fixed search template.
                averages, relative = update.solve(torch.zeros_like(templates), 1/tau[shell],
                    iterations=cfg["pcg_iterations"], rtol=cfg["pcg_rtol"])
                averages = mask_stage0_templates(averages, window, radial, radius)
                if not torch.isfinite(averages).all():
                    raise FloatingPointError("Nonfinite output-only class averages")
            elif cursor >= n and update is not None:
                updated, relative = update.solve(templates, 1/tau[shell],
                    iterations=cfg["pcg_iterations"], rtol=cfg["pcg_rtol"])
                blended = templates.lerp(updated, .6)
                if stable_center:
                    gauge = None
                    if use_gauge:
                        # Checkpointed batches are in shuffled acquisition order.
                        # Only the per-particle summaries are in original stack order.
                        gauge = gauge_center_shift(
                            torch.cat(epoch_diagnostics["pose_moments"]), class_prob[order], edge_mass[order],
                            sigma=cfg["sigma_px"], max_shift_px=cfg["recenter_max_px"],
                            deadband_px=cfg["stop_recenter_px"], **cfg["pose_gauge"])
                    templates, class_translation, center_diagnostics = stable_stage0_update(
                        blended, window, radial, radius, cfg, probes if move_centers else None, gauge=gauge)
                else:
                    templates, class_translation = center_stage0_templates(
                        blended, window, centroid_window, radial, radius, cfg)
            rho = torch.fft.fftshift(torch.fft.irfft2(templates, s=(box, box)), dim=(-2, -1))
            if averages is not None:
                wf.save_map(path / "references.mrc", rho, pixel)
                rho = torch.fft.fftshift(torch.fft.irfft2(averages, s=(box, box)), dim=(-2, -1))
        row = dict(epoch=epoch, cursor=cursor, epoch_complete=cursor >= n, radius=radius, cutoff_A=box*pixel/radius,
            ht_sum_mean=float(torch.cat(epoch_diagnostics["weight_sums"]).mean()),
            sampled_posterior_mass_median=float(torch.cat(epoch_diagnostics["masses"]).median()),
            ess_median=float(torch.cat(epoch_diagnostics["ess_values"]).median()), sigma_median_px=float(sigmas.median()),
            reliable_fraction=float(reliability.float().mean()), negative_fraction=float((rho<0).float().mean()),
            class_recenter_max_px=float(class_translation.norm(dim=-1).max()),
             expanded_fraction=float(expanded.float().mean()),
             edge_fraction=float((edge_mass >= .05).float().mean()),
             median_shift_px=float(means.norm(dim=1).median()),
             class_confidence_median=float(class_prob.amax(1).median()),
             class_counts=class_prob.sum(0).tolist(),
            compute_seconds=total+time.perf_counter()-start, peak_vram_bytes=torch.cuda.max_memory_allocated())
        if relative is not None:
            row.update(pcg_relative_median=float(relative.median()),
                       pcg_relative_max=float(relative.max()))
        if fixed is not None:
            row.update(average_output=averages is not None)
            if relative is not None:
                row["pcg_per_class"] = relative.cpu().tolist()
        if search and cursor >= n:
            if stable_center:
                grid_centers = None
                row["centering_active"] = move_centers
                if move_centers:
                    grid_centers = next_stage0_centers(
                        means, order, epoch_diagnostics["frame_samples"], class_translation, cfg["angles"])
                    row.update(class_center={k: v.cpu().tolist() for k, v in center_diagnostics.items()},
                               grid_transport_max_px=float((grid_centers-means).norm(dim=1).max()))
            classes = class_prob.argmax(1)
            change = float((classes != previous_classes).float().mean()) if previous_classes is not None else 1.
            motion = (means - previous_epoch_means).norm(dim=1)
            row.update(class_change_fraction=change, shift_change_p90_px=float(motion.quantile(.9)),
                       class_translation_px=class_translation.tolist(), frozen=fixed is not None or update is None)
            previous_classes = classes
            if fixed is None and update is not None:
                # Only complete M steps can establish convergence. Frozen maps
                # have zero recentering by construction.
                steady = (row["class_recenter_max_px"] <= cfg["stop_recenter_px"]
                          and row["shift_change_p90_px"] <= cfg["stop_shift_p90_px"]
                          and change <= cfg["stop_change"])
                last = next((r for r in reversed(history) if r["epoch_complete"]), {})
                row["steady_updates"] = last.get("steady_updates", 0) + 1 if steady else 0
                if epoch+1 >= cfg["min_updates"] and row["steady_updates"] >= cfg["stop_after"]:
                    freeze_epoch = epoch+1
                    epoch_limit = freeze_epoch+2
            row.update(freeze_epoch=freeze_epoch, epoch_limit=epoch_limit)
        history.append(row)
        if cursor >= n:
            if diagnostic is not None:
                np.savez(path / "pose_consistency.npz", **{k: v.numpy() for k, v in agreement.items()})
            previous_epoch_means = means.clone()
            epoch += 1
            cursor = 0
            order = torch.randperm(n, generator=gen)
            epoch_diagnostics = dict(weight_sums=[], masses=[], ess_values=[])
        # Statistics live on the current grid only. A new radius gets a fresh
        # accumulator, while an interrupted epoch resumes with its exact sums.
        partial_stats = (dict(cross=update.cross.cpu(), energy=update.energy.cpu())
                         if cursor and update is not None else None)
        del update
        extra = (dict(anchor=anchor, previous_classes=previous_classes, freeze_epoch=freeze_epoch)
                 if search else {})
        if stable_center:
            extra["grid_centers"] = grid_centers
        wf.save_state(checkpoint, dict(config=cfg, templates=templates.cpu(), epoch=epoch, cursor=cursor,
            draws=draws, order=order, rng=gen.get_state(), means=means, sigmas=sigmas, reliable=reliability,
            history=history, compute_seconds=row["compute_seconds"], operators=timer.records,
            previous_epoch_means=previous_epoch_means, stable_epochs=stable_epochs,
             expanded=expanded, class_prob=class_prob, edge_mass=edge_mass,
            epoch_polar_stats=partial_stats, epoch_diagnostics=epoch_diagnostics, **extra))
        wf.jsave(path / "trajectory.json", history)
        wf.jsave(path / "metrics.json", dict(**row, operators=timer.records, complete=epoch==epoch_limit))
        if fixed is None or averages is not None:
            wf.save_map(path / "classes.mrc", rho, pixel)
        np.savez(path / "centering.npz", shifts=means.numpy(), sigma_px=sigmas.numpy(),
                 reliable=reliability.numpy(), edge_mass=edge_mass.numpy(),
                 class_prob=class_prob.numpy(), class_id=class_prob.argmax(1).numpy())
        if search and row["epoch_complete"]:
            shutil.copyfile(path / "centering.npz", path / f"centering_epoch_{epoch:02d}.npz")
        if fixed is not None and averages is None:
            if stopped:
                return 76
            continue
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = min(8, math.ceil(math.sqrt(2 * cfg["classes"])), cfg["classes"])
        nrows = math.ceil(cfg["classes"] / cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(2*cols, 2*nrows), squeeze=False)
        for i, ax in enumerate(axes.flat):
            ax.axis("off")
            if i >= cfg["classes"]:
                continue
            ax.imshow(rho[i].cpu(), cmap="gray")
            ax.set_title(str(i))
        fig.tight_layout()
        fig.savefig(path / "classes.png", dpi=300)
        plt.close(fig)
        if getattr(args, "isolated_stage0", False) and row["epoch_complete"] and relative is not None:
            shutil.copyfile(path / "classes.png", path / f"classes_epoch_{epoch:02d}.png")
        if stopped:
            return 76
    return 0 if epoch == epoch_limit else 75


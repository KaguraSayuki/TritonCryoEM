"""Guarded EMPIAR-10335 fused-operator experiment; no reference input accepted.

Run from the repository with PYTHONDONTWRITEBYTECODE=1. Checkpoints belong to
blind/fused_wmma_v4 only. A failed blind gate stops downstream refinement.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import faulthandler
import signal

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
# Default to asynchronous submission, respecting explicit ROCm debug settings.
os.environ.setdefault("HIP_LAUNCH_BLOCKING", "0")
os.environ.setdefault("AMD_SERIALIZE_KERNEL", "0")
os.environ.setdefault("AMD_SERIALIZE_COPY", "0")
os.environ.setdefault("HSA_ENABLE_SDMA", "0")
sys.dont_write_bytecode = True
faulthandler.enable()
if hasattr(signal, "SIGUSR1"):
    faulthandler.register(signal.SIGUSR1, all_threads=True)
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
DATA = Path(
    os.environ.get(
        "TRITON_CRYOEM_DATA",
        "F:/triton_cryoem_data/empiar_10335_blind" if os.name == "nt" else "/mnt/f/triton_cryoem_data/empiar_10335_blind",
    )
)
INPUT = DATA / "blind"
OUT = INPUT / "fused_wmma_v4"


def guard():
    """Deny protected data reads in every worker, including the STAR basename."""
    if getattr(sys, "_fused_blind_guard", False):
        return

    def audit(event, args):
        if event not in ("open", "os.listdir", "os.scandir") or not args:
            return
        if not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = os.path.realpath(os.fsdecode(args[0])).replace("\\", "/").lower()
        forbidden = ("emd_20907", "emd-20907", "run_data.star", "6j6k")
        data_prefix = os.path.realpath(DATA).replace("\\", "/").lower().rstrip("/")+"/"
        protected_directory = p.startswith(data_prefix) and any(
            x in p+"/" for x in ("/oracle_ground_truth/", "/reference/"))
        if protected_directory or any(x in p + "/" for x in forbidden):
            raise PermissionError("Blind guard denied " + p)
        if "/backup_phase1_v0_600step/" in p + "/" and event == "open":
            # Nothing in reconstruction needs even read access to the old run.
            raise PermissionError("Protected standalone comparison backup")

    sys.addaudithook(audit)
    sys._fused_blind_guard = True


guard()
import numpy as np
import torch

from triton_cryoem.ab_initio import (
    _beta, _gradient, _phase, _translation_phase, evaluate_ctf,
    fourier_coordinates, project_fourier, recenter_fourier_volume,
)
from triton_cryoem.bayesian import regularized_gradient_step, strict_lowpass
from triton_cryoem.blind_diagnostics import convergence_gate, morphology
from triton_cryoem.polar_ring_fft import GumbelPoseSummary, PolarRingGrid, PolarRingScorer
from triton_cryoem.protein_size import (
    DEFAULT_SUPPORT_RADIUS_SCALE, protein_diameter_angstrom, size_search_weight, size_support_fractions,
)

torch.set_num_threads(4)
D = 128
PIXEL = 1.072


def jsave(path, value):
    def encode(x):
        if torch.is_tensor(x):
            return x.detach().cpu().tolist()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, default=encode, indent=2, allow_nan=False))
    tmp.replace(path)


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def real(v):
    return torch.fft.fftshift(torch.fft.irfftn(v, s=(D,)*3), dim=(-3, -2, -1))


def fourier(v):
    return torch.fft.rfftn(torch.fft.ifftshift(v, dim=(-3, -2, -1)))


def save_map(path, v, pixel=PIXEL):
    import mrcfile
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(v.detach().cpu().numpy().astype(np.float32))
        m.voxel_size = pixel


class Timer:
    def __init__(self, records=None):
        self.records = records or {}

    @contextmanager
    def section(self, name):
        torch.cuda.synchronize()
        start = time.perf_counter()
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        try:
            yield
        finally:
            b.record()
            torch.cuda.synchronize()
            row = self.records.setdefault(name, dict(wall_seconds=0., gpu_seconds=0., calls=0))
            row["wall_seconds"] += time.perf_counter() - start
            row["gpu_seconds"] += a.elapsed_time(b) / 1000
            row["calls"] += 1


def load_inputs(timer):
    with timer.section("preload_spectra_once"):
        # np.load without mmap owns the complete array; GPU indexing never reads disk.
        observations = torch.from_numpy(np.load(INPUT / "spectra.npy")).cuda()
        ctf = torch.from_numpy(np.load(INPUT / "ctf.npy")).cuda()
        noise = torch.from_numpy(np.load(INPUT / "math_v3/noise_regression.npy")).cuda()
        tau = torch.from_numpy(np.load(INPUT / "math_v3/signal_prior_regression.npy")).cuda()
    if observations.shape != (11402, D, D//2+1) or ctf.shape != (len(observations), 9):
        raise ValueError("Unexpected blind tensor shape")
    if not all(torch.isfinite(x).all() for x in (observations, ctf, noise, tau)):
        raise ValueError("Nonfinite blind inputs")
    if (noise <= 0).any() or (tau <= 0).any():
        raise ValueError("Noise variance and spectral prior must be positive")
    return observations, ctf, noise, tau


def shell_grid(ndim=3, D=D):
    k = detector_axis(D, device="cuda")
    coords = torch.meshgrid(*([k] * (ndim-1)), torch.arange(D//2+1, device="cuda", dtype=k.dtype), indexing="ij")
    radius = sum(x*x for x in coords).sqrt()
    return radius, radius.round().long().clamp_max(D//2)


def detector_axis(d, *, device):
    # fftfreq(d) * d can miss integer nodes for e.g. d=96. The FFT proposal
    # requires exact integer detector coordinates, including the Nyquist sign.
    return torch.fft.ifftshift(torch.arange(-(d//2), (d+1)//2, device=device, dtype=torch.float32))


def shifts_grid(step, extent, *, device="cuda"):
    n = math.ceil(extent / step)
    a = torch.arange(-n, n+1, device=device, dtype=torch.float32) * step
    y, x = torch.meshgrid(a, a, indexing="ij")
    return torch.stack((y.flatten(), x.flatten()), -1)


def shift_prior(shifts, means, sigma):
    p = -(shifts-means[:, None]).square().sum(-1) / (2*sigma[:, None].square())
    return p-p.logsumexp(-1, keepdim=True)


def polar_grid(radius, D=D):
    return PolarRingGrid(D, radius=radius, n_rings=math.ceil(2*radius),
                         bandlimit=63, n_phi=256, device="cuda")


def recenter_classes(templates, max_shift_px=None, *, positive_centroid=False,
                     centroid_window=None, template_window=None):
    """Measure the center on density contrast, then translate the signed map."""
    from triton_cryoem.class2d import box_outer_window, class_center_shift

    rho = torch.fft.fftshift(torch.fft.irfft2(templates, s=(D, D)), dim=(-2, -1))
    if template_window is not None:
        rho = stage0_contrast(rho, template_window)
    if centroid_window is None:
        centroid_window = box_outer_window(D, device=templates.device, dtype=rho.dtype)
    delta = class_center_shift(rho, centroid_window, positive_centroid=positive_centroid,
                               max_shift_px=max_shift_px)
    return translate_classes(templates, delta), delta


def translate_classes(templates, delta):
    D = templates.shape[-2]
    ky = detector_axis(D, device=templates.device)
    kx = torch.arange(D//2+1, device=templates.device)
    ramp = torch.exp(-2j*math.pi/D*(delta[:, 0, None, None]*ky[None, :, None]
                                  +delta[:, 1, None, None]*kx[None, None, :]))
    return templates*ramp


def decode(summary, scorer, shifts):
    v, a = len(scorer.base_rotations), scorer.grid.n_phi
    ids = summary.top_indices
    qi, vi, ai = ids//(v*a), (ids//a) % v, ids % a
    frame = scorer.base_rotations[vi]
    angle = scorer.grid.angles[ai]
    co, si = angle.cos()[..., None], angle.sin()[..., None]
    rotations = torch.stack((frame[..., 0]*co+frame[..., 1]*si,
                             -frame[..., 0]*si+frame[..., 1]*co, frame[..., 2]), -1)
    translations = shifts[torch.arange(len(shifts), device="cuda")[:, None], qi]
    return rotations, translations, qi


def score_shift_groups(scorer, raw, ct, centers, sigmas, noise, radius,
                       shift_step, seed, timer, broad_extent=24.):
    """Keep the minibatch uniform; evaluate broad/narrow shift domains separately.

    Every input particle contributes exactly once; trailing padding is discarded.
    Grouping preserves minibatch membership and HT averaging.
    """
    b, k = len(raw), 15
    fields = {}
    rotations = raw.real.new_empty((b, k, 3, 3))
    translations = raw.real.new_empty((b, k, 2))
    selected_prior = raw.real.new_empty((b, k))
    group_diags, max_q = [], 0
    rings = scorer.grid.coords.norm(dim=-1)
    precision = (rings <= radius)/noise[rings.round().long()]
    narrow = sigmas <= 4.
    for group, mask in enumerate((narrow, ~narrow)):
        ix = mask.nonzero().flatten()
        m = len(ix)
        if not m:
            continue
        # Fix Q per group/stage and bucket N to limit Triton specializations.
        extent = min(12.0, float(broad_extent)) if group == 0 else float(broad_extent)
        pad_n = ((m + 31) // 32) * 32
        padded_ix = torch.cat((ix, ix[-1:].expand(pad_n-m))) if pad_n > m else ix
        offsets = shifts_grid(shift_step, extent)
        shifts = centers[padded_ix, None]+offsets[None]
        lp = shift_prior(shifts, centers[padded_ix], sigmas[padded_ix])
        with timer.section("prepare_polar_observations"):
            prepared = scorer.prepare_observations(raw[padded_ix], ct[padded_ix], shifts=shifts,
                weights=precision, shift_chunk_size=25)
        with timer.section("fused_gumbel_topk"):
            summary, diag = scorer.score_online_lse(None, prepared_observations=prepared,
                shift_log_prior=lp, gumbel_seed=2*seed+group, topk=k,
                temperature=1., view_chunk_size=256, return_diagnostics=True)
            rr, ss, qi = decode(summary, scorer, shifts)
        rr, ss, qi = rr[:m], ss[:m], qi[:m]
        rotations[ix], translations[ix] = rr, ss
        selected_prior[ix] = lp[:m].gather(1, qi)
        for name in ("top_scores", "top_indices", "lse", "perturbed_scores",
                     "threshold", "ht_weights", "normalized_weights"):
            value = getattr(summary, name)[:m]
            if name not in fields:
                fields[name] = value.new_empty((b,)+value.shape[1:])
            fields[name][ix] = value
        group_diags.append(dict(group="narrow" if group == 0 else "broad", particles=m,
                                padded_particles=pad_n,
                                shift_extent_px=extent, **diag))
        max_q = max(max_q, len(offsets))
    return GumbelPoseSummary(**fields), rotations, translations, selected_prior, group_diags, max_q


def preview(volume, path, step, radius):
    rho = real(volume)
    save_map(path / "phase1_c1.mrc", rho)
    metrics = morphology(rho.cpu().numpy(), .98*D/2)
    axis = torch.arange(D, device=rho.device)-D//2
    zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
    outer = zz.square()+yy.square()+xx.square() > (.85*D/2)**2
    metrics["outer_rolloff_squared_density_fraction"] = float(
        rho[outer].square().sum()/rho.square().sum().clamp_min(1e-30))
    gate = convergence_gate(metrics)
    jsave(path / "blind_gate.json", dict(step=step, radius=radius, morphology=metrics, gate=gate))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for j in range(3):
        axes[0, j].imshow(np.take(rho.cpu().numpy(), D//2, axis=j), cmap="gray")
        axes[0, j].set_title(f"Central slice {j}")
        axes[1, j].imshow(rho.sum(j).cpu(), cmap="gray")
        axes[1, j].set_title(f"Projection {j}")
    fig.suptitle(f"Blind C1, step {step}, {D*PIXEL/radius:.2f} A cutoff")
    fig.tight_layout()
    fig.savefig(path / "preview.png", dpi=300)
    plt.close(fig)
    return gate


def _ht_legacy(volume, compact, coords, ct, rotations, translations, ht_weights, ctf, noise, csh):
    """Phase 1 ht_weighted_gradient, including both projection calls per chunk."""
    n, samples = ht_weights.shape
    d, nr = len(volume), n*samples
    rf = rotations.flatten(0, 1).contiguous()
    sf = translations.flatten(0, 1).contiguous()
    pw = (ht_weights*samples).float().flatten().contiguous()
    gn, gd = torch.zeros_like(volume), torch.zeros_like(volume.real)
    residual_power = volume.real.new_zeros(len(coords))
    cart_score = volume.real.new_empty(nr)
    for lo in range(0, nr, 128):
        hi = min(nr, lo+128)
        which = torch.arange(lo, hi, device=volume.device)//samples
        yy, cc = compact[which], ctf[which]
        gj, dj, _ = _gradient(
            volume, yy, coords, cc, ct[which].contiguous(), rf[lo:hi], sf[lo:hi], d, True,
            frequency_weights=1/noise[csh], particle_weights=pw[lo:hi],
        )
        gn += gj*((hi-lo)/nr)
        gd += dj*((hi-lo)/nr)
        pred = cc*project_fourier(volume, rf[lo:hi], coords)
        aligned = yy*_phase(coords, sf[lo:hi], d)
        residual_power += ((pred-aligned).abs().square()*pw[lo:hi, None]).sum(0)/nr
        cart_score[lo:hi] = (
            (2*(aligned*pred.conj()).real-pred.abs().square())*_beta(coords)/(2*noise[csh])
        ).sum(-1)
    return gn, gd, residual_power, cart_score


def phase1(args):
    from triton_cryoem.class2d import box_outer_window
    path = OUT / ("phase1_pilot" if args.pilot else "phase1")
    path.mkdir(parents=True, exist_ok=True)
    cfg = dict(seed=10335061, iterations=600, batch=args.batch, samples=15,
               shift_convention="cartesian-shift-v1",
               D=D, initial_radius=8., final_radius=D*PIXEL/6.,
               buckets=[8, 12, 16, 20, 24], views=[512, 1024, 2048, 3072, 4096],
               angles=256, shift_steps=[3., 3., 1.5, 1.5, 1.5],
               shift_sigma_px=10., broad_extent_px=24., symmetry="C1",
               outer_window_inner=.85, outer_window_outer=.98, positivity=False,
               posterior="Gumbel Top-15 with exact K+1 certificate; raw HT statistics",
               likelihood_note="Polar quadrature E-step and Cartesian trilinear M-step are distinct discretizations; log-score mismatch is measured, not claimed zero.",
               momentum=.9, learning_rate=.35, recenter_interval=12)
    jsave(path / "config.json", cfg)
    timer = Timer()
    obs, cp, noise, tau = load_inputs(timer)
    n = len(obs)
    radius3, shell3 = shell_grid()
    prior = 1/(n*tau[shell3])
    window = box_outer_window(D, ndim=3, device="cuda")
    gen = torch.Generator().manual_seed(cfg["seed"])
    checkpoint = path / "checkpoint.pt"
    history, total, step, cursor = [], 0., 0, 0
    volume = torch.fft.rfftn(torch.randn((D, D, D), generator=gen).cuda() * (.05 / math.sqrt(D**3)))
    moment, metric = torch.zeros_like(volume), torch.zeros_like(volume.real)
    order = torch.randperm(n, generator=gen)
    centers, sigmas = torch.zeros(n, 2, device="cuda"), torch.full((n,), 10., device="cuda")
    center_path = OUT / "stage0/centering.npz"
    if center_path.exists() and not args.no_center:
        cent = np.load(center_path)
        candidate = torch.from_numpy(cent["shifts"]).cuda()
        sigma = torch.from_numpy(cent["sigma_px"]).cuda()
        confident = torch.from_numpy(cent["reliable"]).cuda().bool()
        centers = torch.where(confident[:, None], candidate, centers)
        sigmas = torch.where(confident, sigma.clamp_min(3.5), sigmas)
    assigned_r = torch.eye(3).repeat(n, 1, 1)
    assigned_s = torch.zeros(n, 2)
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=False)
        if state["config"] != cfg:
            raise ValueError("Checkpoint configuration mismatch")
        volume, noise = state["volume"].cuda(), state["noise"].cuda()
        moment, metric = state["moment"].cuda(), state["metric"].cuda()
        centers, sigmas = state["centers"].cuda(), state["sigmas"].cuda()
        step, cursor, order = state["step"], state["cursor"], state["order"]
        history, total = state["history"], state["compute_seconds"]
        timer.records = state["operators"]
        assigned_r, assigned_s = state["R"], state["S"]
        gen.set_state(state["rng"])
    else:
        save_state(path / "initial_white_noise.pt", dict(volume=volume.cpu(), seed=cfg["seed"]))
    start = time.perf_counter()
    initial_step = step
    torch.cuda.reset_peak_memory_stats()
    while step < cfg["iterations"]:
        if (path / "STOP").exists():
            return 76
        stage = min(4, step//120)
        bucket = cfg["buckets"][stage]
        radius = min(float(bucket), cfg["final_radius"])
        views, shift_step = cfg["views"][stage], cfg["shift_steps"][stage]
        if cursor >= n:
            order, cursor = torch.randperm(n, generator=gen), 0
        ids = order[cursor:min(n, cursor+cfg["batch"])]
        cursor += len(ids)
        gid = ids.cuda()
        raw, ct = obs[gid], cp[gid]
        coords = fourier_coordinates(D, radius, device="cuda")
        csh = coords.float().norm(dim=-1).round().long()
        compact = raw[:, coords[:, 1] % D, coords[:, 0]].contiguous()
        with timer.section("build_wmma_templates"):
            grid = polar_grid(float(bucket))
            scorer = PolarRingScorer(volume, grid=grid, n_views=views,
                                     oversample=2, matrix_dtype=torch.float16, active_radius=radius)
        summary, rotations, translations, selected_prior, diag, q_count = score_shift_groups(
            scorer, raw, ct, centers[gid], sigmas[gid], noise, radius,
            shift_step, cfg["seed"]+step, timer, cfg["broad_extent_px"])
        with timer.section("ht_weighted_gradient"):
            if volume.is_cuda and torch.version.hip:
                from triton_cryoem._mstep import ht_gradient
                gn, gd, residual_power, cart_score = ht_gradient(
                    volume, compact, coords, ct, rotations, translations,
                    summary.ht_weights, noise[csh], method="auto")
            else:
                gn, gd, residual_power, cart_score = _ht_legacy(
                    volume, compact, coords, ct, rotations, translations,
                    summary.ht_weights, evaluate_ctf(ct, coords, D), noise, csh)
            mismatch = cart_score.reshape(len(ids), -1)+selected_prior-summary.top_scores
        # Store a coherent sampled R/S pair; marginal shift moments are diagnostics.
        assigned_r[ids] = rotations[:, 0].cpu()
        assigned_s[ids] = translations[:, 0].cpu()
        with timer.section("linear_wiener_update"):
            moment = cfg["momentum"]*moment+(1-cfg["momentum"])*gn
            metric = cfg["momentum"]*metric+(1-cfg["momentum"])*gd
            bias = 1-cfg["momentum"]**(step+1)
            rate = cfg["learning_rate"]*(1+step/120)**(-.6)
            volume = regularized_gradient_step(volume, moment/bias, metric/bias, prior, rate=rate)
            volume = strict_lowpass(fourier(real(strict_lowpass(volume, radius))*window), radius)
            if (step+1) % cfg["recenter_interval"] == 0:
                volume, translation = recenter_fourier_volume(volume, radius=radius)
                moment = moment*_translation_phase(moment, translation)
                # The shift prior is experimental image centering, not learned 3D poses.
                assigned_s -= torch.einsum("nji,j->ni", assigned_r, translation.cpu())[:, [1, 0]]
            sums = torch.zeros(65, device="cuda").scatter_add_(0, csh, residual_power)
            counts = torch.bincount(csh, minlength=65).float()
            active = counts > 0
            active[0] = False
            ema_rate = len(ids)/n
            estimate = sums/counts.clamp_min(1)
            noise[active] = ((1-ema_rate)*noise[active]+ema_rate*estimate[active]).clamp_min(.01)
        step += 1
        row = dict(step=step, radius=radius, cutoff_A=D*PIXEL/radius, views=views,
                   shifts=q_count, shift_step_px=shift_step, angles=256,
                   ht_weight_sum_mean=float(summary.ht_weights.sum(1).mean()),
                   ht_ess_median=float((1/summary.normalized_weights.square().sum(1)).median()),
                   sampled_posterior_mass_median=float(summary.captured_mass.median()),
                   polar_cartesian_log_ratio_sd_median=float(mismatch.std(1).median()),
                   template_truncation_norm_max=float(scorer.template_truncation_norm.max()),
                   negative_voxel_fraction=float((real(volume)<0).float().mean()),
                   volume_norm=float(volume.norm()), compute_seconds=total+time.perf_counter()-start,
                   peak_vram_bytes=torch.cuda.max_memory_allocated(), diagnostics=diag)
        history.append(row)
        print("C1", step, "R", radius, "V", views, "Q", q_count,
              "HT", round(row["ht_weight_sum_mean"], 3), "sec", round(row["compute_seconds"], 2), flush=True)
        if step % 12 == 0 or step == cfg["iterations"] or step-initial_step >= args.steps:
            save_state(checkpoint, dict(config=cfg, step=step, cursor=cursor, order=order,
                rng=gen.get_state(), volume=volume.cpu(), noise=noise.cpu(), moment=moment.cpu(),
                metric=metric.cpu(), history=history, compute_seconds=row["compute_seconds"],
                operators=timer.records, R=assigned_r, S=assigned_s, centers=centers.cpu(), sigmas=sigmas.cpu()))
            jsave(path / "trajectory.json", history)
            gate = preview(volume, path, step, radius)
            jsave(path / "metrics.json", dict(compute_seconds=row["compute_seconds"],
                  operators=timer.records, peak_vram_bytes=row["peak_vram_bytes"], gate=gate))
        if step-initial_step >= args.steps and step < cfg["iterations"]:
            return 75
    save_state(path / "phase1.pt", dict(V=volume.cpu(), R=assigned_r, S=assigned_s))
    gate = preview(volume, path, step, radius)
    jsave(OUT / "status.json", dict(stage="phase1", state="gate_passed" if gate["morphology_pass"] else "blind_gate_failed",
          gate=gate, reference_or_oracle_accessed=False))
    return 0 if gate["morphology_pass"] else 76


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
    centered, translation = recenter_classes(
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
        templates = translate_classes(templates, delta)
    elif probes is not None:
        rho = torch.fft.fftshift(torch.fft.irfft2(templates, s=(D, D)), dim=(-2, -1))
        delta, diagnostics = stable_class_center_shift(
            stage0_contrast(rho, window), probes, max_shift_px=cfg["recenter_max_px"],
            deadband_px=cfg["stop_recenter_px"])
        templates = translate_classes(templates, delta)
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
                      box_angstrom=D * PIXEL):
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
        info, diagnostics = translation_proposals(
            obs[:, band], evaluate_ctf(cp, coord, D).to(obs.real.dtype), coord, noise,
            box_size=D, pixel_size=cfg.get("pixel_angstrom", PIXEL), diameter_angstrom=cfg["search_diameter_angstrom"],
            sigma_px=cfg["sigma_px"], grid=shifts_grid(step, extent, device=obs.device),
            score_shell=cfg["coarse_score_shell"], cnn=cnn, sigma_limit_px=cfg.get("reliability_px"))
        info = {k: v.cpu() for k, v in info.items()}
    np.savez(path / "coarse.npz", **{k: v.numpy() for k, v in info.items()})
    jsave(path / "coarse.json", dict(n=len(obs), proposed=int(info["proposed"].sum()),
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
    jsave(path / "frequency_groups.json", dict(radii=grid.radii.tolist(),
        group=masks.long().argmax(0).tolist(), information_fractions=fractions.tolist()))
    return PoseConsistency(model.scorer, masks)


def stage0(args, *, profile=None, destination=None):
    from functools import partial
    box, pixel = (D, PIXEL) if profile is None else (profile.box, profile.pixel)
    make_grid = partial(polar_grid, D=box)
    precisions = partial(stage0_precisions, box_angstrom=box*pixel)
    from triton_cryoem.class2d import (
        PolarClass2D, PolarClass2DNormal, box_outer_window, adaptive_shift_grid, centroid_probe_kernels,
    )
    fixed = getattr(args, "fixed_model", None)
    path = stage0_directory(args) if destination is None else destination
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
    timer = Timer()
    if profile is None:
        obs, cp, noise, tau = load_inputs(timer)
    else:
        with timer.section("preload_spectra_once"):
            obs, cp, noise, tau = profile.load("cuda")
    n = len(obs)
    radial, shell = shell_grid(2, box)
    window = box_outer_window(box, ndim=2, inner_fraction=cfg["particle_window"][0],
                              outer_fraction=cfg["particle_window"][1], device=obs.device)
    probes = centroid_probe_kernels(window) if stable_center and "pose_gauge" not in cfg else None
    grid_centers = None
    centroid_window = None
    if "centroid_window" in cfg:
        inner, outer = cfg["centroid_window"]
        centroid_window = box_outer_window(box, inner_fraction=inner, outer_fraction=outer,
                                           device=obs.device)
    ky = detector_axis(box, device="cuda")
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
                          precisions, jsave, checkpoint.exists())
    jsave(path / "config.json", cfg)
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
                ctf = evaluate_ctf(ct.to(images.real.dtype), grid.coords.reshape(-1, 2), box).reshape(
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
                save_map(path / "references.mrc", rho, pixel)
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
        save_state(checkpoint, dict(config=cfg, templates=templates.cpu(), epoch=epoch, cursor=cursor,
            draws=draws, order=order, rng=gen.get_state(), means=means, sigmas=sigmas, reliable=reliability,
            history=history, compute_seconds=row["compute_seconds"], operators=timer.records,
            previous_epoch_means=previous_epoch_means, stable_epochs=stable_epochs,
             expanded=expanded, class_prob=class_prob, edge_mass=edge_mass,
            epoch_polar_stats=partial_stats, epoch_diagnostics=epoch_diagnostics, **extra))
        jsave(path / "trajectory.json", history)
        jsave(path / "metrics.json", dict(**row, operators=timer.records, complete=epoch==epoch_limit))
        if fixed is None or averages is not None:
            save_map(path / "classes.mrc", rho, pixel)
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


def stage0_directory(args):
    if getattr(args, "fixed_model", None) is not None:
        return OUT / args.fixed_model.name
    # The supervisor and downstream phases keep their original stage0 path.
    # Standalone comparisons can be resumed without touching that checkpoint.
    classes = getattr(args, "classes", 32)
    weight = getattr(args, "search_low_shell_weight", 1.0)
    mass_kda = getattr(args, "search_mass_kda", None)
    isolated = (getattr(args, "isolated_stage0", False) or classes != 32
                or weight != 1.0 or mass_kda is not None)
    name = "stage0_v6" if isolated else "stage0"
    if name == "stage0_v6" and getattr(args, "positive_centroid", True):
        name += "_positive_center"
    if classes != 32:
        name += f"_k{classes}"
    if weight != 1.0:
        name += "_searchlo3_" + str(weight).replace(".", "p")
    if mass_kda is not None:
        name += "_searchmass_" + str(float(mass_kda)).replace(".", "p") + "kda"
    scale = stage0_support_scale(args)
    if scale is not None:
        name += "_support_v1_r" + str(float(scale)).replace(".", "p")
    if getattr(args, "stage0_search", None):
        variant = "_wide_local_v3_" if getattr(args, "legacy_local_centroid", False) else "_wide_stable_v4_"
        name += variant + args.stage0_search
        if getattr(args, "stage0_real_fft", False):
            name += "_realfft"
        if getattr(args, "pose_consistency", False):
            name += "_joint3"
        if getattr(args, "pose_gauge", False):
            name += "_gauge1"
        if getattr(args, "harmonic_reuse", False):
            name += "_reuse1"
        if getattr(args, "cnn_weights", None) is not None:
            payload = json.dumps(args.cnn_weights, sort_keys=True).encode()
            name += "_" + hashlib.sha256(payload).hexdigest()[:12]
    return OUT / (name + ("_pilot" if args.pilot else ""))


def add_refinement_options(parser):
    estep = parser.add_mutually_exclusive_group()
    estep.add_argument("--factorized-estep", action="store_true", default=None,
                       help="Use the optimized Phase 2/3 E-step (default for new runs)")
    estep.add_argument("--legacy-estep", dest="factorized_estep", action="store_false",
                       help="Use the previous Phase 2/3 E-step")
    parser.add_argument("--fp16-coefficients", action="store_true",
                        help="Opt in to scaled FP16 coefficients for Phase 2")
    parser.add_argument("--mstep-method", choices=("auto", "factorized", "scatter64", "legacy"),
                        default="auto", help="Default to factorized FP64 accumulation when eligible")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["stage0", "phase1", "phase2", "c1", "auto", "freeze"])
    add_refinement_options(parser)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--symmetry", default="C1", help="Phase 2 only: screen and impose a point group, e.g. D2")
    parser.add_argument("--phase2-noise-control", action="store_true",
                        help="Use within-half split noise estimates for Phase 2 alignment in a separate run")
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--classes", type=int, default=32,
                        help="Stage0 class count (non-default counts use a separate output directory)")
    weighting = parser.add_mutually_exclusive_group()
    weighting.add_argument("--search-low-shell-weight", type=float, default=1.0,
                        help="Stage0 search weight multiplier for shells 1-3 (0 to 1), leaving class averaging unchanged")
    weighting.add_argument("--search-mass-kda", type=float,
                           help="Total assembly mass in kDa for Stage0 search, template support and centering")
    support = parser.add_mutually_exclusive_group()
    support.add_argument("--support-radius-scale", type=float,
                         help=f"Scale the equivalent radius for template and centroid windows only "
                              f"(default {DEFAULT_SUPPORT_RADIUS_SCALE:.2f}, requires --search-mass-kda)")
    support.add_argument("--no-size-support", dest="size_support", action="store_false",
                         help="Use the previous box windows with --search-mass-kda (search weighting only)")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--isolated-stage0", action="store_true",
                        help="run/resume the Stage0-only comparison in stage0_v6")
    parser.add_argument("--pose-consistency", action="store_true",
                        help="Measure three-band pose agreement on the last frozen Stage0 pass")
    parser.add_argument("--fixed-phase1", type=Path, metavar="DIRECTORY",
                        help="Use fixed C1 or verified D2 Phase1 projections and a blind amplitude per band")
    parser.add_argument("--pose-gauge", action="store_true",
                        help="Use bounded posterior moment centering during early Stage0 updates")
    parser.add_argument("--harmonic-reuse", action="store_true",
                        help="Reuse untapered search harmonics for Stage0 polar normal statistics")
    parser.add_argument("--stage0-search", choices=("global", "proposal", "cnn"),
                        help="Wide mask, early feedback-checked centering and full global refinement. "
                             "Proposal and CNN use shells 1-5 to place the first fine grid only.")
    parser.add_argument("--legacy-local-centroid", action="store_true",
                        help="Reproduce the v3 local squared centroid and uncorrected fine grid")
    parser.add_argument("--stage0-real-fft", action="store_true",
                        help="Use the existing real angular FFT on eligible WMMA observation tiles")
    parser.add_argument("--cnn-weights", type=load_cnn_weights, metavar="JSON",
                        help="Optional ShiftProposalCNN.export_weights() JSON, default analytic filters")
    parser.add_argument("--positive-centroid", action=argparse.BooleanOptionalAction, default=None,
                        help="center on positive contrast (default), retaining signed class maps")
    parser.add_argument("--no-center", action="store_true")
    args = parser.parse_args()
    if args.fixed_phase1 is not None:
        if (args.stage != "stage0" or not args.isolated_stage0 or args.stage0_search != "proposal"
                or args.pose_gauge or args.harmonic_reuse or args.legacy_local_centroid or args.pilot):
            parser.error("--fixed-phase1 requires isolated stage0 proposal without template updates")
        from benchmarks.cryoem.fixed_stage0 import FixedPhase1
        args.fixed_model = FixedPhase1(args.fixed_phase1, args.classes, D, PIXEL)
        if (stage0_directory(args) / "frozen.json").exists():
            parser.error("This fixed-projection result has already been frozen")
    if args.stage not in ("phase2", "c1", "auto") and (
            args.factorized_estep is not None or args.mstep_method != "auto"):
        parser.error("Refinement operator options require phase2, c1 or auto")
    if args.fp16_coefficients and (args.stage != "phase2" or args.factorized_estep is False):
        parser.error("--fp16-coefficients requires the optimized Phase 2 E-step")
    if args.symmetry.strip().upper() != "C1" and args.stage != "phase2":
        parser.error("--symmetry requires stage phase2")
    if args.phase2_noise_control and args.stage != "phase2":
        parser.error("--phase2-noise-control requires stage phase2")
    if args.classes < 1:
        parser.error("--classes must be positive")
    if args.cnn_weights is not None and args.stage0_search != "cnn":
        parser.error("--cnn-weights requires --stage0-search cnn")
    if args.pose_consistency and not args.stage0_search:
        parser.error("--pose-consistency requires --stage0-search")
    if (args.pose_gauge or args.harmonic_reuse) and not args.stage0_search:
        parser.error("--pose-gauge and --harmonic-reuse require --stage0-search")
    if args.pose_gauge and args.legacy_local_centroid:
        parser.error("--pose-gauge cannot be combined with --legacy-local-centroid")
    if (args.legacy_local_centroid or args.stage0_real_fft) and not args.stage0_search:
        parser.error("Stage0 centering and real FFT options require --stage0-search")
    if args.stage0_search and (args.stage != "stage0" or not args.isolated_stage0
                               or args.size_support or args.search_mass_kda is None
                               or args.positive_centroid is False):
        parser.error("--stage0-search requires isolated stage0, --search-mass-kda, "
                     "--no-size-support and positive centering")
    if not 0.0 <= args.search_low_shell_weight <= 1.0:
        parser.error("--search-low-shell-weight must be between 0 and 1")
    if (not args.size_support or args.support_radius_scale is not None) and args.search_mass_kda is None:
        parser.error("Stage0 size support options require --search-mass-kda")
    if args.search_mass_kda is not None:
        try:
            diameter = protein_diameter_angstrom(args.search_mass_kda)
            if args.size_support:
                size_support_fractions(diameter_angstrom=diameter, box_angstrom=D * PIXEL,
                                       radius_scale=stage0_support_scale(args))
        except ValueError as exc:
            parser.error(str(exc))
    if (args.isolated_stage0 or args.classes != 32 or args.search_low_shell_weight != 1.0
            or args.search_mass_kda is not None or args.positive_centroid is not None) and args.stage != "stage0":
        parser.error("Stage0 options require stage0")
    if args.positive_centroid is None:
        args.positive_centroid = args.stage == "stage0"
    OUT.mkdir(parents=True, exist_ok=True)
    env_path = stage0_directory(args) if args.stage == "stage0" else OUT
    env_path.mkdir(exist_ok=True)
    jsave(env_path / "environment.json", dict(torch=torch.__version__, hip=torch.version.hip,
          gpu=torch.cuda.get_device_name(), guard_active=bool(sys._fused_blind_guard),
          reference_or_oracle_accessed=False, timestamp=time.time()))
    if args.stage == "stage0":
        start = time.perf_counter()
        code = stage0(args)
        if code == 0 and args.fixed_phase1 is not None:
            args.fixed_model.finish(env_path, time.perf_counter()-start, jsave)
        return code
    if args.stage == "phase1":
        return phase1(args)
    from benchmarks.cryoem.empiar10335_fused_refine import phase2, phase3, freeze_blind_manifest
    if args.stage == "phase2":
        return phase2(args)
    if args.stage in ("c1", "auto"):
        return phase3(args, args.stage)
    freeze_blind_manifest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

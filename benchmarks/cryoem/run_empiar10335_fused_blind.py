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


def shell_grid(ndim=3, D=None):
    if D is None:
        D = globals()["D"]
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


def polar_grid(radius, D=None):
    if D is None:
        D = globals()["D"]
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



from benchmarks.cryoem._fused_blind_stage0 import (
    _pose_bands,
    _stage0_impl,
    center_stage0_templates,
    initialize_stage0_templates,
    load_cnn_weights,
    mask_stage0_templates,
    next_stage0_centers,
    stable_stage0_update,
    stage0_contrast,
    stage0_precisions,
    stage0_proposal_config,
    stage0_proposals,
    stage0_support_scale,
)


class _WorkflowView:
    def __getattr__(self, name):
        try:
            return globals()[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def stage0(args, *, profile=None, destination=None):
    return _stage0_impl(_WorkflowView(), args, profile=profile, destination=destination)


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

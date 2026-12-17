"""Guarded independent-half global/local refinement for the fused blind run.

No reference, deposited poses, or specified molecular symmetry are inputs.
The phase gates are mandatory and cannot be bypassed with a command-line flag.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from benchmarks.cryoem.run_empiar10335_fused_blind import (
    D, PIXEL, INPUT, OUT, Timer, add_refinement_options, decode, fourier, guard, jsave, load_inputs,
    polar_grid, real, save_map, save_state, shift_prior, shifts_grid,
)

guard()
import numpy as np
import torch
import torch.nn.functional as F

from triton_cryoem.ab_initio import (
    _hermitian, _symmetrize, _symmetrize_statistics, _translation_phase, recenter_fourier_volume,
)
from triton_cryoem.bayesian import strict_lowpass
from triton_cryoem.blind_diagnostics import (
    convergence_gate, first_fsc_crossing, morphology, shell_fsc,
)
from triton_cryoem.class2d import box_outer_window
from triton_cryoem.phase2_noise import local_band_wiener, split_noise_numerator
from triton_cryoem.phase2_peaks import (
    PEAK_ROUNDS, combine_peaks, peak_pass_options, peak_stencils, separated_peaks, shift_log_mass,
)
from triton_cryoem.polar_ring_fft import PolarRingScorer, _gather_half, _oversampled_half
from triton_cryoem.polar_symmetry import lattice_subgroup, map_symmetry_frame, view_chunk
from triton_cryoem.refinement_v2 import (
    InVRAMAccumulator, _backproject_source_whitened_v2,
    accumulate_whitened_soft_mstep_batch, build_bcc_so3_cone_grid,
    build_shift_stencil, select_posterior_topk, triton_estep_local_cone,
    triton_estep_local_cone_rescorable, triton_refine_defocus_1d,
)
from triton_cryoem.relion_bridge import compact_disk, unfiltered_real_map
from triton_cryoem.symmetry import (
    build_point_group, detect_symmetry_from_c1, symmetrize_volume_fourier,
)


def radial_grid(size, device="cpu", dtype=torch.float32):
    k = torch.fft.fftfreq(size, device=device, dtype=dtype)*size
    z, y, x = torch.meshgrid(k, k, torch.arange(size//2+1, device=device, dtype=dtype), indexing="ij")
    return (x*x+y*y+z*z).sqrt()


def window_and_lowpass(volume, radius):
    """Signed linear outer window, followed by an exact Fourier cutoff."""
    d = volume.shape[0]
    rho = torch.fft.fftshift(torch.fft.irfftn(strict_lowpass(volume, radius), s=(d,)*3), dim=(0, 1, 2))
    window = box_outer_window(d, ndim=3, device=volume.device, dtype=volume.real.dtype)
    return strict_lowpass(torch.fft.rfftn(torch.fft.ifftshift(rho*window, dim=(0, 1, 2))), radius)


def require_phase1(path=None):
    path = OUT/"phase1" if path is None else Path(path)
    needed = [path/"phase1.pt", path/"checkpoint.pt", path/"blind_gate.json"]
    if not all(p.is_file() for p in needed):
        raise RuntimeError("Phase 1 must finish and save its final model before Phase 2")
    record = json.loads((path/"blind_gate.json").read_text())
    checkpoint = torch.load(path/"checkpoint.pt", map_location="cpu", weights_only=False)
    expected = checkpoint["config"].get("iterations", 600)
    if checkpoint.get("step") != expected or expected != 600 or record.get("step") != expected:
        raise RuntimeError("Phase 1 final 600-step checkpoint and gate do not agree")
    if not record.get("gate", {}).get("morphology_pass", False):
        raise RuntimeError("Phase 1 blind morphology gate failed")
    if record.get("radius", 0) < D*PIXEL/6.-1e-5:
        raise RuntimeError("Phase 1 has not reached the 6 A cutoff")
    return record


def make_common_seed(volume, pixel=PIXEL):
    radius = len(volume)*pixel/6.
    seed = window_and_lowpass(volume, radius)
    seed, translation = recenter_fourier_volume(seed, radius=radius)
    seed = strict_lowpass(seed, radius)
    outside = radial_grid(len(seed), seed.device) > radius
    if torch.count_nonzero(seed[outside]):
        raise AssertionError("Shared seed contains frequencies above 6 A")
    return seed, translation


@torch.no_grad()
def prepare_symmetry_seed(seed, symmetry, radius, *, report_path=None):
    """Orient one strictly low-pass C1 seed before initializing any particle poses.

    Only the seed is used for the provisional screen. No cross-half significance
    is inferred from this screen or from subsequent symmetry-constrained maps.
    """
    name = symmetry.strip().upper()
    group = build_point_group(name, device=seed.device, dtype=seed.real.dtype)
    if name == "C1":
        return seed, None
    seed = strict_lowpass(seed, radius)
    result = detect_symmetry_from_c1(
        seed.cpu(), seed_radius=radius, manual_symmetry=name, candidate_groups=(),
        min_cross=.5, max_relative_loss=.5, seed=10335092,
    )
    result["screen_thresholds"] = dict(min_cross=.5, min_cross_ratio=.5)
    if report_path is not None:
        jsave(report_path, result)
    if not result["manual_validation"]["passed"]:
        raise ValueError(f"{name} is not supported by the held-out seed frequencies")
    return _orient_symmetry_seed(seed, group, radius, result["candidates"][0]), group


def prepare_auto_symmetry_seed(seed, radius, *, report_path=None, supported_groups=None,
                               fundamental_domain=False, candidate_groups=None):
    """Screen the C1 seed before alignment. Restrict dispatch only after ranking.

    A single-seed screen supports an experimental constrained solve. It does
    not certify a reduced view grid or an independent symmetry measurement.
    """
    seed = strict_lowpass(seed, radius)
    options = {} if candidate_groups is None else dict(candidate_groups=tuple(candidate_groups))
    result = detect_symmetry_from_c1(
        seed.cpu(), seed_radius=radius, min_cross=.5, max_relative_loss=.5, seed=10335092,
        **options,
    )
    selected = result["selected_group"]
    allowed = selected and (supported_groups is None or selected in supported_groups)
    name = selected if allowed else "C1"
    result.update(input_group="C1", applied_group=name, view_reduction=False,
                  screen_thresholds=dict(min_cross=.5, min_cross_ratio=.5))
    group = None
    if name != "C1":
        fit = next(row for row in result["candidates"] if row["name"] == name)
        if fundamental_domain:
            # Compose the basis change before the single seed interpolation.
            # Keep the detector fit and its original center in the report.
            change, matrices = map_symmetry_frame(name)
            fit = dict(fit, U_align=(change @ np.asarray(fit["U_align"])).tolist())
            group = torch.tensor(matrices, device=seed.device, dtype=seed.real.dtype)
            order = len(lattice_subgroup(group))
            result.update(canonical_to_map=change.tolist(), U_map=fit["U_align"],
                          map_group=matrices.tolist(), lattice_order=order,
                          view_reduction=order > 1, check_per_template=True)
        else:
            group = build_point_group(name, device=seed.device, dtype=seed.real.dtype)
        seed = _orient_symmetry_seed(seed, group, radius, fit)
    if report_path is not None:
        jsave(report_path, result)
    return seed, group, name


def _orient_symmetry_seed(seed, group, radius, fit):
    frame = torch.as_tensor(fit["U_align"], device=seed.device, dtype=seed.real.dtype)
    center = torch.as_tensor(fit["center_xyz_px"], device=seed.device, dtype=seed.real.dtype)
    # U maps old xyz columns into canonical group axes. Resample once in
    # the inverse direction, then reuse exact lattice rotations for D2.
    fine = _oversampled_half(seed * _translation_phase(seed, -center), 3, 2)
    d = len(seed)
    iz, iy, ix = torch.where(radial_grid(d, seed.device) <= radius)
    q = torch.stack([ix, (iy+d//2) % d-d//2, (iz+d//2) % d-d//2], dim=-1)
    canonical = torch.zeros_like(seed).contiguous()
    canonical[iz, iy, ix] = _gather_half(fine, (q.to(frame.dtype) @ frame)*2, 3, "cubic")
    aligned = _symmetrize(_hermitian(canonical), group, radius)
    return strict_lowpass(aligned, radius)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _snapshot(path, payload):
    def cpu(x):
        if torch.is_tensor(x):
            return x.detach().cpu()
        if isinstance(x, dict):
            return {k: cpu(v) for k, v in x.items()}
        if isinstance(x, list):
            return [cpu(v) for v in x]
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    save_state(path, cpu(payload))


def _source_precision(noise, radius, size=D):
    k = torch.fft.fftfreq(size, device=noise.device)*size
    y, x = torch.meshgrid(k, torch.arange(size//2+1, device=noise.device, dtype=k.dtype), indexing="ij")
    r = (x*x+y*y).sqrt()
    # Real-space zero padding changes Fourier grid spacing, not physical apix.
    source_r = r*(D/size)
    lo = source_r.floor().long().clamp_max(len(noise)-2)
    frac = (source_r-lo).clamp(0, 1)
    variance = noise[lo]*(1-frac)+noise[lo+1]*frac
    precision = (r <= radius)/variance
    precision[0, 0] = 0
    return precision.flatten()


def _wiener(acc, tau, radius, *, native_size=D, group=None, second=None):
    """A split solve keeps the original total sufficient statistics and prior."""
    def statistics(part):
        b, d = part.finalize_fp64()
        return (b, d) if group is None else _symmetrize_statistics(b, d, group, radius)

    numerator, normal = statistics(acc)
    if second is not None:
        b, d = statistics(second)
        proxy = split_noise_numerator(numerator, normal, b, d)
        numerator, normal = numerator+b, normal+d
    r = radial_grid(acc.D, acc.device, torch.float64)
    source_r = r*(native_size/acc.D)
    lo = source_r.floor().long().clamp_max(len(tau)-2)
    frac = (source_r-lo).clamp(0, 1)
    prior_variance = tau.double()[lo]*(1-frac)+tau.double()[lo+1]*frac
    denominator = normal+prior_variance.reciprocal()
    estimate = window_and_lowpass((numerator/denominator).to(torch.complex64), radius)
    if second is None:
        return estimate
    return estimate, window_and_lowpass((proxy/denominator).to(torch.complex64), radius)


def save_noise_controlled_average(path, maps, radius):
    """Output only. Never send the merged estimate back to either half."""
    a, b = maps
    filtered, bands = local_band_wiener(
        (a+b)*.5, (a-b)*.5, radius=radius, protected_radius=D*PIXEL/6.)
    save_map(path/"average_denoised.mrc", real(filtered))
    jsave(path/"average_denoised.json", dict(
        method="local band Wiener, half difference", display_only=True,
        raw_halves_used_for_fsc=True, protected_cutoff_A=6., radius=radius,
        sigma_px=4., bands=bands))


def _split_order(ids, batch):
    """Shuffle particles inside one half, keeping all poses of a particle together."""
    if len(ids) <= batch:
        raise ValueError("Within-half noise estimation requires at least two batches")
    generator = torch.Generator(device="cpu").manual_seed(10335107)
    return ids[torch.randperm(len(ids), generator=generator).to(ids.device)]


def _global_backproject(acc, images, ctf, rotations, shifts, posterior, precision, radius,
                        *, method="auto"):
    n, keep = posterior.shape
    size = images.shape[-2]
    if method not in ("legacy", "auto", "centered", "scatter64", "factorized"):
        raise ValueError(f"Unknown global M-step method {method!r}")
    if (method != "legacy" and acc.mode == "fp64" and acc.D == size and size % 2 == 0
            and 0 < keep <= 512 and 0 <= math.ceil(radius) < size//2-1
            and precision.ndim == 1
            and (method != "auto" or (acc.num.is_contiguous() and acc.den.is_contiguous()))):
        from triton_cryoem._mstep import global_mstep
        return global_mstep(acc, images, ctf, rotations, shifts, posterior, precision, radius,
                            method)
    ky = torch.fft.fftfreq(size, device=images.device)*size
    kx = torch.arange(size//2+1, device=images.device)
    for lo in range(0, n*keep, 128):
        hi = min(n*keep, lo+128)
        pose = torch.arange(lo, hi, device=images.device)
        particle = pose//keep
        ss = shifts.reshape(-1, 2)[pose]
        ramp = torch.exp(2j*math.pi/size*(ss[:, 0, None, None]*ky[None, :, None]
                                         +ss[:, 1, None, None]*kx[None, None, :]))
        aligned = (images[particle]*ramp).contiguous()
        gn, gd = _backproject_source_whitened_v2(aligned, precision,
            rotations.reshape(-1, 3, 3)[pose].contiguous(), ctf[particle].contiguous(),
            posterior.flatten()[pose].float().contiguous(), r_cut=math.ceil(radius))
        acc.add_batch(gn, gd)


_CENTERING_VERSION = "fixed-half-fourier-v1-cartesian-shift-v1"


def _require_centering_version(state, path):
    if state.get("centering_version") != _CENTERING_VERSION:
        raise ValueError(
            f"Incompatible Phase2 centering checkpoint: {path}; "
            f"expected {_CENTERING_VERSION!r}. Use a fresh Phase2 output directory; "
            "the existing checkpoint has not been deleted."
        )


def _centering_band(d):
    cutoff = d*PIXEL/8.
    limit = min(int(np.floor(cutoff)), (d-1)//2)
    signed = np.arange(-limit, limit+1)
    z, y, x = np.meshgrid(signed, signed, np.arange(limit+1), indexing="ij")
    xyz = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1)
    squared = (xyz*xyz).sum(axis=1)
    return xyz[(squared > 0) & (squared <= cutoff*cutoff)]


def _make_centering_anchor(volume):
    """Freeze only the first corrected half-map's low-frequency coefficients."""
    d = volume.shape[0]
    xyz = _centering_band(d)
    indices = torch.as_tensor(xyz[:, [2, 1, 0]].copy(), device=volume.device)
    values = volume[indices[:, 0] % d, indices[:, 1] % d, indices[:, 2]]
    return dict(size=d, values=values.detach().cpu().clone())


def _center_global_volume(volume, *, radius, anchor):
    d = volume.shape[0]
    if anchor is None:
        corrected, translation = recenter_fourier_volume(
            volume, radius=min(radius, d*PIXEL/6.))
        return corrected, translation, dict(
            method="initial_centroid", status="applied",
            translation_norm_px=float(translation.norm()))

    details = dict(method="fixed_half_fourier_correlation", status="rejected")
    zero = torch.zeros(3, device=volume.device, dtype=volume.real.dtype)

    def reject(reason):
        details["reason"] = reason
        return volume, zero, details

    if not np.isfinite(radius) or radius <= 0:
        return reject("invalid_radius")
    if not bool(torch.isfinite(volume).all()):
        return reject("nonfinite_volume")
    if isinstance(anchor, torch.Tensor):
        if anchor.shape != volume.shape:
            return reject("incompatible_anchor")
        anchor = _make_centering_anchor(anchor)
    if not isinstance(anchor, dict) or anchor.get("size") != d:
        return reject("incompatible_anchor")
    values = anchor.get("values")
    xyz = _centering_band(d)
    if not isinstance(values, torch.Tensor) or values.shape != (len(xyz),):
        return reject("incompatible_anchor")
    if not bool(torch.isfinite(values).all()):
        return reject("nonfinite_anchor")

    cutoff = min(float(radius), d*PIXEL/8.)
    selected = (xyz*xyz).sum(axis=1) <= cutoff*cutoff
    xyz = xyz[selected]
    details.update(fit_radius=cutoff, coefficient_count=len(xyz))
    if len(xyz) < 3:
        return reject("underconstrained_band")
    indices = torch.as_tensor(xyz[:, [2, 1, 0]].copy(), device=volume.device)
    moving = volume[indices[:, 0] % d, indices[:, 1] % d, indices[:, 2]]
    moving = moving.detach().cpu().numpy().astype(np.complex128)
    fixed = values.detach().cpu().numpy()[selected].astype(np.complex128)
    weights = np.where(xyz[:, 0] == 0, 1., 2.)
    moving_energy = float(np.sum(weights*np.abs(moving)**2))
    fixed_energy = float(np.sum(weights*np.abs(fixed)**2))
    details.update(moving_energy=moving_energy, anchor_energy=fixed_energy)
    if not np.isfinite([moving_energy, fixed_energy]).all():
        return reject("nonfinite_energy")
    if moving_energy <= 0 or fixed_energy <= 0:
        return reject("zero_energy")

    cross = weights*(moving/np.sqrt(moving_energy))*np.conj(fixed/np.sqrt(fixed_energy))
    k = xyz.astype(np.float64)*(2.*np.pi/d)
    geometry = k.T @ (np.abs(cross)[:, None]*k)
    eigenvalues = np.linalg.eigvalsh(geometry)
    if eigenvalues[0] <= max(1e-10, eigenvalues[-1]*1e-4):
        return reject("underconstrained_spectrum")

    def objective(translation):
        phased = cross*np.exp(-1j*(k @ translation))
        return -float(phased.real.sum()), -(k.T @ phased.imag)

    from scipy.optimize import minimize

    initial_score = -objective(np.zeros(3, dtype=np.float64))[0]
    details["initial_correlation"] = initial_score
    result = minimize(objective, np.zeros(3, dtype=np.float64), jac=True,
                      method="BFGS", options=dict(gtol=1e-8, maxiter=200))
    details.update(optimizer_success=bool(result.success),
                   optimizer_message=str(result.message),
                   iterations=int(result.nit))
    if not np.isfinite(result.x).all():
        return reject("nonfinite_fit")
    loss, gradient = objective(result.x)
    peak = -loss
    norm = float(np.linalg.norm(result.x))
    details.update(peak_correlation=peak, fitted_translation_norm_px=norm,
                   gradient_norm=float(np.linalg.norm(gradient)))
    if not np.isfinite([peak, norm, *gradient]).all():
        return reject("nonfinite_fit")
    if not result.success:
        return reject("unconverged")
    if norm > 4.:
        return reject("translation_exceeds_4_px")
    if peak < initial_score-1e-12:
        return reject("worsening_peak")
    curvature = k.T @ ((cross*np.exp(-1j*(k @ result.x))).real[:, None]*k)
    eigenvalues = np.linalg.eigvalsh(curvature)
    details["curvature_eigenvalues"] = eigenvalues.tolist()
    if peak < .2 or eigenvalues[0] <= max(1e-10, eigenvalues[-1]*1e-4):
        return reject("unreliable_peak")

    from triton_cryoem.ab_initio import _translation_phase

    translation = torch.as_tensor(
        result.x, device=volume.device, dtype=volume.real.dtype)
    applied = translation.detach().cpu().numpy().astype(np.float64)
    applied_score = -objective(applied)[0]
    details["applied_correlation"] = applied_score
    if float(translation.norm()) > 4. or applied_score < initial_score-1e-12:
        return reject("unsafe_rounded_translation")
    corrected = volume*_translation_phase(volume, translation)
    details.update(status="applied", reason="accepted",
                   translation_norm_px=float(translation.norm()))
    return corrected, translation, details


def _check_estep_resume(state, factorized_estep, coeff_storage=None):
    if state.get("factorized_estep", False) != factorized_estep:
        raise ValueError("E-step mode differs from the saved run")
    if state.get("coeff_storage") != coeff_storage:
        raise ValueError("E-step coefficient precision differs from the saved run")


def _operator_modes(state, factorized_estep=None, coeff_storage=None, mstep_method="auto"):
    """New jobs use fast paths. Resume the stored policy unless explicitly overridden."""
    if factorized_estep is None:
        if state is not None and coeff_storage is None:
            factorized_estep = state.get("factorized_estep", False)
            coeff_storage = state.get("coeff_storage")
        else:
            factorized_estep = True
    if coeff_storage is not None and (not factorized_estep or coeff_storage != "fp16"):
        raise ValueError("compressed global scoring requires factorized_estep and FP16 storage")
    if state is not None:
        _check_estep_resume(state, factorized_estep, coeff_storage)
        if mstep_method == "auto":
            # Before mstep_method was recorded, auto mapped to scatter64.
            old = state.get("info", {})
            if state.get("history"):
                last = state["history"][-1]
                old = last["halves"][-1] if last.get("halves") else last
            previous = old.get("requested_mstep", "auto")
            mstep_method = state.get("mstep_method", "scatter64" if previous == "auto" else previous)
    return factorized_estep, coeff_storage, mstep_method


def _phase_modes(args, state, first_half, *, local=False):
    # The first interrupted half can predate the first phase-level checkpoint.
    if state is None and first_half.exists():
        state = torch.load(first_half, map_location="cpu", weights_only=False)
    return _operator_modes(state, getattr(args, "factorized_estep", None),
                           "fp16" if not local and getattr(args, "fp16_coefficients", False) else None,
                           getattr(args, "mstep_method", "auto"))


def inherited_prior(choices, previous, means):
    """Condition the Phase 1 mixture once on the union of unique detector shifts."""
    valid = previous > -1e10
    a = math.log(.95/4.) - (choices-means[:, None]).square().sum(-1)/8.
    b = math.log(.05/100.) - choices.square().sum(-1)/200.
    return torch.logaddexp(a, b).masked_fill(~valid, -1e20).log_softmax(1)


def global_pass(volume, ids, observations, ctf, rotations, shifts, noise, tau,
                *, radius, views, shift_step, wide, batch, timer, path, anchor=None, group=None,
                alignment_out=None, shift_peaks=None, peak_round=0, mstep_method="auto",
                factorized_estep=None, fundamental_domain=False, prior_means=None, coeff_storage=None):
    """Return the raw half-map. Optionally write its next E-step template separately."""
    if wide and anchor is not None:
        raise ValueError("The first wide pass must use centroid centering without an anchor")
    if not wide and anchor is None:
        raise ValueError("Subsequent global passes require their own half's fixed first-pass anchor")
    split = alignment_out is not None and radius > D*PIXEL/6.
    split_spec = dict(version=1, batch=batch, radius=radius) if split else None
    if peak_round not in (0, *PEAK_ROUNDS) or bool(peak_round) != (shift_peaks is not None):
        raise ValueError(f"Supply a translation peak bank only in rounds 1 to {PEAK_ROUNDS[-1]}")
    if peak_round and (wide != (peak_round == 1) or shift_peaks.shape != (len(shifts), 4, 3)
                       or group is None or group.mean(0).abs().max().item() >= 1e-6):
        raise ValueError("Four-peak search requires fixed symmetry origin and a wide first pass")
    branches = 4 if peak_round > 1 else 1
    search_spec = None
    if fundamental_domain or prior_means is not None:
        search_spec = dict(domain=bool(fundamental_domain), full_views=views)
        if prior_means is not None:
            if prior_means.shape != shifts.shape or not torch.isfinite(prior_means).all():
                raise ValueError("Expected one finite Phase 1 yx shift per particle")
            search_spec["prior_sha256"] = hashlib.sha256(
                prior_means.detach().cpu().numpy().tobytes()).hexdigest()
    state = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None
    factorized_estep, coeff_storage, mstep_method = _operator_modes(
        state, factorized_estep, coeff_storage, mstep_method)
    if state is not None:
        if state.get("search_spec") != search_spec:
            raise ValueError("Phase 2 view search or shift prior differs from checkpoint")
        _require_centering_version(state, path)
        if state.get("split_noise") != split_spec:
            raise ValueError("Incompatible Phase 2 noise-control checkpoint")
        if state.get("peak_round", 0) != peak_round:
            raise ValueError("Incompatible Phase 2 translation peak checkpoint")
        if peak_round:
            shift_peaks[ids] = state["shift_peaks"].to(shift_peaks.device)
        saved_group = state.get("symmetry_group")
        if ((saved_group is None) != (group is None) or
                (group is not None and not torch.equal(group.cpu(), saved_group))):
            raise ValueError("Phase 2 checkpoint symmetry mismatch")
        if "operators" in state:
            timer.records = state["operators"]
        rotations[ids], shifts[ids] = state["R"].to(rotations.device), state["S"].to(shifts.device)
        if state.get("done"):
            if alignment_out is not None:
                alignment_out.copy_(state["V_alignment"] if split else state["V"])
            return state["V"].to(volume.device), state["info"]
    started = time.perf_counter()
    elapsed_prior = float(state.get("wall_seconds", 0.)) if state is not None else 0.
    if state is not None and "operators" in state:
        timer.records = state["operators"]
    with timer.section("global_template_bank"):
        grid = polar_grid(radius)
        scorer = PolarRingScorer(window_and_lowpass(volume, radius), grid=grid,
                                 n_views=views, oversample=2, matrix_dtype=torch.float16,
                                 view_group=group if fundamental_domain else None)
        views = len(scorer.base_rotations)
        chunk = view_chunk(views) if fundamental_domain else 256
        search = scorer.view_search
        if search is not None:
            search.update(chunk=chunk)
            if state is not None and state.get("view_search", {}).get("frame_sha256") != search.get("frame_sha256"):
                raise ValueError("Phase 2 representative orientations differ from checkpoint")
            jsave(path.with_suffix(".views.json"), search)
    offsets = shifts_grid(shift_step, 24.) if wide else build_shift_stencil(2, shift_step, device="cuda")
    acc = InVRAMAccumulator(D)
    other = InVRAMAccumulator(D) if split else None
    ordered = _split_order(ids, batch) if split else ids
    masses, edges = [], []
    first = 0
    if state is not None:
        first = state["next"]
        acc.num, acc.den = state["num"].cuda(), state["den"].cuda()
        if split:
            other.num, other.den = state["num2"].cuda(), state["den2"].cuda()
        masses, edges = state["masses"], state["edges"]
    precision = _source_precision(noise, radius)
    ring_precision = 1/noise[grid.coords.norm(dim=-1).round().long().clamp_max(len(noise)-1)]
    extent = float(offsets.abs().max())
    prep_options = dict(fold_energy=True, real_fft=True) if factorized_estep else {}
    score_options = dict(row_topk_group=8, quadrant_synthesis=True) if factorized_estep else dict(row_topk_group=0)
    if coeff_storage is not None:
        score_options["coeff_storage"] = coeff_storage
    for lo in range(first, len(ids), batch):
        if (OUT/"STOP").exists():
            raise RuntimeError("Stop requested; current durable checkpoint retained")
        ix = ordered[lo:lo+batch]
        images, ct = observations[ix], ctf[ix]
        base = torch.zeros_like(shifts[ix]) if wide else shifts[ix].clone()
        if branches > 1:
            choices, prior = peak_stencils(shift_peaks[ix, :, :2], offsets)
        else:
            choices = base[:, None]+offsets[None]
            prior = shift_prior(choices, torch.zeros_like(base), torch.full((len(ix),), 10., device="cuda"))
        if prior_means is not None:
            inherited = prior_means.index_select(0, ix)
            mixture = inherited_prior(choices, prior, inherited)
            if lo == 0:
                error = float((mixture.exp().sum(-1)-1).abs().max())
                if not error < 1e-5 or not torch.equal(mixture < -1e10, prior < -1e10):
                    raise ArithmeticError("Invalid Phase 1 translation prior")
                jsave(path.with_suffix(".prior.json"), dict(indexed_by="ordered particle ID",
                      n=len(ix), candidates=choices.shape[1], normalization_error=error,
                      median_center_norm_px=float(inherited.norm(dim=-1).median()),
                      changed_rows=int(((prior-mixture).abs().amax(1)>1e-5).sum())))
            prior = mixture
        with timer.section("global_observation_preparation"):
            if factorized_estep and branches > 1:
                prepared = scorer.prepare_observations(images, ct, shifts=choices,
                    weights=ring_precision, shift_chunk_size=25, stencil_count=branches, **prep_options)
            else:
                prepared = [scorer.prepare_observations(images, ct, shifts=part.contiguous(),
                    weights=ring_precision, shift_chunk_size=25, **prep_options)
                    for part in choices.chunk(branches, 1)]
        with timer.section("global_fused_wmma_top16"):
            parts, logs = [], []
            shared_energy = [] if factorized_estep and branches > 1 else None
            for obs_part, p in zip(prepared, prior.chunk(branches, 1)):
                result = scorer.score_online_lse(None, prepared_observations=obs_part, topk=16,
                    shift_log_prior=p.contiguous(), temperature=1., view_chunk_size=chunk,
                    return_pose_marginals=bool(peak_round), _stencil_energy=shared_energy, **score_options)
                if peak_round:
                    part, row_lse = result
                    logs.append(shift_log_mass(part, row_lse))
                    parts.append(part)
                    del result, row_lse
                else:
                    parts.append(result)
            del obs_part, prepared, shared_energy
            summary = parts[0]
            if peak_round == 1:
                shift_peaks[ix] = separated_peaks(choices, logs[0])
            elif branches > 1:
                summary, updated = combine_peaks(parts, logs, choices, views*grid.n_phi)
                shift_peaks[ix] = updated
            rr, ss, qi = decode(summary, scorer, choices)
        with timer.section("global_soft_mstep_source_whitening"):
            target = other if split and (lo//batch) % 2 else acc
            _global_backproject(target, images, ct, rr, ss, summary.topk_weights, precision,
                                radius, method=mstep_method)
        rotations[ix], shifts[ix] = rr[:, 0], ss[:, 0]
        masses.extend(summary.captured_mass.cpu().tolist())
        edge = offsets[qi % len(offsets)].abs().amax(-1) >= extent-1e-5
        edges.extend((edge*summary.topk_weights).sum(-1).cpu().tolist())
        print("Global", path.stem, lo+len(ix), "/", len(ids), "R", radius, "V", views, flush=True)
        if ((lo//batch+1) % 16 == 0) and lo+len(ix) < len(ids):
            _snapshot(path, dict(done=False, next=lo+len(ix), num=acc.num, den=acc.den,
                search_spec=search_spec, view_search=search,
                factorized_estep=factorized_estep, coeff_storage=coeff_storage, mstep_method=mstep_method,
                peak_round=peak_round, shift_peaks=shift_peaks[ids] if peak_round else None,
                split_noise=split_spec, num2=other.num if split else None, den2=other.den if split else None,
                symmetry_group=group,
                R=rotations[ids], S=shifts[ids], masses=masses, edges=edges,
                centering_version=_CENTERING_VERSION,
                wall_seconds=elapsed_prior+time.perf_counter()-started, operators=timer.records))
    with timer.section("global_linear_wiener"):
        if split:
            volume, noise_map = _wiener(acc, tau, radius, group=group, second=other)
        else:
            volume = _wiener(acc, tau, radius, group=group)
        if group is not None and group.mean(0).abs().max().item() < 1e-6:
            # Dihedral/polyhedral groups fix the origin. A centroid shift
            # after the constrained solve would move the symmetry axes.
            translation = volume.real.new_zeros(3)
            centering = dict(method="symmetry_origin", status="fixed", translation_norm_px=0.)
        else:
            centered, translation, centering = _center_global_volume(
                volume, radius=radius, anchor=anchor)
            if group is None:
                volume = centered
            else:
                # Only a displacement along the cyclic axis commutes with G.
                translation = group.mean(0) @ translation
                volume = volume * _translation_phase(volume, translation)
                centering["translation_norm_px"] = float(translation.norm())
        shifts[ids] -= torch.einsum("nji,j->ni", rotations[ids], translation)[:, [1, 0]]
    bands = []
    if split:
        with timer.section("global_within_half_noise_control"):
            noise_map = noise_map * _translation_phase(noise_map, translation)
            filtered, bands = local_band_wiener(
                volume, noise_map, radius=radius, protected_radius=D*PIXEL/6.)
            alignment_out.copy_(filtered)
    elif alignment_out is not None:
        alignment_out.copy_(volume)
    info = dict(radius=radius, cutoff_A=D*PIXEL/radius, views=views, angles=256,
        view_search=search, shift_prior="S_mean_95_s2_floor05_s10" if prior_means is not None else "zero_s10",
        requested_mstep=mstep_method, factorized_estep=factorized_estep, coeff_storage=coeff_storage,
        alignment_noise_bands=bands,
        shift_count=len(offsets)*branches, shift_step_px=shift_step, peak_round=peak_round,
        captured_mass_median=float(np.median(masses)), discarded_mass_mean=float(1-np.mean(masses)),
        shift_boundary_mass_mean=float(np.mean(edges)),
        template_truncation_norm_max=float(scorer.template_truncation_norm.max()),
        angular_model="L=63 projected polar model; A256 does not certify arbitrary high-R angular completeness",
        translation_xyz_px=translation, centering=centering,
        wall_seconds=elapsed_prior+time.perf_counter()-started,
        peak_vram_bytes=torch.cuda.max_memory_allocated())
    _snapshot(path, dict(done=True, V=volume, R=rotations[ids], S=shifts[ids], info=info,
                         search_spec=search_spec, view_search=search,
                         factorized_estep=factorized_estep, coeff_storage=coeff_storage, mstep_method=mstep_method,
                         peak_round=peak_round, shift_peaks=shift_peaks[ids] if peak_round else None,
                         split_noise=split_spec, V_alignment=alignment_out if split else None,
                         symmetry_group=group,
                         centering_version=_CENTERING_VERSION,
                         operators=timer.records))
    del scorer, acc
    gc.collect()
    torch.cuda.empty_cache()
    return volume, info


def _soft_fsc_mask(a, b, pixel):
    from scipy.ndimage import binary_dilation, distance_transform_edt
    size = len(a)
    r = radial_grid(size).numpy()
    low = np.fft.irfftn(np.fft.rfftn((a+b)/2)*(r <= size*pixel/15.), s=a.shape, axes=(0, 1, 2)).real
    binary = np.abs(low) > .12*np.max(np.abs(low))
    binary = binary_dilation(binary, iterations=3)
    distance = distance_transform_edt(~binary)
    return .5+.5*np.cos(np.pi*np.clip(distance/6, 0, 1))


def gold_standard_fsc(a, b, *, pixel=PIXEL, seed=10335091, replicates=8, mask=None):
    """Phase-randomization correction, optionally holding a supplied mask fixed."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 3 or len(set(a.shape)) != 1:
        raise ValueError("Gold-standard FSC requires matching cubic maps")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or replicates < 2:
        raise ValueError("Finite maps and at least two null replicates required")
    unmasked = shell_fsc(a, b)
    if mask is None:
        mask = _soft_fsc_mask(a, b, pixel)
    else:
        mask = np.asarray(mask)
        if (mask.shape != a.shape or not np.isfinite(mask).all()
                or mask.min() < 0 or mask.max() > 1 or not mask.any()):
            raise ValueError("Expected a finite, nonempty FSC mask in [0, 1] matching the maps")
    masked = shell_fsc(a*mask, b*mask)
    crossings = np.flatnonzero((unmasked < .8)&(np.arange(len(unmasked)) >= 8))
    size = len(a)
    random_start = int(crossings[0]) if len(crossings) else max(2, size//6)
    random_start = min(random_start, max(2, size//2-5))
    high = radial_grid(size).numpy() > random_start
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(replicates):
        maps = []
        for v in (a, b):
            fv = np.fft.rfftn(v)
            noise = np.fft.rfftn(rng.standard_normal(v.shape))
            phase = noise/np.maximum(abs(noise), 1e-30)
            maps.append(np.fft.irfftn(np.where(high, abs(fv)*phase, fv), s=v.shape, axes=(0, 1, 2)).real)
        nulls.append(shell_fsc(maps[0]*mask, maps[1]*mask))
    nulls = np.asarray(nulls)
    average = nulls.mean(0)
    true = masked.copy()
    correction_start = min(random_start+3, len(true))
    true[correction_start:] = (masked[correction_start:]-average[correction_start:])/np.maximum(1-average[correction_start:], 1e-12)
    resolutions = {name: {str(t): first_fsc_crossing(curve, t, pixel) for t in (.5, .143)}
                   for name, curve in (("unmasked", unmasked), ("FSC_true", true))}
    return dict(unmasked=unmasked, masked=masked, FSC_true=true,
        phase_randomized_masked_mean=average, phase_randomized_masked_sd=nulls.std(0, ddof=1),
        randomization_start_shell=random_start, correction_start_shell=correction_start,
        null_replicates=replicates, resolutions_A=resolutions, mask_fraction=float(mask.mean()),
        common_seed_cutoff_A=6., shared_seed_exclusion_A=6.,
        independence="Halves have disjoint particles and independent updates; only <=6 A Fourier seed was shared",
        interpretation="A common low-frequency seed and alignment may induce bias; internal FSC alone does not establish the correct fold")


def _phase2_gate(maps, fsc):
    average = (real(maps[0])+real(maps[1]))/2
    shape = morphology(average.cpu().numpy(), .98*D/2)
    gate = convergence_gate(shape, unmasked=fsc["unmasked"], true_fsc=fsc["FSC_true"],
                            pixel=PIXEL, independent_halves=True)
    return dict(morphology=shape, gate=gate)


def phase2(args):
    require_phase1()
    name = getattr(args, "symmetry", "C1").strip().upper()
    automatic = name == "AUTO"
    domain = automatic or getattr(args, "fundamental_domain", False)
    if not automatic:
        build_point_group(name)  # Validate before deriving the output path.
    controlled = getattr(args, "phase2_noise_control", False)
    multipeak = getattr(args, "phase2_shift_peaks", False)
    folder = "phase2" if name == "C1" else f"phase2_{name}"
    if domain:
        folder += "_domain"
    if multipeak:
        folder += f"_peaks_through{PEAK_ROUNDS[-1]}"
    path = OUT/(folder+"_noise_control" if controlled else folder)
    group = None if automatic or name == "C1" else build_point_group(name, device="cuda")
    path.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    observations, ctf, noise, tau = load_inputs(timer)
    halves = np.load(INPUT/"half_ids.npy")
    if set(np.unique(halves)) != {0, 1} or len(halves) != len(observations):
        raise ValueError("Invalid independent-half split")
    half_ids = [torch.as_tensor(np.flatnonzero(halves == h), device="cuda") for h in (0, 1)]
    statepath = path/"state.pt"
    history, begin, accumulated = [], 0, 0.
    anchors = [None, None]
    rotations = torch.eye(3, device="cuda").expand(len(observations), 3, 3).clone()
    shifts = torch.zeros(len(observations), 2, device="cuda")
    state = torch.load(statepath, map_location="cpu", weights_only=False) if statepath.exists() else None
    factorized_estep, coeff_storage, mstep_method = _phase_modes(args, state, path/"global_0_half1.pt")
    if state is not None:
        _require_centering_version(state, statepath)
        if state.get("fundamental_domain", False) != domain or state.get("automatic", False) != automatic:
            raise ValueError("Cannot resume with a different point group search mode")
        if automatic:
            name = state["symmetry"]
            if name != "C1":
                group = torch.tensor(map_symmetry_frame(name)[1], dtype=torch.float32, device="cuda")
                if not torch.equal(group.cpu(), state["map_group"]):
                    raise ValueError("Map symmetry frame changed since checkpoint")
        if state.get("symmetry", "C1") != name:
            raise ValueError("Cannot resume a different Phase 2 symmetry")
        if state.get("noise_control", False) != controlled:
            raise ValueError("Cannot resume a different Phase 2 noise-control setting")
        maps = [v.cuda() for v in state["V"]]
        templates = [v.cuda() for v in state["V_alignment"]] if controlled else maps
        rotations, shifts = state["R"].cuda(), state["S"].cuda()
        history, begin = state["history"], state["completed_passes"]
        timer.records = state["operators"]
        accumulated = state["compute_seconds"]
        anchors = state.get("anchors", [None, None])
        if not isinstance(anchors, (list, tuple)) or len(anchors) != 2:
            raise ValueError(f"Invalid independent-half anchors in {statepath}")
        anchors = list(anchors)
    else:
        initial = torch.load(OUT/"phase1/phase1.pt", map_location="cpu", weights_only=False)["V"].cuda()
        common, translation = make_common_seed(initial)
        if automatic:
            common, group, name = prepare_auto_symmetry_seed(
                common, D*PIXEL/6., report_path=path/"seed_symmetry.json", fundamental_domain=True)
        else:
            common, group = prepare_symmetry_seed(common, name, D*PIXEL/6.,
                                                  report_path=path/"seed_symmetry.json")
        maps = [common.clone(), common.clone()]
        templates = maps.copy()
        _snapshot(path/"common_seed_6A.pt", dict(V=common))
        save_map(path/"common_seed_6A.mrc", real(common))
        jsave(path/"common_seed_provenance.json", dict(cutoff_A=6., symmetry=name,
            cutoff_radius=D*PIXEL/6., nonzero_above_cutoff=0, translation_xyz_px=translation,
            phase1_source_sha256=hashlib.sha256((OUT/"phase1/phase1.pt").read_bytes()).hexdigest(),
            poses_reset=True, shifts_reset=True, shared_stage0_centers_used=False,
            half_ids_sha256=hashlib.sha256((INPUT/"half_ids.npy").read_bytes()).hexdigest()))
    peaks = None
    if multipeak:
        if group is None or group.mean(0).abs().max().item() >= 1e-6:
            raise ValueError("Four-peak search requires a point group with a fixed origin")
        peaks = shifts.new_zeros((len(shifts), 4, 3))
        if state is not None:
            if state.get("peak_round") != min(begin, PEAK_ROUNDS[-1]):
                raise ValueError("Incompatible Phase 2 peak schedule in checkpoint")
            peaks.copy_(state["shift_peaks"])
    if begin > 0:
        for h in (0, 1):
            if anchors[h] is None:
                anchorpath = path/f"global_0_half{h+1}.pt"
                if not anchorpath.exists():
                    raise ValueError(f"Missing fixed first-pass half anchor: {anchorpath}")
                first = torch.load(anchorpath, map_location="cpu", weights_only=False)
                _require_centering_version(first, anchorpath)
                if not first.get("done") or "V" not in first:
                    raise ValueError(f"First-pass half anchor is incomplete: {anchorpath}")
                anchors[h] = _make_centering_anchor(first["V"])
                del first
    schedule = [(D*PIXEL/6., 4096, 1.5), (D*PIXEL/6., 4096, 1.),
                (30., 4096, 1.), (36., 8192, .75), (44., 8192, .5),
                (D*PIXEL/2.7, 8192, .5)]
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for index, (radius, views, step) in enumerate(schedule):
        if index < begin:
            continue
        row = dict(pass_index=index, halves=[])
        peak_options = peak_pass_options(peaks, index+1)
        for h in (0, 1):
            next_template = torch.empty_like(maps[h]) if controlled else None
            maps[h], record = global_pass(templates[h], half_ids[h], observations, ctf, rotations, shifts,
                noise, tau, radius=radius, views=views, shift_step=step, wide=index == 0,
                batch=args.batch, timer=timer, path=path/f"global_{index}_half{h+1}.pt",
                anchor=anchors[h] if index > 0 else None, group=group, alignment_out=next_template,
                fundamental_domain=domain, coeff_storage=coeff_storage,
                mstep_method=mstep_method, factorized_estep=factorized_estep, **peak_options)
            templates[h] = next_template if controlled else maps[h]
            if index == 0:
                anchors[h] = _make_centering_anchor(maps[h])
            row["halves"].append(record)
            save_map(path/f"pass{index}_half{h+1}.mrc", real(maps[h]))
        row["unmasked_fsc"] = shell_fsc(real(maps[0]).cpu().numpy(), real(maps[1]).cpu().numpy())
        history.append(row)
        _snapshot(statepath, dict(V=maps, R=rotations, S=shifts, history=history, symmetry=name,
            fundamental_domain=domain, automatic=automatic, map_group=group,
            factorized_estep=factorized_estep, coeff_storage=coeff_storage, mstep_method=mstep_method,
            noise_control=controlled, V_alignment=templates if controlled else None,
            peak_round=min(index+1, PEAK_ROUNDS[-1]) if multipeak else 0, shift_peaks=peaks,
            anchors=anchors, centering_version=_CENTERING_VERSION,
            completed_passes=index+1, operators=timer.records,
            compute_seconds=accumulated+time.perf_counter()-started))
        jsave(path/"trajectory.json", history)
    fsc = gold_standard_fsc(real(maps[0]).cpu().numpy(), real(maps[1]).cpu().numpy())
    gate = _phase2_gate(maps, fsc)
    jsave(path/"internal_fsc.json", fsc)
    jsave(path/"blind_gate.json", gate)
    for h in (0, 1):
        save_map(path/f"half{h+1}.mrc", real(maps[h]))
    save_noise_controlled_average(path, maps, schedule[-1][0])
    if group is not None:
        # Constrained halves cannot independently validate the imposed group.
        jsave(path/"metrics.json", dict(complete=True, symmetry=name,
            compute_seconds=accumulated+time.perf_counter()-started,
            operators=timer.records, peak_vram_bytes=torch.cuda.max_memory_allocated(),
            history=history, gate=gate, fundamental_domain=domain,
            symmetry_source="auto_seed_screen" if automatic else "manual_seed_screen"))
        return 0
    # The unrestricted catalogue is evaluated without a favored group label.
    begin_detection = time.perf_counter()
    symmetry = detect_symmetry_from_c1(maps[0].cpu(), maps[1].cpu(),
                                     n_frames=64, n_points=512, n_null=999, seed=10335092)
    symmetry["blind_gate_phase3_allowed"] = gate["gate"]["phase3_allowed"]
    symmetry["selection_rule"] = "First detector proposal ordered by group order then cross-half score; no preferred group"
    symmetry["cpu_seconds"] = time.perf_counter()-begin_detection
    jsave(path/"symmetry_detection.json", symmetry)
    jsave(path/"metrics.json", dict(complete=True, compute_seconds=accumulated+time.perf_counter()-started,
        operators=timer.records, peak_vram_bytes=torch.cuda.max_memory_allocated(),
        history=history, gate=gate, symmetry_detection_seconds=symmetry["cpu_seconds"]))
    jsave(OUT/"status.json", dict(stage="phase2", state="gate_passed" if gate["gate"]["phase3_allowed"] else "blind_gate_failed",
        gate=gate["gate"], reference_or_oracle_accessed=False))
    return 0 if gate["gate"]["phase3_allowed"] else 76


def require_phase2():
    require_phase1()
    path = OUT/"phase2"
    if not (path/"metrics.json").is_file() or not _read_json(path/"metrics.json").get("complete"):
        raise RuntimeError("Phase 2 must complete before local refinement")
    if not _read_json(path/"blind_gate.json").get("gate", {}).get("phase3_allowed"):
        raise RuntimeError("Phase 2 independent-half FSC/morphology gate failed")


def _symmetry_branch():
    result = _read_json(OUT/"phase2/symmetry_detection.json")
    proposals = result.get("proposed_groups", [])
    if not proposals:
        return None, None, None
    chosen = proposals[0]
    record = next(row for row in result["candidates"] if row["name"] == chosen)
    frame = torch.as_tensor(record["U_align"], device="cuda", dtype=torch.float32)
    canonical = build_point_group(chosen, device="cuda")
    center = torch.as_tensor(record.get("center_xyz_px", (0., 0., 0.)),
                             device=frame.device, dtype=frame.dtype)
    return chosen, frame.T[None]@canonical@frame[None], center


def _oversampled_observations(full, flat_os, *, fp64, d_os=None):
    """Preserve shifts in pixels and the original FFT normalization on the 1.5x padded grid."""
    d_in = int(full.shape[-2])
    d_pad = d_in + d_in // 2 if d_os is None else int(d_os)
    pad = (d_pad - d_in) // 2
    if fp64:
        full = full.to(torch.complex128)
    image = torch.fft.fftshift(torch.fft.irfft2(full, s=(d_in, d_in)), dim=(-2, -1))
    image = F.pad(image, (pad, pad, pad, pad))
    padded = torch.fft.rfft2(torch.fft.ifftshift(image, dim=(-2, -1)))
    return padded.flatten(1)[:, flat_os].contiguous()


def local_pass(volume, ids, observations, ctf, rotations, shifts, noise, tau, *,
               step, cone, shift_step, radius, polish, group, batch, timer, path,
               mstep_method="auto", factorized_estep=None):
    state = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None
    factorized_estep, _, mstep_method = _operator_modes(state, factorized_estep, None, mstep_method)
    if state is not None:
        if "operators" in state:
            timer.records = state["operators"]
        rotations[ids], shifts[ids], ctf[ids] = state["R"].cuda(), state["S"].cuda(), state["ctf"].cuda()
        if state.get("done"):
            return state["V"].cuda(), state["info"], state.get("final")
    q, rot_prior = build_bcc_so3_cone_grid(step, cone, device="cuda")
    offsets = build_shift_stencil(1, shift_step, device="cuda")
    flat, kx, ky = compact_disk(D, math.ceil(radius), torch.device("cuda"))
    active = kx.float().square()+ky.float().square() <= radius**2
    flat, kx, ky = flat[active], kx[active].contiguous(), ky[active].contiguous()
    shell = (kx.float().square()+ky.float().square()).sqrt().round().long()
    precision = 1/noise[shell]
    precision[(kx == 0)&(ky == 0)] = 0
    # Compact grid contains independent Hermitian modes, each with multiplicity 2.
    likelihood_weight = 2*precision
    d_os = D + D // 2
    r_os = d_os // 2 - 3
    acc, acc_os = InVRAMAccumulator(D), InVRAMAccumulator(d_os) if polish else None
    if polish:
        flat_os, kx_os, ky_os = compact_disk(d_os, r_os, torch.device("cuda"))
        precision_os = _source_precision(noise, float(r_os), size=d_os)[flat_os]
    first, changes, edges, mass = 0, [], [], []
    if state is not None:
        first, changes, edges, mass = state["next"], state["changes"], state["edges"], state["mass"]
        acc.num, acc.den = state["num"].cuda(), state["den"].cuda()
        if polish:
            acc_os.num, acc_os.den = state["num_os"].cuda(), state["den_os"].cuda()
    started = time.perf_counter()
    alignment = window_and_lowpass(volume, radius)
    if polish:
        delta = torch.linspace(-400, 400, 17, device=volume.device)
    elapsed_prior = float(state.get("wall_seconds", 0.)) if state is not None else 0.
    if state is not None and "operators" in state:
        timer.records = state["operators"]
    for lo in range(first, len(ids), batch):
        if (OUT/"STOP").exists():
            raise RuntimeError("Stop requested; current durable checkpoint retained")
        ix = ids[lo:lo+batch]
        full = observations[ix]
        compact = full.flatten(1)[:, flat].contiguous()
        rb, sb = rotations[ix].clone(), shifts[ix].clone()
        with timer.section("local_cone_estep"):
            cone_args = (alignment, compact, rb, sb, ctf[ix].contiguous(),
                         q, offsets, kx, ky, likelihood_weight)
            if factorized_estep and polish:
                score, rescore = triton_estep_local_cone_rescorable(*cone_args, d0=D)
            else:
                score = triton_estep_local_cone(*cone_args, d0=D, paired_shifts=factorized_estep)
            post = select_posterior_topk(score, rot_prior, mass_target=.999, max_rot_keep=8)
        rotations[ix], shifts[ix] = rb@q[post["best_j"]], sb+offsets[post["best_q"]]
        mass.extend(post["retained_mass"].cpu().tolist())
        if polish:
            with timer.section("defocus_refinement_1d"):
                score_df = triton_refine_defocus_1d(alignment, compact, rotations[ix].contiguous(),
                    shifts[ix].contiguous(), ctf[ix].contiguous(), delta, kx, ky, likelihood_weight,
                    d0=D, method="paired" if factorized_estep else "baseline")
                update = delta[score_df.argmin(1)]
                ctf[ix, :2] += update[:, None]
                # Recompute pose posterior using the updated CTF before the M-step.
                if factorized_estep:
                    score = rescore(ctf[ix].contiguous())
                    del rescore
                else:
                    score = triton_estep_local_cone(alignment, compact, rb, sb, ctf[ix].contiguous(),
                        q, offsets, kx, ky, likelihood_weight, d0=D, paired_shifts=False)
                post = select_posterior_topk(score, rot_prior, mass_target=.999, max_rot_keep=8)
                rotations[ix], shifts[ix] = rb@q[post["best_j"]], sb+offsets[post["best_q"]]
            changes.extend(update.cpu().tolist())
            edges.extend((update.abs() >= 400).cpu().tolist())
        with timer.section("local_soft_mstep"):
            accumulate_whitened_soft_mstep_batch(acc, compact, rb, sb, ctf[ix].contiguous(),
                q, offsets, post, kx, ky, precision, d0=D, fourier_radius_cutoff=radius,
                symmetry_group=group, method=mstep_method)
        if polish:
            with timer.section("oversampled_soft_mstep_1p5x"):
                padded = _oversampled_observations(full, flat_os, fp64=group is None, d_os=d_os)
                accumulate_whitened_soft_mstep_batch(acc_os, padded, rb, sb, ctf[ix].contiguous(),
                    q, offsets, post, kx_os, ky_os, precision_os, d0=d_os, fourier_radius_cutoff=float(r_os),
                    symmetry_group=group, method=mstep_method)
        print("Local", path.stem, lo+len(ix), "/", len(ids), "step", step, flush=True)
        if ((lo//batch+1) % 16 == 0) and lo+len(ix) < len(ids):
            payload = dict(done=False, next=lo+len(ix), num=acc.num, den=acc.den,
                factorized_estep=factorized_estep, mstep_method=mstep_method,
                R=rotations[ids], S=shifts[ids], ctf=ctf[ids], changes=changes, edges=edges, mass=mass,
                wall_seconds=elapsed_prior+time.perf_counter()-started, operators=timer.records)
            if polish:
                payload.update(num_os=acc_os.num, den_os=acc_os.den)
            _snapshot(path, payload)
    with timer.section("local_linear_wiener"):
        result = _wiener(acc, tau, radius)
    final = None
    if polish:
        numerator, normal = acc_os.finalize_fp64()
        spectrum = torch.where(normal > 1e-8, numerator/normal.clamp_min(1e-8), 0).to(torch.complex64)
        final = unfiltered_real_map(spectrum, D)
    info = dict(step_degrees=step, cone_radius_degrees=cone, shift_step_px=shift_step,
        requested_mstep=mstep_method, factorized_estep=factorized_estep,
        retained_mass_min=float(min(mass)), defocus_change_median_A=float(np.median(changes)) if changes else None,
        defocus_boundary_fraction=float(np.mean(edges)) if edges else None,
        wall_seconds=elapsed_prior+time.perf_counter()-started, peak_vram_bytes=torch.cuda.max_memory_allocated())
    _snapshot(path, dict(done=True, V=result, final=final, R=rotations[ids], S=shifts[ids], ctf=ctf[ids], info=info,
                         factorized_estep=factorized_estep, mstep_method=mstep_method,
                         operators=timer.records))
    return result, info, final


def phase3(args, branch="c1"):
    require_phase2()
    path = OUT/"phase3"/branch
    path.mkdir(parents=True, exist_ok=True)
    group, selected = None, "C1"
    if branch == "auto":
        selected, group, center = _symmetry_branch()
        if selected is None:
            jsave(path/"status.json", dict(state="no_detection", selected_group=None,
                reason="No nontrivial blind detector proposal; no known symmetry was imposed"))
            return 0
    timer = Timer()
    observations, original_ctf, noise, tau = load_inputs(timer)
    ctf = original_ctf.clone()
    half = np.load(INPUT/"half_ids.npy")
    half_ids = [torch.as_tensor(np.flatnonzero(half == h), device="cuda") for h in (0, 1)]
    state = torch.load(OUT/"phase2/state.pt", map_location="cpu", weights_only=False)
    maps, rotations, shifts = [v.cuda() for v in state["V"]], state["R"].cuda(), state["S"].cuda()
    if group is not None:
        shifts += torch.einsum("nji,j->ni", rotations, center)[:, [1, 0]]
        maps = [symmetrize_volume_fourier(v * _translation_phase(v, -center), group,
                                          r_cut=D*PIXEL/2.7) for v in maps]
    statepath = path/"state.pt"
    history, begin, accumulated, final = [], 0, 0., [None, None]
    saved = torch.load(statepath, map_location="cpu", weights_only=False) if statepath.exists() else None
    factorized_estep, _, mstep_method = _phase_modes(args, saved, path/"local_0_half1.pt", local=True)
    if saved is not None:
        maps, rotations, shifts = [v.cuda() for v in saved["V"]], saved["R"].cuda(), saved["S"].cuda()
        ctf, history, begin = saved["ctf"].cuda(), saved["history"], saved["completed_iterations"]
        timer.records, accumulated = saved["operators"], saved["compute_seconds"]
        final = saved["final"]
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    schedule = [(1., 2.8, .75), (.7, 1.4, .5), (.5, 1., .5), (.32, .64, .25)]
    for index, (step, cone, ss) in enumerate(schedule):
        if index < begin:
            continue
        for h in (0, 1):
            maps[h], info, unfiltered = local_pass(maps[h], half_ids[h], observations, ctf,
                rotations, shifts, noise, tau, step=step, cone=cone, shift_step=ss,
                radius=60., polish=index == len(schedule)-1, group=group, batch=args.batch,
                timer=timer, path=path/f"local_{index}_half{h+1}.pt",
                mstep_method=mstep_method, factorized_estep=factorized_estep)
            if unfiltered is not None:
                final[h] = unfiltered
            history.append(dict(iteration=index, half=h, **info))
        _snapshot(statepath, dict(V=maps, R=rotations, S=shifts, ctf=ctf, history=history,
            factorized_estep=factorized_estep, mstep_method=mstep_method,
            completed_iterations=index+1, operators=timer.records, final=final,
            compute_seconds=accumulated+time.perf_counter()-started))
    if any(v is None for v in final):
        raise RuntimeError("Missing final independent unfiltered half-map")
    for h in (0, 1):
        save_map(path/f"half{h+1}_unfiltered.mrc", torch.as_tensor(final[h]))
    save_map(path/"final.mrc", torch.as_tensor((final[0]+final[1])/2))
    np.savez(path/"assignments.npz", R=rotations.cpu().numpy(), S=shifts.cpu().numpy(),
             ctf=ctf.cpu().numpy(), half=half)
    fsc = gold_standard_fsc(*final)
    jsave(path/"internal_fsc.json", fsc)
    jsave(path/"metrics.json", dict(complete=True, selected_group=selected,
        compute_seconds=accumulated+time.perf_counter()-started, operators=timer.records,
        peak_vram_bytes=torch.cuda.max_memory_allocated(), history=history, oversampling=1.5,
        gridding_correction="Exact Cartesian trilinear sinc^2 deapodization after crop to128",
        symmetry_matrices_in_map_xyz=None if group is None else group,
        final_reconstruction="Source-noise-whitened posterior num/den; no final ridge; independent unfiltered maps",
        intermediate_reconstruction="Explicit spectral tau^{-1} ridge on summed sufficient statistics",
        symmetry_selection="Blind candidate proposal; detector does not certify symmetry equivalence",
        ctf_coordinates="Effective coordinates of blind ctf.npy; no deposited defocus used"))
    jsave(path/"status.json", dict(state="completed", selected_group=selected))
    return 0


def freeze_blind_manifest():
    require_phase2()
    stage0 = OUT/"stage0/metrics.json"
    if not stage0.is_file() or not _read_json(stage0).get("complete"):
        raise RuntimeError("Stage 0 is incomplete")
    branches = []
    for name in ("c1", "auto"):
        path = OUT/"phase3"/name
        if not (path/"status.json").exists():
            raise RuntimeError("Both local branches must reach a terminal state before freeze")
        status = _read_json(path/"status.json")
        terminal = status.get("state")
        if terminal not in ("completed", "no_detection") or (name == "c1" and terminal != "completed"):
            raise RuntimeError("Invalid final branch status")
        entry = dict(name=name, selected_group=status.get("selected_group"), state=terminal)
        if terminal == "completed":
            expected = [path/"final.mrc", path/"half1_unfiltered.mrc", path/"half2_unfiltered.mrc", path/"assignments.npz"]
            if not all(x.is_file() for x in expected):
                raise RuntimeError("Final branch artifacts are missing")
            entry.update(final_map=str(expected[0].relative_to(OUT)),
                half_maps=[str(p.relative_to(OUT)) for p in expected[1:3]],
                assignments=str(expected[3].relative_to(OUT)))
        branches.append(entry)

    def digest(p):
        sha = hashlib.sha256()
        with p.open("rb") as handle:
            for block in iter(lambda: handle.read(8*1024*1024), b""):
                sha.update(block)
        return dict(sha256=sha.hexdigest(), size_bytes=p.stat().st_size)

    files = {}
    # The manifest binds every experiment output already present, excluding
    # its own previous value and transient files. Protected data are never read.
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name not in ("blind_manifest.json", "blind_manifest.sha256") and p.suffix != ".tmp":
            files[str(p.relative_to(OUT)).replace("\\", "/")] = digest(p)
    sources = [Path(__file__), REPO/"benchmarks/cryoem/run_empiar10335_fused_blind.py",
               REPO/"triton_cryoem/polar_ring_fft.py", REPO/"triton_cryoem/class2d.py",
               REPO/"triton_cryoem/bayesian.py", REPO/"triton_cryoem/refinement_v2.py",
               REPO/"triton_cryoem/blind_diagnostics.py", REPO/"triton_cryoem/symmetry.py",
               REPO/"triton_cryoem/ab_initio.py", REPO/"triton_cryoem/polar_template_builder.py"]
    manifest = dict(schema_version=1, completed=True, frozen_unix=time.time(),
        reference_or_oracle_accessed=False, guard_active=bool(sys._fused_blind_guard),
        files=files, sources={str(p.relative_to(REPO)).replace("\\", "/"): digest(p) for p in sources},
        inputs={name: digest(INPUT/name) for name in ("spectra.npy", "ctf.npy", "half_ids.npy",
            "blind_no_poses_no_shifts.star", "math_v3/noise_regression.npy", "math_v3/signal_prior_regression.npy")},
        particle_order=dict(input="blind_no_poses_no_shifts.star", identity_field="_rlnImageName", count=11402),
        branches=branches, phase1=dict(map="phase1/phase1_c1.mrc", assignments="phase1/phase1.pt"))
    jsave(OUT/"blind_manifest.json", manifest)
    (OUT/"blind_manifest.sha256").write_text(digest(OUT/"blind_manifest.json")["sha256"]+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("phase2", "c1", "auto", "freeze", "all"))
    parser.add_argument("--batch", type=int, default=32)
    add_refinement_options(parser)
    parser.add_argument("--symmetry", default="C1",
                        help="Phase 2 group, e.g. D2, or AUTO for seed screening and fundamental-domain search")
    parser.add_argument("--fundamental-domain", action="store_true",
                        help="Reduce polar views for a manually screened Phase 2 point group")
    parser.add_argument("--phase2-noise-control", action="store_true",
                        help="Use within-half split noise estimates for Phase 2 alignment in a separate run")
    parser.add_argument("--phase2-shift-peaks", action="store_true",
                        help="Keep four translation peaks through pass 4 for fixed-origin point groups")
    args = parser.parse_args()
    if args.fp16_coefficients and (args.stage not in ("phase2", "all") or args.factorized_estep is False):
        parser.error("--fp16-coefficients requires the optimized Phase 2 E-step")
    if args.fundamental_domain and (args.stage != "phase2" or args.symmetry.strip().upper() == "C1"):
        parser.error("--fundamental-domain requires phase2 with a point group or AUTO")
    if args.phase2_noise_control and args.stage != "phase2":
        parser.error("--phase2-noise-control requires stage phase2")
    if args.phase2_shift_peaks and (args.stage != "phase2" or args.symmetry.strip().upper() == "C1"):
        parser.error("--phase2-shift-peaks requires phase2 and a fixed-origin point group or AUTO")
    if args.symmetry.strip().upper() != "C1" and args.stage != "phase2":
        parser.error("--symmetry requires stage phase2")
    if args.batch < 1:
        raise ValueError("Batch must be positive")
    if args.stage in ("phase2", "all"):
        code = phase2(args)
        if code or args.stage == "phase2":
            return code
    if args.stage in ("c1", "all"):
        phase3(args, "c1")
    if args.stage in ("auto", "all"):
        phase3(args, "auto")
    if args.stage in ("freeze", "all"):
        freeze_blind_manifest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

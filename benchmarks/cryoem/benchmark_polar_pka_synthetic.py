#!/usr/bin/env python3
"""Reproducible synthetic PKA correctness and scoring benchmark (no downloads).

The finite-bank FP64 oracle is exact for its specified interpolation/discretization,
not for the continuous molecule. Timings include online Top-K/LSE and disclose prep.
Run from any directory; output/data stay outside the repository by default.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import statistics
import subprocess
import sys
import time

EXTERNAL = Path("/mnt/f/triton_cryoem_data/results_abinitio_v021")
# Keep compiler, plotting and Python temporary state outside the source tree.
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
if EXTERNAL.is_dir():
    for variable, folder in (("TMPDIR", "tmp"), ("TMP", "tmp"), ("TEMP", "tmp"),
                             ("TRITON_CACHE_DIR", "triton_cache"),
                             ("PYTORCH_KERNEL_CACHE_PATH", "torch_kernel_cache"),
                             ("AMD_COMGR_CACHE_DIR", "hip_cache"),
                             ("XDG_CACHE_HOME", "xdg_cache"),
                             ("TORCHINDUCTOR_CACHE_DIR", "inductor_cache"),
                             ("MPLCONFIGDIR", "mpl_config")):
        location = Path(os.environ.get(variable, str(EXTERNAL / folder)))
        location.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(location)
    # rocFFT expects a database filename, unlike the directory caches above.
    os.environ.setdefault("ROCFFT_RTC_CACHE_PATH", str(EXTERNAL / "rocfft_runtime_cache.db"))

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from triton_cryoem.ab_initio import evaluate_ctf, fourier_coordinates, project_fourier
from triton_cryoem.distributed import PoseShardSummary, merge_pose_shard_topk_lse
from triton_cryoem.polar_ring_fft import (PolarRingGrid, PolarRingScorer, _oversampled_half,
    _interpolation_weights)

APIX = 1.06


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, repeats=11, warmup=1):
    for _ in range(warmup):
        result = fn()
        del result
    values = []
    for _ in range(repeats):
        sync()
        if torch.cuda.is_available():
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = time.perf_counter()
        result = fn()
        if torch.cuda.is_available():
            stop.record()
            torch.cuda.synchronize()
            values.append(start.elapsed_time(stop))
        else:
            values.append((time.perf_counter() - start) * 1000)
        del result
    return {"median_ms": statistics.median(values), "samples_ms": values,
            "min_ms": min(values), "max_ms": max(values),
            "clock": "torch.cuda.Event" if torch.cuda.is_available() else "perf_counter",
            "warmup_passes_excluded": warmup}


def atomic_model(path, seed=20261213):
    """Read one mmCIF atom_site loop; select the longest protein label_asym_id."""
    if path is None:
        rng = np.random.default_rng(seed)
        centers = np.array([[-12, -4, 0], [9, 5, 1], [0, -8, 11]], dtype=float)
        xyz = centers[rng.integers(0, 3, 2800)] + rng.normal(size=(2800, 3))*[6, 8, 6]
        return xyz, rng.choice([6., 7., 8., 16.], len(xyz), p=[.62, .17, .20, .01]), {
            "source": "seeded_atomic_gaussian_fallback", "is_pka_structure": False,
            "warning": "Synthetic asymmetric atomic cloud; not a PKA structural result."}
    lines = Path(path).read_text().splitlines()
    fields, rows = [], []
    entry = next((shlex.split(line)[1] for line in lines if line.startswith("_entry.id")), "unknown")
    for i, line in enumerate(lines):
        if line.startswith("_atom_site."):
            fields.append(line.strip().split()[0].split(".", 1)[1])
        elif fields:
            if line.startswith("#") or line.startswith("_"):
                break
            tokens = shlex.split(line)
            if tokens:
                if len(tokens) != len(fields):
                    raise ValueError("atom_site rows must contain one complete row per line")
                rows.append(dict(zip(fields, tokens)))
    if not rows:
        raise ValueError(f"No atom_site records in {path}")
    counts = {}
    for r in rows:
        if r["group_PDB"] == "ATOM" and r.get("pdbx_PDB_model_num", "1") == "1":
            key = r["label_asym_id"]
            counts[key] = counts.get(key, 0) + 1
    chain = max(counts, key=counts.get)
    selected = [r for r in rows if r["label_asym_id"] == chain
                and r.get("pdbx_PDB_model_num", "1") == "1"
                and r.get("label_alt_id", ".") in (".", "?", "A")]
    electrons = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "S": 16,
                 "MG": 12, "MN": 25, "FE": 26, "ZN": 30}
    xyz = np.array([[float(r[f"Cartn_{axis}"]) for axis in "xyz"] for r in selected])
    weights = np.array([electrons[r["type_symbol"].upper()]*float(r["occupancy"]) for r in selected])
    return xyz, weights, {"source": str(Path(path).resolve()), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "is_pka_structure": entry.upper() == "1ATP", "pdb": entry, "label_asym_id": chain,
        "auth_asym_id": selected[0]["auth_asym_id"], "atoms": len(selected),
        "residues_observed": len({r["auth_seq_id"] for r in selected}),
        "subset": "catalytic polymer chain only; excludes inhibitor, ATP, ions and waters",
        "mass_note": "HR-HAIR iPKAc is described as ~39 kDa; 1ATP kinase entity formula_weight is 40657.316 Da. Other supplied structures are not PKA-validated."}


def density(xyz, electrons, d, device, dtype, fwhm=2.2):
    """Element/occupancy-weighted isotropic Gaussians; width is FWHM in Angstrom."""
    center = np.average(xyz, axis=0, weights=electrons)
    points = (xyz-center)/APIX + d//2
    sigma = fwhm/(math.sqrt(8*math.log(2))*APIX)
    extent = math.ceil(5*sigma)
    rho = np.zeros((d, d, d), dtype=np.float64)
    for p, weight in zip(points, electrons):
        indices = [np.arange(max(0, math.floor(v)-extent), min(d, math.floor(v)+extent+2)) for v in p]
        if any(not len(a) for a in indices):
            raise ValueError("molecule exceeds box")
        gx, gy, gz = [np.exp(-.5*((idx-v)/sigma)**2) for idx, v in zip(indices, p)]
        rho[np.ix_(indices[2], indices[1], indices[0])] += weight*gz[:, None, None]*gy[None, :, None]*gx[None, None, :]
    rho /= rho.sum()
    real = torch.as_tensor(rho, dtype=dtype, device=device)
    return torch.fft.rfftn(torch.fft.ifftshift(real)).contiguous()


def phases(coords, shifts, d):
    theta = (2*math.pi/d)*(shifts[..., :1]*coords[:, 1] + shifts[..., 1:]*coords[:, 0])
    return torch.polar(torch.ones_like(theta), theta)


def dense_spectrum(values, coords, d):
    out = values.new_zeros((len(values), d, d//2+1))
    out[:, coords[:, 1] % d, coords[:, 0]] = values
    boundary = (coords[:, 0] == 0) & (coords[:, 1] > 0)
    out[:, -coords[boundary, 1] % d, 0] = values[:, boundary].conj()
    out[:, 0, 0] = 0
    return out


def rz(angles):
    r = angles.new_zeros((len(angles), 3, 3))
    r[:, 0, 0] = r[:, 1, 1] = angles.cos()
    r[:, 0, 1], r[:, 1, 0], r[:, 2, 2] = -angles.sin(), angles.sin(), 1
    return r


def observations(volume, grid, frames, n, q, snr, seed):
    device, dtype, d = volume.device, volume.real.dtype, grid.box_size
    gen = torch.Generator(device=device).manual_seed(seed)
    coords = fourier_coordinates(d, grid.radius, device=device)
    idx = torch.randint(len(frames), (n,), generator=gen, device=device)
    angle = torch.rand(n, generator=gen, device=device, dtype=dtype)*2*math.pi
    # Continuous off-bank in-plane angles and small three-dimensional perturbations.
    omega = torch.randn((n, 3), generator=gen, device=device, dtype=dtype)*math.radians(1.)
    skew = omega.new_zeros((n, 3, 3))
    skew[:, 0, 1], skew[:, 1, 0] = -omega[:, 2], omega[:, 2]
    skew[:, 0, 2], skew[:, 2, 0] = omega[:, 1], -omega[:, 1]
    skew[:, 1, 2], skew[:, 2, 1] = -omega[:, 0], omega[:, 0]
    truth = frames[idx] @ rz(angle) @ torch.matrix_exp(skew)
    shifts = (torch.rand((n, q, 2), generator=gen, device=device, dtype=dtype)-.5)*3
    truth_q = torch.randint(q, (n,), generator=gen, device=device)
    true_shift = shifts[torch.arange(n, device=device), truth_q]
    params = torch.tensor([12000., 26000., .43, .0197, 2.7e7, .1, APIX, 0., .2], device=device, dtype=dtype).repeat(n, 1)
    params[:, 2] += torch.arange(n, device=device, dtype=dtype)*.37
    fine = _oversampled_half(volume, 3, 2)
    unattenuated = project_fourier(fine, truth, coords*2)
    signal = unattenuated*evaluate_ctf(params, coords, d)*phases(coords.to(dtype), -true_shift, d)
    del fine
    clean = torch.fft.irfft2(dense_spectrum(signal, coords, d), s=(d, d))
    sigma2_pixel = clean.square().mean((-1, -2))/snr
    noise = torch.randn(clean.shape, generator=gen, device=device, dtype=dtype)*sigma2_pixel.sqrt()[:, None, None]
    images = torch.fft.rfft2(clean+noise).contiguous()
    images[:, 0, 0] = 0
    norm_weight = torch.where(coords.square().sum(-1) == 0, 0., 2.).to(dtype)
    signal_energy = (signal.abs().square()*norm_weight).sum(-1)
    unattenuated_energy = (unattenuated.abs().square()*norm_weight).sum(-1)
    return {"images": images, "coords": coords, "params": params, "shifts": shifts,
        "truth": truth, "true_shifts": true_shift, "sigma2_fourier": sigma2_pixel*d*d,
        "snr_realized": clean.square().mean((-1, -2))/noise.square().mean((-1, -2)),
        "snr": snr, "truth_shift_in_bank": True,
        "ctf_signal_norm": signal_energy.sqrt(),
        "ctf_attenuation_fraction": (signal_energy/unattenuated_energy).sqrt(),
        "ctf_signal_norm_definition": "Independent Fourier half-plane, multiplicity 2, DC excluded to match the observed bandlimited image and likelihood.",
        "truth_rotation_note": "continuous in-plane angle, plus Gaussian 1-degree axis perturbation around a bank view"}


def geodesic(a, b):
    cosine = ((a*b).sum((-1, -2))-1)/2
    return torch.rad2deg(cosine.clamp(-1, 1).acos())


def angular_stats(x):
    x = x.double()
    return {"median_deg": float(torch.quantile(x, .5)), "p90_deg": float(torch.quantile(x, .9)),
            "per_particle_deg": x.tolist()}


def posterior_metrics(cart, polar, rotations, truth, topk=16):
    a, b = cart.flatten(1).double(), polar.flatten(1).double()
    ia, ib = a.argmax(-1), b.argmax(-1)
    m = len(rotations)
    ka, kb = a.topk(min(topk, a.shape[1])).indices, b.topk(min(topk, b.shape[1])).indices
    overlap = (ka[:, :, None] == kb[:, None, :]).any(-1).double().mean(-1)*100
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    kl = (la.exp()*(la-lb)).sum(-1)
    return {"cartesian_planted_error": angular_stats(geodesic(rotations[ia % m], truth)),
        "polar_planted_error": angular_stats(geodesic(rotations[ib % m], truth)),
        "top1_pose_agreement_percent": float((ia == ib).double().mean()*100),
        "top1_rotation_agreement_percent": float((ia % m == ib % m).double().mean()*100),
        "winner_angular_discrepancy": angular_stats(geodesic(rotations[ia % m], rotations[ib % m])),
        "top16_overlap_percent_mean": float(overlap.mean()), "top16_overlap_percent_per_particle": overlap.tolist(),
        "posterior_kl_cart_to_polar_nats_summary": scalar_summary(kl),
        "posterior_kl_cart_to_polar_nats_mean": float(kl.mean()),
        "posterior_kl_cart_to_polar_nats_max": float(kl.max()), "posterior_kl_per_particle": kl.tolist()}



from benchmarks.cryoem._pka_report import (
    correlation,
    cubic_transfer_diagnostic,
    kl_diagnostic,
    posterior_kl_interpretation,
    posterior_kl_section,
    posterior_oversample_diagnostic,
    report_md,
    scalar_summary,
)
from benchmarks.cryoem._pka_scaling import (
    MEASUREMENT_REVISION,
    SCALE_METHODS,
    SCALE_POINTS,
    _retained_scale_rows,
    _scaling_inputs,
    cartesian_segmented_measurement,
    cartesian_tiled_measurement,
    measure_residency,
    prepared_polar_measurement,
    remap_tile_summary,
    residency_table,
    sampled_cartesian_measurement,
    scale_point,
    scaling_fits,
    scorer_storage,
    structural_residency,
    tensor_storage_bytes,
)



def polar_roll_oracle(scorer, y, c, shifts, variance):
    """Independent explicit circular roll and weighted FP64 pointwise sum."""
    g, templates = scorer.grid, scorer.template_rings
    phase = phases(g.coords.reshape(-1, 2), shifts, g.box_size).reshape(len(y), -1, g.n_rings, g.n_phi)
    aligned = y[:, None]*phase
    w = g.quadrature_weights[None, None]/variance[:, None, None, None]
    output = y.real.new_empty((len(y), shifts.shape[1], len(templates), g.n_phi))
    weighted = (aligned.conj()*c[:, None]*w).flatten(-2).flatten(0, 1)
    energy_weight = (c.abs().square()*w[:, 0]).flatten(-2)
    # Still explicit cyclic rolls, batched only to avoid 256 tiny GEMM launches.
    # Folding the CTF into the left operands avoids N copies of every template.
    for start in range(0, g.n_phi, 16):
        count = min(16, g.n_phi-start)
        rotated = torch.stack([torch.roll(templates, -ell, -1)
                               for ell in range(start, start+count)]).flatten(0, 1).flatten(-2)
        cross = (weighted@rotated.T).real.reshape(len(y), shifts.shape[1], count, len(templates))
        energy = (energy_weight@rotated.abs().square().T).reshape(len(y), count, len(templates))
        output[..., start:start+count] = (cross-.5*energy[:, None]).transpose(-2, -1)
    return output


def cartesian_oracle(volume, data, rotations, oversample, chunk=16):
    """FP64 exhaustive Cartesian weighted sums, independent of GEMM scorer."""
    fine = _oversampled_half(volume, 3, oversample)
    k, d = data["coords"], volume.shape[0]
    y = data["images"][:, k[:, 1] % d, k[:, 0]]
    c = evaluate_ctf(data["params"], k, d)
    aligned = y[:, None]*phases(k.double(), data["shifts"], d)
    beta = torch.where(k.square().sum(-1) == 0, 0., 2.).double()
    w = beta[None]/data["sigma2_fourier"][:, None]
    left = (aligned.conj()*c[:, None]*w[:, None]).flatten(0, 1)
    energy_left = w*c.square()
    output = y.real.new_empty((len(y), data["shifts"].shape[1], len(rotations)))
    for start in range(0, len(rotations), chunk):
        s = project_fourier(fine, rotations[start:start+chunk], k*oversample)
        cross = (left@s.T).real.reshape(len(y), data["shifts"].shape[1], len(s))
        energy = energy_left@s.abs().square().T
        output[:, :, start:start+len(s)] = cross-.5*energy[:, None]
    return output


def cast_scorer(reference, dtype):
    """Layer A casts the SAME prepared discrete model, isolating arithmetic."""
    scorer = copy.copy(reference)
    scorer.grid = copy.copy(reference.grid)
    for key, value in vars(reference.grid).items():
        if isinstance(value, torch.Tensor):
            setattr(scorer.grid, key, value.float())
    for key, value in vars(reference).items():
        if isinstance(value, torch.Tensor):
            setattr(scorer, key, value.to(torch.complex64 if value.is_complex() else torch.float32))
    scorer.matrix_dtype = dtype
    if hasattr(scorer, "_prepare_harmonic_caches"):
        scorer._prepare_harmonic_caches()
    return scorer


def matrix_dtypes(args):
    """BF16 vendor GEMM is unsafe on the tested ROCm alpha; explicit opt-in only."""
    types = [("fp32", torch.float32), ("fp16", torch.float16)]
    if getattr(args, "include_bf16", False):
        types.append(("bf16", torch.bfloat16))
    return types


def layer_a_metrics(actual, summary, oracle, threshold):
    """Dense arithmetic and returned fused summaries against explicit cyclic rolls."""
    flat = oracle.flatten(1).double()
    reference = PoseShardSummary.from_scores(flat, 16)
    selected = flat.gather(1, summary.top_indices)
    dense_error = float((actual.double()-oracle).norm()/oracle.norm())
    selected_error = float((summary.top_scores.double()-selected).norm()/selected.norm())
    overlap = float((summary.top_indices[:, :, None] == reference.top_indices[:, None, :]).any(-1).double().mean()*100)
    return {"relative_score_l2_error": dense_error,
        "online_selected_score_relative_l2_error": selected_error,
        "online_lse_max_absolute_error": float((summary.lse-reference.lse).abs().max()),
        "online_vs_own_dense_lse_max_absolute_error": float((summary.lse-torch.logsumexp(actual.flatten(1).double(), -1)).abs().max()),
        "top16_exact_ordered_match": bool(torch.equal(summary.top_indices, reference.top_indices)),
        "top16_set_overlap_percent": overlap, "relative_l2_threshold": threshold,
        "dense_relative_l2_pass": dense_error < threshold,
        "online_selected_relative_l2_pass": selected_error < threshold,
        "top16_set_pass": overlap == 100.,
        "all_required_checks_pass": dense_error < threshold and selected_error < threshold and overlap == 100.}


def _canonical_prepared_model(grid, seed):
    """Seeded exact FP64 ring model, independent of any volume interpolation."""
    gen = torch.Generator(device=grid.coords.device).manual_seed(seed)
    shape = (grid.bandlimit+1, grid.n_rings, 3)
    modes = torch.arange(shape[0], device=grid.coords.device, dtype=torch.float64)
    radial = torch.exp(-2*(grid.radii/grid.radius).square())
    values = torch.complex(torch.randn(shape, generator=gen, device=grid.coords.device, dtype=torch.float64),
                           torch.randn(shape, generator=gen, device=grid.coords.device, dtype=torch.float64))
    values *= grid.n_phi*radial[None, :, None]/(1+modes[:, None, None]).sqrt()
    values[0] = values[0].real.clone()
    model = object.__new__(PolarRingScorer)
    model.grid, model.oversample, model.interpolation = grid, 1, "cubic"
    model.matrix_dtype = torch.float64
    model.base_rotations = grid.fibonacci_frames(3)
    # Even harmonics describe Re(G), odd harmonics Im(G), enforcing Friedel.
    model._g = values.contiguous()
    rings = model.template_rings
    model._h_even = torch.fft.rfft(rings.abs().square(), dim=-1)[..., :2*grid.bandlimit+1:2].permute(2, 1, 0).contiguous()
    model.template_truncation_norm = grid.radii.new_zeros(3)
    model._prepare_harmonic_caches()
    return model


def _canonical_ring_observations(model, snr, seed):
    """Strong astigmatism, subpixel shifts and Friedel-symmetric ring noise."""
    g = model.grid
    gen = torch.Generator(device=g.coords.device).manual_seed(seed)
    n, q = 4, 3
    shifts = (torch.rand((n, q, 2), generator=gen, device=g.coords.device, dtype=torch.float64)-.5)*3
    params = torch.tensor([12000., 26000., .43, .0197, 2.7e7, .1, APIX, 0., .2],
                           device=g.coords.device, dtype=torch.float64).repeat(n, 1)
    params[:, 2] += torch.arange(n, device=g.coords.device)*.37
    ctf = evaluate_ctf(params, g.coords.flatten(0, 1), g.box_size).reshape(n, g.n_rings, g.n_phi)
    templates = model.template_rings
    chosen = torch.stack([torch.roll(templates[index % len(templates)], -(7+29*index), -1)
                          for index in range(n)])
    phase = phases(g.coords.flatten(0, 1), -shifts[:, 0], g.box_size).reshape_as(chosen)
    clean = ctf*chosen*phase
    variance = clean.abs().square().mean((-1, -2))/snr
    half_shape = (n, g.n_rings, g.n_phi//2)
    noise = torch.complex(torch.randn(half_shape, generator=gen, device=g.coords.device, dtype=torch.float64),
                          torch.randn(half_shape, generator=gen, device=g.coords.device, dtype=torch.float64))/math.sqrt(2)
    noise = torch.cat((noise, noise.conj()), -1)*variance.sqrt()[:, None, None]
    return clean+noise, ctf, shifts, variance


def canonical_layer_a(xyz, electrons, args):
    """Canonical angular/radial algebra with small batch/view counts for bounded verification."""
    print("Canonical Layer A: D=256, R=108, Nr=108, L=63, A=256; N=4,V=3,Q=3", flush=True)
    grid = PolarRingGrid(256, bandlimit=63, n_phi=256, n_rings=108, radius=108,
                        device=args.device, dtype=torch.float64)
    scorer = _canonical_prepared_model(grid, args.seed)
    result = {"D": 256, "R": 108, "n_rings": 108, "L": 63, "A": 256,
        "N": 4, "V": 3, "Q": 3, "snr_results": [],
        "measurement_source_sha256": dict(getattr(args, "measurement_source_sha256", {})),
        "scope": "Seeded analytic FP64 prepared-ring algebra fixture, not a PDB-derived volume: Friedel parity and angular support |j|<=63 are imposed explicitly. Energy is computed from |rings|^2 with every even harmonic 0..126 retained. Exact requested radial/angular configuration verifies the same per-(particle,view,shift) algebra used by scaling. PDB 1ATP remains the independent Layer-B model.",
        "model_source": "seeded analytic prepared bandlimited rings",
        "defocus_u_A": 12000., "defocus_v_A": 26000.,
        "snr_contract": "Mean-square clean ring amplitude divided by complex ring-noise variance; this Layer-A fixture does not claim real-space image SNR.",
        "oracle": "Explicit FP64 cyclic rolls and weighted pointwise sums on the same prepared bandlimited rings.",
        "online_error_scope": "Dense relative L2 tests all scores; fused online relative L2 tests its returned Top16 values at their global IDs. The fused path deliberately does not expose a full angle-score tensor."}
    for snr in (.05, .01):
        rings, ctf, shifts, variance = _canonical_ring_observations(scorer, snr, args.seed)
        oracle = polar_roll_oracle(scorer, rings, ctf, shifts, variance)
        arithmetic = {}
        for name, dtype, threshold in (("fp64", torch.float64, 1e-13),
                                       ("fp32", torch.float32, 1e-5),
                                       ("fp16", torch.float16, 5e-4)):
            model = scorer if dtype == torch.float64 else cast_scorer(scorer, dtype)
            options = dict(particle_rings=rings if dtype == torch.float64 else rings.cfloat(),
                ctf=ctf if dtype == torch.float64 else ctf.float(), shifts=shifts,
                weights=variance.reciprocal()[:, None, None])
            actual = model.score(None, **options)
            summary, diagnostic = model.score_online_lse(None, **options, topk=16, return_diagnostics=True)
            arithmetic[name] = {**layer_a_metrics(actual, summary, oracle, threshold),
                                "online_diagnostics": diagnostic}
            del actual, summary, model
        result["snr_results"].append({"snr": snr, "arithmetic": arithmetic})
    result["all_required_checks_pass"] = all(row["all_required_checks_pass"]
        for snr in result["snr_results"] for row in snr["arithmetic"].values())
    return result


def correctness(xyz, electrons, args):
    print("Criterion I: FP64 two-layer correctness", flush=True)
    d = args.oracle_box
    volume = density(xyz, electrons, d, args.device, torch.float64)
    radius = min(d/2-2, d*APIX/2.5)
    grid = PolarRingGrid(d, bandlimit=(args.n_phi-2)//4, n_phi=args.n_phi,
        radius=radius, n_rings=math.ceil(2*radius), device=args.device, dtype=torch.float64)
    frames = grid.fibonacci_frames(args.oracle_views)
    scorer = PolarRingScorer(volume, frames, grid, oversample=2)
    rotations = scorer.rotations.flatten(0, 1)
    norm = (scorer.template_rings.abs().square()*grid.quadrature_weights).sum((-1, -2)).sqrt()
    results = {"box": d, "radius": radius, "resolution_A": d*APIX/radius,
        "n_phi": grid.n_phi, "bandlimit": grid.bandlimit, "n_rings": grid.n_rings,
        "views": len(frames), "particles": args.oracle_particles, "shifts": args.shifts,
        "template_discarded_relative_norm_max": float((scorer.template_truncation_norm/norm).max()), "snr_results": []}
    for snr in (.05, .01):
        print(f"  SNR={snr}: explicit FP64 rolls and Cartesian enumeration", flush=True)
        data = observations(volume, grid, frames, args.oracle_particles, args.shifts, snr, args.seed)
        y = scorer.resample_particles(data["images"])
        c = evaluate_ctf(data["params"], grid.coords.flatten(0, 1), d).reshape_as(y.real)
        weights = data["sigma2_fourier"].reciprocal()[:, None, None]
        oracle = polar_roll_oracle(scorer, y, c, data["shifts"], data["sigma2_fourier"])
        truth_summary = PoseShardSummary.from_scores(oracle.flatten(1), 16)
        layer_a, arithmetic_scores = {}, {}
        for name, dtype in [("fp64_fft", torch.float64), *matrix_dtypes(args)]:
            model = scorer if dtype == torch.float64 else cast_scorer(scorer, dtype)
            opts = dict(particle_rings=y if dtype == torch.float64 else y.cfloat(),
                ctf=c if dtype == torch.float64 else c.float(), shifts=data["shifts"], weights=weights)
            actual = model.score(None, **opts)
            if dtype != torch.float64:
                arithmetic_scores[name] = actual
            summary = model.score_online_lse(None, **opts, topk=16,
                shift_chunk_size=1, view_chunk_size=min(4, len(frames)))
            layer_a[name] = {"relative_score_l2_error": float((actual.double()-oracle).norm()/oracle.norm()),
                "online_selected_score_relative_l2_error": float((summary.top_scores.double()-oracle.flatten(1).gather(1, summary.top_indices)).norm()/oracle.flatten(1).gather(1, summary.top_indices).norm()),
                "online_lse_max_absolute_error": float((summary.lse-truth_summary.lse).abs().max()),
                "online_vs_own_dense_lse_max_absolute_error": float((summary.lse-torch.logsumexp(actual.flatten(1).double(), -1)).abs().max()),
                "top16_exact_ordered_match": bool(torch.equal(summary.top_indices, truth_summary.top_indices)),
                "top16_set_overlap_percent": float((summary.top_indices[:, :, None] == truth_summary.top_indices[:, None, :]).any(-1).double().mean()*100)}
        layer_b = {}
        cart2 = None
        for os in (1, 2):
            cart = cartesian_oracle(volume, data, rotations, os, args.oracle_chunk)
            layer_b[f"cartesian_{os}x"] = posterior_metrics(cart, oracle, rotations, data["truth"])
            layer_b[f"cartesian_{os}x"]["deployed_arithmetic"] = {
                name: posterior_metrics(cart, scores, rotations, data["truth"])
                for name, scores in arithmetic_scores.items()}
            if os == 1:
                cart1 = cart
            else:
                cart2 = cart
        layer_b["cartesian_1x_vs_2x"] = posterior_metrics(cart2, cart1, rotations, data["truth"])
        coarse = cart2.reshape(len(y), args.shifts, len(frames), grid.n_phi)[..., ::2]
        coarse_rots = rotations.reshape(len(frames), grid.n_phi, 3, 3)[:, ::2].flatten(0, 1)
        ids = coarse.flatten(1).argmax(-1) % len(coarse_rots)
        coarse_error = angular_stats(geodesic(coarse_rots[ids], data["truth"]))
        fine_error = layer_b["cartesian_2x"]["polar_planted_error"]
        delta = abs(coarse_error["median_deg"]-fine_error["median_deg"])
        layer_b["coarser_cartesian_time_to_accuracy"] = {"n_phi": grid.n_phi//2,
            "cartesian_planted_error": coarse_error, "polar_planted_error": fine_error,
            "median_difference_deg": delta, "tolerance_deg": args.accuracy_tolerance_deg,
            "equal_accuracy_within_tolerance": delta <= args.accuracy_tolerance_deg,
            "note": "Finite sample comparison; does not prove equal accuracy for unsampled poses."}
        results["snr_results"].append({"snr": snr, "realized_snr_mean": float(data["snr_realized"].mean()),
            "sigma2_fourier": data["sigma2_fourier"].tolist(), "layer_a": layer_a, "layer_b": layer_b})
        if args.section == "all":
            results.setdefault("posterior_kl", {"box": d, "particles": len(y), "views": len(frames),
                "angles": grid.n_phi, "shifts": args.shifts, "radius": radius, "snr_results": []})["snr_results"].append(
                {"snr": snr, **posterior_oversample_diagnostic(volume, data, grid, frames, cart2)})
    return results


def power2(x, dim):
    peak = x.abs().amax(dim=dim, keepdim=True)
    _, exponent = torch.frexp(peak)
    return torch.where(peak == 0, 1., torch.ldexp(torch.ones_like(peak), exponent-1))


class CartesianGemm:
    """Two real vendor GEMMs per rotation chunk, then streaming global summary."""
    def __init__(self, slices, data, dtype, chunk=256):
        self.n, self.q = data["shifts"].shape[:2]
        self.j, self.dtype, self.chunk = len(slices), dtype, chunk
        k, d = data["coords"], data["images"].shape[-2]
        c = evaluate_ctf(data["params"], k, d)
        beta = torch.where(k.square().sum(-1) == 0, 0., 2.)
        w = beta[None]/data["sigma2_fourier"][:, None]
        y = data["images"][:, k[:, 1] % d, k[:, 0]]
        a = (w*c*y)[:, None]*phases(k.float(), data["shifts"], d)
        self.a = self.pack(torch.cat((a.real, a.imag), -1).reshape(self.n*self.q, -1), -1)
        self.b = self.pack(torch.cat((slices.real, slices.imag), -1).T.contiguous(), -2)
        self.c = self.pack(w*c.square(), -1)
        self.e = self.pack(slices.abs().square().T.contiguous(), -2)
        self.backend = "torch.mm FP32" if dtype == torch.float32 else "torch.mm(out_dtype=float32)"
        self.mm(self.a, (self.b[0][:, :1], self.b[1][..., :1]))

    def pack(self, x, dim):
        if self.dtype == torch.float32:
            return x.float(), x.new_ones((1, 1))
        scale = power2(x, dim)
        if self.dtype == torch.float16:
            scale = (scale*2.**-14).clamp_min(torch.finfo(torch.float32).tiny)
        return (x/scale).to(self.dtype), scale

    def mm(self, a, b):
        if self.dtype == torch.float32:
            out = torch.mm(a[0], b[0])
        elif a[0].is_cuda and self.dtype == torch.bfloat16:
            # Never enter the ROCm alpha hipBLASLt BF16 path, even on opt-in.
            from triton_cryoem.polar_ring_fft import _polar_half_mm_kernel, triton
            m, k, j = a[0].shape[0], a[0].shape[1], b[0].shape[1]
            left, right = a[0].contiguous(), b[0].contiguous()
            out = torch.empty((m, j), device=left.device, dtype=torch.float32)
            _polar_half_mm_kernel[(triton.cdiv(m, 32), triton.cdiv(j, 64), 1)](
                left, right, out, m, j, k, 32, 64, 32, num_warps=4)
            self.backend = "Triton WMMA BF16 (vendor hang guard)"
        elif a[0].is_cuda:
            out = torch.mm(a[0], b[0], out_dtype=torch.float32)
        else:
            out = torch.mm(a[0].float(), b[0].float())
            self.backend = "CPU FP32 fallback (quantized operands)"
        return out*a[1]*b[1]

    def score(self):
        result = None
        for start in range(0, self.j, self.chunk):
            stop = min(start+self.chunk, self.j)
            b = (self.b[0][:, start:stop], self.b[1] if self.dtype == torch.float32 else self.b[1][:, start:stop])
            e = (self.e[0][:, start:stop], self.e[1] if self.dtype == torch.float32 else self.e[1][:, start:stop])
            cross, energy = self.mm(self.a, b), self.mm(self.c, e)
            log = cross.reshape(self.n, self.q, stop-start)-.5*energy[:, None]
            ids = torch.arange(self.q, device=log.device)[:, None]*self.j+torch.arange(start, stop, device=log.device)
            part = PoseShardSummary.from_scores(log.flatten(1), 16, ids.flatten())
            result = part if result is None else merge_pose_shard_topk_lse(result, part, 16)
        return result


def gather_bank(volume, rotations, coords, chunk):
    bank = volume.new_empty((len(rotations), len(coords)))
    for start in range(0, len(rotations), chunk):
        bank[start:start+chunk] = project_fourier(volume, rotations[start:start+chunk], coords)
    return bank


def performance(xyz, electrons, args):
    print("Criterion II: synchronized GPU timings including online LSE/Top16", flush=True)
    d, n, v, a, q = args.perf_box, args.particles, args.views, args.n_phi, args.shifts
    radius = 108 if d == 256 else min(d//2-2, int(d*APIX/2.51))
    volume = density(xyz, electrons, d, args.device, torch.float32)
    grid = PolarRingGrid(d, bandlimit=(a-2)//4, n_phi=a, n_rings=math.ceil(2*radius), radius=radius, device=args.device)
    frames = grid.fibonacci_frames(v)
    rotations = grid.rotations(frames).flatten(0, 1)
    data = observations(volume, grid, frames, n, q, .01, args.seed+1)
    rows, prep = [], {}
    k = data["coords"]
    prep["cartesian_1x_unique_slice_gather"] = timed(lambda: gather_bank(volume, rotations, k, args.rotation_chunk), args.repeats)
    slices = gather_bank(volume, rotations, k, args.rotation_chunk)
    for step, label in ((1, "equal_grid"), (2, "coarser_grid")):
        s = slices.reshape(v, a, -1)[:, ::step].reshape(-1, len(k)).contiguous()
        bank_rotations = rotations.reshape(v, a, 3, 3)[:, ::step].flatten(0, 1)
        if step == 2:
            prep["cartesian_coarser_unique_slice_gather"] = timed(lambda: gather_bank(volume, bank_rotations, k, args.rotation_chunk), args.repeats)
        gather_timing = prep["cartesian_1x_unique_slice_gather" if step == 1 else "cartesian_coarser_unique_slice_gather"]
        for name, dtype in matrix_dtypes(args):
            print(f"  Primary #1 Cartesian {label} {name}", flush=True)
            pack_ms = timed(lambda: CartesianGemm(s, data, dtype, args.rotation_chunk), args.repeats)
            model = CartesianGemm(s, data, dtype, args.rotation_chunk)
            timing = timed(model.score, args.repeats)
            summary = model.score()
            errors = angular_stats(geodesic(bank_rotations[summary.top_indices[:, 0] % len(bank_rotations)], data["truth"]))
            def cartesian_end_to_end():
                fresh_slices = gather_bank(volume, bank_rotations, k, args.rotation_chunk)
                fresh = CartesianGemm(fresh_slices, data, dtype, args.rotation_chunk)
                return fresh.score()
            total_timing = timed(cartesian_end_to_end, args.repeats)
            rows.append({"method": f"cartesian_gemm_{name}_{label}", "priority": 1, "matrix_dtype": name,
                "grid": label, "angles": a//step, "pose_particles": n*q*v*(a//step),
                "scoring_online": timing, "operand_preparation": pack_ms, "backend": model.backend,
                "reference_gather_ms": gather_timing["median_ms"], "planted_pose_error": errors,
                "end_to_end": total_timing,
                "mpose_particles_per_second": n*q*v*(a//step)/(timing["median_ms"]*1000)})
            del model
    del slices, s
    gc.collect()
    if args.device.startswith("cuda"):
        from triton_cryoem.kernels import triton_estep_pose_search_v2
        def vector_score():
            result = None
            for qi in range(q):
                for start in range(0, len(rotations), args.rotation_chunk):
                    stop = min(start+args.rotation_chunk, len(rotations))
                    residual = triton_estep_pose_search_v2(volume, data["images"], rotations[start:stop].contiguous(),
                        data["params"], shifts=data["shifts"][:, qi].contiguous(), fourier_radius_cutoff=radius)
                    part = PoseShardSummary.from_scores(-.5*residual/data["sigma2_fourier"][:, None], 16, offset=qi*len(rotations)+start)
                    result = part if result is None else merge_pose_shard_topk_lse(result, part, 16)
            return result
        print("  Secondary #2 tiled FP32 vector operator", flush=True)
        timing = timed(vector_score, args.repeats)
        rows.append({"method": "cartesian_vector_v2_fp32", "priority": 2, "matrix_dtype": "fp32", "grid": "equal_grid",
            "angles": a, "pose_particles": n*q*v*a, "scoring_online": timing,
            "end_to_end": timing,
            "mpose_particles_per_second": n*q*v*a/(timing["median_ms"]*1000),
            "includes_reference_gather": True, "note": "Existing v2 API gathers on each shift/rotation chunk; residual constant is pose-independent."})
    prep["polar_2x_reference"] = timed(lambda: PolarRingScorer(volume, frames, grid, oversample=2), args.repeats)
    scorer = PolarRingScorer(volume, frames, grid, oversample=2)
    prep["polar_particle_resample"] = timed(lambda: scorer.resample_particles(data["images"]), args.repeats)
    rings = scorer.resample_particles(data["images"])
    prep["polar_ctf_preparation"] = timed(lambda: evaluate_ctf(data["params"], grid.coords.flatten(0, 1), d), args.repeats)
    ctf = evaluate_ctf(data["params"], grid.coords.flatten(0, 1), d).reshape_as(rings.real)
    norm = (scorer.template_rings.abs().square()*grid.quadrature_weights).sum((-1, -2)).sqrt()
    for name, dtype in matrix_dtypes(args):
        print(f"  Polar FFT {name}", flush=True)
        scorer.matrix_dtype = dtype
        scorer._prepare_harmonic_caches()
        options = dict(particle_rings=rings, ctf=ctf, weights=data["sigma2_fourier"].reciprocal()[:, None, None],
            shifts=data["shifts"], topk=16, shift_chunk_size=args.shift_chunk, view_chunk_size=args.view_chunk)
        timing = timed(lambda: scorer.score_online_lse(None, **options), args.repeats)
        summary, diagnostics = scorer.score_online_lse(None, **options, return_diagnostics=True)
        errors = angular_stats(geodesic(rotations[summary.top_indices[:, 0] % len(rotations)], data["truth"]))
        def polar_end_to_end():
            fresh = PolarRingScorer(volume, frames, grid, oversample=2, matrix_dtype=dtype)
            return fresh.score_online_lse(data["images"], data["params"],
                weights=options["weights"], shifts=data["shifts"], topk=16,
                shift_chunk_size=args.shift_chunk, view_chunk_size=args.view_chunk)
        total_timing = timed(polar_end_to_end, args.repeats)
        rows.append({"method": f"polar_fft_{name}", "priority": 3, "matrix_dtype": name, "grid": "equal_grid",
            "angles": a, "pose_particles": n*q*v*a, "scoring_online": timing,
            "mpose_particles_per_second": n*q*v*a/(timing["median_ms"]*1000), "online_diagnostics": diagnostics,
            "planted_pose_error": errors,
            "end_to_end": total_timing,
            "reference_gather_ms": prep["polar_2x_reference"]["median_ms"],
            "particle_preparation_ms": prep["polar_particle_resample"]["median_ms"]+prep["polar_ctf_preparation"]["median_ms"]})
    primary = {row["matrix_dtype"]: row["scoring_online"]["median_ms"] for row in rows if row["priority"] == 1 and row["grid"] == "equal_grid"}
    for row in rows:
        row["speedup_vs_primary_fp32"] = primary["fp32"]/row["scoring_online"]["median_ms"]
        row["speedup_vs_primary_same_dtype"] = primary[row["matrix_dtype"]]/row["scoring_online"]["median_ms"]
        row["scoring_plus_preparation_ms"] = row["scoring_online"]["median_ms"]+row.get("reference_gather_ms", 0)+row.get("particle_preparation_ms", 0)+row.get("operand_preparation", {}).get("median_ms", 0)
    equal_accuracy = []
    for dtype, _ in matrix_dtypes(args):
        cart = next(r for r in rows if r["method"] == f"cartesian_gemm_{dtype}_coarser_grid")
        polar = next(r for r in rows if r["method"] == f"polar_fft_{dtype}")
        delta = abs(cart["planted_pose_error"]["median_deg"]-polar["planted_pose_error"]["median_deg"])
        qualified = delta <= args.accuracy_tolerance_deg
        equal_accuracy.append({"matrix_dtype": dtype, "snr": .01, "same_particles": n,
            "cartesian_error": cart["planted_pose_error"], "polar_error": polar["planted_pose_error"],
            "median_difference_deg": delta, "tolerance_deg": args.accuracy_tolerance_deg,
            "equal_accuracy_within_tolerance": qualified,
            "scoring_time_ratio_cartesian_over_polar": cart["scoring_online"]["median_ms"]/polar["scoring_online"]["median_ms"],
            "prep_plus_scoring_time_ratio_cartesian_over_polar": cart["end_to_end"]["median_ms"]/polar["end_to_end"]["median_ms"],
            "equal_accuracy_speedup_claim_qualified": qualified})
    return {"box": d, "pixel_size_A": APIX, "radius": radius, "resolution_A": d*APIX/radius,
        "particles": n, "views": v, "angles": a, "shifts": q, "n_rings": grid.n_rings,
        "bandlimit": grid.bandlimit, "template_discarded_relative_norm_max": float((scorer.template_truncation_norm/norm).max()),
        "prepared_input_reuse": "Particle ring and Cartesian operand preparation measured separately; each reference bank gathered once.",
        "preparation": prep, "rows": rows, "time_to_accuracy": equal_accuracy}





def parse_args(argv=None):
    external = Path("/mnt/f/triton_cryoem_data/results_abinitio_v021")
    default_dir = external
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cif", type=Path, default=external/"1ATP.cif" if (external/"1ATP.cif").exists() else None)
    parser.add_argument("--output", type=Path, default=default_dir/"pka_1atp_polar_vs_gemm_benchmark.json")
    parser.add_argument("--report", type=Path, default=default_dir/"astra_v021_polar_ring_fft_report.md")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--oracle-box", type=int, default=128)
    parser.add_argument("--perf-box", type=int, default=256)
    parser.add_argument("--oracle-particles", type=int, default=32)
    parser.add_argument("--oracle-views", type=int, default=8)
    parser.add_argument("--particles", type=int, default=64)
    parser.add_argument("--views", type=int, default=16)
    parser.add_argument("--n-phi", type=int, default=256)
    parser.add_argument("--shifts", type=int, default=3)
    parser.add_argument("--rotation-chunk", type=int, default=256)
    parser.add_argument("--oracle-chunk", type=int, default=64)
    parser.add_argument("--shift-chunk", type=int, default=3)
    parser.add_argument("--view-chunk", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--accuracy-tolerance-deg", type=float, default=1.)
    parser.add_argument("--include-bf16", action="store_true", help="Opt-in Triton BF16 only; never vendor BF16 on GPU")
    parser.add_argument("--cartesian-view-tile", type=int, default=8)
    parser.add_argument("--single-pass-cartesian", action="store_true",
        help="Time cached scoring segments inside each actual complete Cartesian re-slicing pass, reducing large-V runtime; default uses independent timing passes")
    parser.add_argument("--scale-point", help="One measured N,V,Q point; use --resume to assemble bounded runs")
    parser.add_argument("--scale-method", choices=SCALE_METHODS, help="One method at a point; every finished method is checkpointed")
    parser.add_argument("--refresh-polar", action="store_true",
        help="With --resume and one --scale-point, replace only its selected Polar method(s); preserve all Cartesian measurements")
    parser.add_argument("--residency-views", type=int, nargs="+", default=[16384])
    parser.add_argument("--residency-method", choices=("fp16", "fp32"))
    parser.add_argument("--resume", action="store_true", help="Keep completed sections/scale points from the output file")
    parser.add_argument("--section", choices=("all", "correctness", "layer-a-scale", "performance", "scale", "kl", "residency"), default="all")
    args = parser.parse_args(argv)
    for name in ("oracle_box", "perf_box", "oracle_particles", "oracle_views", "particles", "views", "n_phi", "shifts", "rotation_chunk", "oracle_chunk", "shift_chunk", "view_chunk", "repeats", "cartesian_view_tile"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.n_phi < 8 or args.n_phi % 4 or args.oracle_box % 2 or args.perf_box % 2:
        parser.error("n-phi must be divisible by 4 and >=8; boxes must be even")
    if args.oracle_particles > 64:
        parser.error("FP64 correctness cohorts must use N <= 64")
    if args.cif is not None and not args.cif.is_file():
        parser.error(f"explicit --cif file does not exist: {args.cif}")
    for name in ("output", "report"):
        if not getattr(args, name).resolve().is_relative_to(EXTERNAL.resolve()):
            parser.error(f"--{name} must stay inside {EXTERNAL}; repository outputs are forbidden")
    if args.scale_point:
        try:
            args.scale_point = tuple(map(int, args.scale_point.split(",")))
        except ValueError:
            parser.error("--scale-point must be N,V,Q")
        if args.scale_point not in SCALE_POINTS:
            parser.error(f"--scale-point must be one of {SCALE_POINTS}")
    if args.scale_method and not args.scale_point:
        parser.error("--scale-method requires --scale-point")
    if args.refresh_polar and (not args.resume or not args.scale_point or args.section != "scale"
            or args.scale_method is not None and not args.scale_method.startswith("polar_")):
        parser.error("--refresh-polar requires --resume --section scale --scale-point N,V,Q and an optional Polar --scale-method")
    if any(v not in (256, 1024, 4096, 16384) for v in args.residency_views):
        parser.error("--residency-views must use 256, 1024, 4096, or 16384")
    return args


@torch.no_grad()
def main(argv=None):
    started = time.perf_counter()
    args = parse_args(argv)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    blas_preference = "CPU"
    if args.device.startswith("cuda") and hasattr(torch.backends.cuda, "preferred_blas_library"):
        blas_preference = str(torch.backends.cuda.preferred_blas_library("cublaslt"))
    xyz, electrons, model = atomic_model(args.cif, args.seed)
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    git_status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    result = {"schema_version": "0.2.1", "measurement_revision": MEASUREMENT_REVISION,
        "scope": "Synthetic finite-pose-bank scoring benchmark, not a reconstruction of EMPIAR particles.",
        "provenance": {"started_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
            "git_head": git_head.stdout.strip(), "git_dirty": bool(git_status.stdout.strip()),
            "source_sha256": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
                "benchmarks/cryoem/benchmark_polar_pka_synthetic.py", "triton_cryoem/polar_ring_fft.py", "triton_cryoem/_kernels_impl.py")}},
        "model": model, "environment": {"device": torch.cuda.get_device_name() if args.device.startswith("cuda") else "CPU",
            "torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda, "platform": platform.platform(),
            "blas_preference": blas_preference, "blas_preference_note": "cublaslt selects hipBLASLt on ROCm where supported; PyTorch may fall back per operation",
            "gpu_reported_memory_bytes": torch.cuda.get_device_properties(0).total_memory if args.device.startswith("cuda") else None},
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                      if not k.startswith("_")},
        "contracts": ["Atomic Gaussian FWHM=2.2 Angstrom, element-electron/occupancy weights, centered mass-normalized density; simplified Coulomb-density proxy, not electron scattering factors.",
            "Layer-B and scaling nominal SNR is clean bandlimited real-space image mean-square / iid real-space noise variance. Unnormalized FFT variance is D^2 times pixel variance. Canonical Layer A instead uses explicitly labeled ring-domain signal/noise variance on an independent seeded prepared model.",
            "Astigmatic CTF: defocus 12000/26000 A, particle-dependent axis, 300-kV wavelength 0.0197 A; random subpixel shifts in +/-1.5 pixels.",
            "Translation truth belongs to the supplied random per-particle bank; rotation truth is continuous and off-bank. Full equal-prior discrete softmax uses physical variance with no fitted temperature.",
            "Cartesian independent half-plane uses factor 2, DC excluded. Polar full-circle radial area quadrature uses no extra factor 2; its interpolated-noise pseudo-posterior ignores induced inter-ring noise covariance.",
            "Canonical Layer A uses independent seeded analytic FP64 prepared bandlimited rings with explicit torch.roll(-ell); lower precision casts that same model. PDB 1ATP Layer B includes interpolation, quadrature, angular truncation and particle resampling error, with its separate real-space image SNR contract.",
            "Centered log likelihood is sum(w*Re(conj(Y*positive_shift_phase)*C*S) - 0.5*w*abs(C*S)^2), with physical inverse Fourier noise variance in w. Raw magnitudes across Cartesian and polar quadratures are not compared; Layer B reports full posterior KL and pose metrics.",
            "Nphi=256 means explicit L=63, not automatic 2.5 A angular convergence. Report discarded norm and accuracy rather than assuming the nominal radial cutoff establishes resolution.",
            "Performance medians use torch.cuda.Event and synchronization after separate warmup; compilation is excluded. Polar prepared scoring has 11 repeats. FP32 online reductions cast only final summary stores to FP64/int64. Output memory is O(N*16).",
            "Strict cached-API scoring caches Cartesian weighted/phased operands but only Polar rings/CTF. The separately measured matched prepared-core metric caches Polar dynamic Fourier operands too; warmed preparation cost, retained storage and strict-summary agreement are reported explicitly.",
            "Scaling preparation fields are warmed CUDA-event measurements. Polar end-to-end is a disclosed sum of directly measured full reference preparation, particle resampling/CTF, particle harmonics and scoring; Cartesian large-bank timings extrapolate complete measured tiles.",
            "Scaling inputs share one reference volume/grid and one current-N synthetic observation cohort across V. Observations use fixed 256 source frames; every measured scoring pass evaluates its complete requested V view bank. Input generation is outside scoring timings.",
            "Primary baseline uses two vendor torch.mm products with FP32 output; reduced inputs receive exact power-of-two scaling. FP32 TF32 and reduced-precision reductions are disabled.",
            "Arithmetic labels: primary hipBLASLt FP32 uses native FP32 operands with TF32 disabled. Polar FP32 targets use split-FP16 WMMA radial contraction and DFT synthesis with FP32 accumulation, not bitwise IEEE FP32 operations; Polar FP16 uses row-scaled FP16 radial contraction and single-pass FP16 DFT synthesis. Fused online LSE and Top-K use FP32 scores and INT32 indices. Polar precision claims refer to the measured Layer-A error thresholds and Top16 overlap, not native-FP32 instruction equivalence.",
            "Crowther A/2 is the requested comparison label, not a proof that an object-dependent angular criterion or equal accuracy is satisfied."]}
    args.measurement_source_sha256 = result["provenance"]["source_sha256"]
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("measurement_revision") != MEASUREMENT_REVISION:
            raise ValueError("Cannot resume an older measurement revision; use a fresh external output")
        if previous["model"].get("sha256") != model.get("sha256") or previous["arguments"]["seed"] != args.seed:
            raise ValueError("Resume requires the same molecular model and random seed")
        for section in ("correctness", "canonical_layer_a", "performance", "scale_sweep", "posterior_kl", "residency_measurements", "execution_history"):
            if section in previous:
                result[section] = previous[section]
    result.setdefault("execution_history", []).append({"provenance": copy.deepcopy(result["provenance"]),
        "arguments": copy.deepcopy(result["arguments"])})
    for path in (args.output, args.report):
        path.parent.mkdir(parents=True, exist_ok=True)
    def save():
        result["vram_structural_residency"] = residency_table(result)
        points = result.get("scale_sweep", {}).get("points", [])
        if "scale_sweep" in result:
            result["scale_sweep"]["linear_fits"] = scaling_fits(points)
        done = {(p["N"], p["V"], p["Q"]) for p in points if p.get("complete")}
        result["completion"] = {"completed_scale_points": len(done), "required_scale_points": len(SCALE_POINTS),
            "prepared_scale_points": sum(all(any(row["method"] == f"polar_a256_{dtype}" and "pure_scoring_prepared" in row
                for row in point["rows"]) for dtype in ("fp16", "fp32")) for point in points),
            "missing_scale_points": [list(p) for p in SCALE_POINTS if p not in done],
            "correctness_complete": "correctness" in result, "kl_complete": "posterior_kl" in result,
            "canonical_layer_a_complete": "canonical_layer_a" in result,
            "canonical_layer_a_pass": result.get("canonical_layer_a", {}).get("all_required_checks_pass", False),
            "residency_16384_complete": all(any(r["views"] == 16384 and r["matrix_dtype"] == dtype
                for r in result.get("residency_measurements", [])) for dtype in ("fp16", "fp32"))}
        elapsed = time.perf_counter()-started
        result["provenance"].update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=elapsed)
        result["runtime_under_180_seconds"] = elapsed < 180.
        temporary = args.output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(args.output)
        args.report.write_text(report_md(result), encoding="utf-8")
    if args.section in ("all", "layer-a-scale") and "canonical_layer_a" not in result:
        result["canonical_layer_a"] = canonical_layer_a(xyz, electrons, args)
        save()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.section in ("all", "correctness") and "correctness" not in result:
        result["correctness"] = correctness(xyz, electrons, args)
        if "posterior_kl" in result["correctness"]:
            result["posterior_kl"] = result["correctness"].pop("posterior_kl")
        save()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.section == "performance":
        result["performance"] = performance(xyz, electrons, args)
        save()
    if args.section in ("all", "scale"):
        sweep = result.setdefault("scale_sweep", {"required_points": [list(p) for p in SCALE_POINTS],
            "required_methods": list(SCALE_METHODS), "points": []})
        def save_point(point):
            point["measurement_source_sha256"] = result["provenance"]["source_sha256"]
            sweep["points"] = [p for p in sweep["points"] if (p["N"], p["V"], p["Q"]) != (point["N"], point["V"], point["Q"])]+[point]
            sweep["points"].sort(key=lambda p: SCALE_POINTS.index((p["N"], p["V"], p["Q"])))
            save()
        for n, v, q in ([args.scale_point] if args.scale_point else SCALE_POINTS):
            previous = next((p for p in sweep["points"] if (p["N"], p["V"], p["Q"]) == (n, v, q)), None)
            if previous is not None and previous.get("complete") and not args.refresh_polar:
                continue
            save_point(scale_point(xyz, electrons, args, n, v, q, existing=previous, checkpoint=save_point))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if hasattr(args, "_scale_input_cache"):
            del args._scale_input_cache
    if args.section in ("all", "kl") and "posterior_kl" not in result:
        if not model.get("is_pka_structure"):
            raise ValueError("The required Layer-B KL investigation needs PDB 1ATP via --cif")
        result["posterior_kl"] = posterior_kl_section(xyz, electrons, args)
        save()
    if args.section in ("all", "residency"):
        resident = result.setdefault("residency_measurements", [])
        known = {(r["views"], r["matrix_dtype"]) for r in resident}
        for point in result.get("scale_sweep", {}).get("points", []):
            for row in point["rows"]:
                key = (point["V"], row["matrix_dtype"])
                if row["method"].startswith("polar_") and point["V"] in args.residency_views and key not in known:
                    resident.append({"views": point["V"], "matrix_dtype": row["matrix_dtype"],
                        "full_polar_bank_allocated": True, "harmonic_bank_bytes": row["harmonic_bank_bytes"],
                        "scorer_tensor_storage_bytes": row["scorer_tensor_storage_bytes"],
                        "peak_allocated_bytes": row["peak_allocated_bytes"],
                        "measurement": "Entire resident bank allocated and used by the full scale scoring run."})
                    known.add(key)
        def save_residency(measurements):
            result["residency_measurements"] = measurements
            save()
        result["residency_measurements"] = measure_residency(xyz, electrons, args,
            existing=result.get("residency_measurements"), checkpoint=save_residency)
    save()
    print(f"Saved {args.output}\nSaved {args.report}", flush=True)


if __name__ == "__main__":
    main()

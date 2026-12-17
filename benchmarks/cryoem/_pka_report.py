"""Posterior KL divergence diagnostics, cubic-rolloff probes, and Markdown report generation."""
from __future__ import annotations

import math
import sys

import numpy as np
import torch

from triton_cryoem.ab_initio import evaluate_ctf
from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer, _interpolation_weights

APIX = 1.06


def _bench():
    return sys.modules["benchmarks.cryoem.benchmark_polar_pka_synthetic"]


def density(*args, **kwargs):
    return _bench().density(*args, **kwargs)


def observations(*args, **kwargs):
    return _bench().observations(*args, **kwargs)


def cartesian_oracle(*args, **kwargs):
    return _bench().cartesian_oracle(*args, **kwargs)


def posterior_metrics(*args, **kwargs):
    return _bench().posterior_metrics(*args, **kwargs)


def scaling_fits(*args, **kwargs):
    return _bench().scaling_fits(*args, **kwargs)


def scalar_summary(values):
    values = torch.as_tensor(values).double()
    return {"median": float(values.quantile(.5)), "p75": float(values.quantile(.75)),
            "p90": float(values.quantile(.9)), "mean": float(values.mean()), "max": float(values.max())}


def correlation(x, y):
    x, y = torch.as_tensor(x).double(), torch.as_tensor(y).double()
    x, y = x-x.mean(), y-y.mean()
    divisor = x.norm()*y.norm()
    return float((x*y).sum()/divisor) if float(divisor) > 0 else None


def kl_diagnostic(cart, polar, signal_norm, attenuation):
    a, b = cart.flatten(1).double().log_softmax(-1), polar.flatten(1).double().log_softmax(-1)
    kl = (a.exp()*(a-b)).sum(-1)
    low = signal_norm <= signal_norm.quantile(.25)
    high_kl = kl >= kl.quantile(.75)
    return {"kl_nats": scalar_summary(kl), "per_particle_kl_nats": kl.tolist(),
        "ctf_signal_norm": signal_norm.tolist(), "ctf_attenuation_fraction": attenuation.tolist(),
        "pearson_kl_vs_ctf_signal_norm": correlation(kl, signal_norm),
        "pearson_kl_vs_ctf_attenuation": correlation(kl, attenuation),
        "spearman_kl_vs_ctf_signal_norm": correlation(kl.argsort().argsort(), signal_norm.argsort().argsort()),
        "low_signal_quartile_mean_kl": float(kl[low].mean()),
        "other_particles_mean_kl": float(kl[~low].mean()) if bool((~low).any()) else None,
        "top_kl_quartile_in_low_signal_quartile_fraction": float(low[high_kl].double().mean()),
        "interpretation": "Descriptive correlations on one seeded finite sample; not evidence of causal CTF-null concentration."}


def cubic_transfer_diagnostic():
    """Catmull--Rom response to an exact Fourier-grid sinusoid, averaged over offsets."""
    frac = torch.linspace(0., 1., 257, dtype=torch.float64)
    offsets = torch.tensor([-1., 0., 1., 2.], dtype=torch.float64)
    weights = torch.stack(_interpolation_weights(frac, True), -1)
    rows = []
    for oversample in (1, 2, 3, 4):
        for original_omega in (.25*math.pi, .5*math.pi, .75*math.pi, math.pi):
            phase = original_omega/oversample*(offsets[None]-frac[:, None])
            response = (weights*torch.exp(1j*phase)).sum(-1)
            rows.append({"oversample": oversample, "original_grid_omega_over_pi": original_omega/math.pi,
                "mean_amplitude": float(response.abs().mean()), "minimum_amplitude": float(response.abs().min()),
                "mean_squared_error_from_unity": float((response-1).abs().square().mean())})
    return {"rows": rows, "definition": "One-dimensional Catmull--Rom interpolation of exp(i omega j), uniformly averaged fractional offsets; omega is divided by oversample.",
        "limit": "An explanatory transfer probe, not a fitted correction to the molecule or posterior; multidimensional attenuation depends on each axis and real-space support."}


def posterior_oversample_diagnostic(volume, data, grid, frames, cart2):
    rows, scores, norms = [], [], []
    for oversample in (1, 2, 3, 4):
        print(f"    Layer B polar oversample={oversample}", flush=True)
        scorer = PolarRingScorer(volume, frames, grid, oversample=oversample)
        rings = scorer.resample_particles(data["images"])
        ctf = evaluate_ctf(data["params"], grid.coords.flatten(0, 1), grid.box_size).reshape_as(rings.real)
        actual = scorer.score(None, particle_rings=rings, ctf=ctf,
            shifts=data["shifts"], weights=data["sigma2_fourier"].reciprocal()[:, None, None])
        scores.append(actual)
        norms.append({"template_area_norm": float((scorer.template_rings.abs().square()*grid.quadrature_weights).sum().sqrt()),
                      "particle_area_norm": float((rings.abs().square()*grid.quadrature_weights).sum().sqrt())})
        rows.append({"oversample": oversample, **kl_diagnostic(cart2, actual, data["ctf_signal_norm"], data["ctf_attenuation_fraction"]), **norms[-1]})
        del scorer, rings, ctf
    lattice_area = float(2*(data["coords"].square().sum(-1) > 0).sum())
    polar_area = float(grid.quadrature_weights.sum())
    ratio = lattice_area/polar_area
    reference_mean = rows[0]["kl_nats"]["mean"]
    for row, score in zip(rows, scores):
        row["mean_kl_drop_from_1x_nats"] = reference_mean-row["kl_nats"]["mean"]
        row["mean_kl_drop_from_1x_percent"] = 100*(1-row["kl_nats"]["mean"]/reference_mean) if reference_mean else 0.
        row["template_norm_relative_to_4x"] = row["template_area_norm"]/norms[-1]["template_area_norm"]
        row["particle_norm_relative_to_4x"] = row["particle_area_norm"]/norms[-1]["particle_area_norm"]
        row["area_normalized_diagnostic"] = kl_diagnostic(cart2, score*ratio, data["ctf_signal_norm"], data["ctf_attenuation_fraction"])
    return {"reference": "Cartesian FP64 2x on identical poses/particles/shifts", "rows": rows,
        "area_normalization": {"cartesian_weight_sum_dc_excluded": lattice_area, "polar_weight_sum": polar_area,
            "analytic_disk_area": math.pi*grid.radius**2, "cartesian_over_polar": ratio,
            "rule": "Area-only diagnostic multiplies every polar log score by the fixed lattice/disk ratio. No fitted temperature or empirical KL optimization is used."},
        "cubic_kernel_rolloff": cubic_transfer_diagnostic(),
        "interpretation": "Oversampling changes volume and particle interpolation together. Residual KL also contains angular truncation, disk/lattice quadrature, correlated interpolated noise, and finite radial/angular sampling; it need not decrease monotonically."}


def posterior_kl_section(xyz, electrons, args):
    d = 128
    volume = density(xyz, electrons, d, args.device, torch.float64)
    radius = d*APIX/2.5
    grid = PolarRingGrid(d, bandlimit=63, n_phi=256, n_rings=math.ceil(2*radius), radius=radius,
                        device=args.device, dtype=torch.float64)
    frames = grid.fibonacci_frames(args.oracle_views)
    rotations = grid.rotations(frames).flatten(0, 1)
    result = {"box": d, "particles": 32, "views": len(frames), "angles": 256,
              "shifts": 3, "radius": radius, "snr_results": []}
    for snr in (.05, .01):
        data = observations(volume, grid, frames, 32, 3, snr, args.seed)
        cart2 = cartesian_oracle(volume, data, rotations, 2, args.oracle_chunk)
        result["snr_results"].append({"snr": snr,
            **posterior_oversample_diagnostic(volume, data, grid, frames, cart2)})
    return result



def posterior_kl_interpretation(section):
    """Describe observed diagnostics without assuming oversampling improves KL."""
    paragraphs, comparisons, norm_details, area_details, signal_details = [], [], [], [], []
    area_relative_changes, signal_rows = [], []
    for sample in section["snr_results"]:
        rows = {row["oversample"]: row for row in sample["rows"]}
        if not all(os in rows for os in (1, 2, 4)):
            continue
        one, two, four = (rows[os] for os in (1, 2, 4))
        k1, k2, k4 = (row["kl_nats"]["mean"] for row in (one, two, four))
        change = k4-k1
        direction = "rose" if change > 0 else "fell" if change < 0 else "was unchanged"
        percentage = 100*change/k1 if k1 else None
        later_percent = 100*(k4-k2)/k2 if k2 else None
        relative = f" ({percentage:+.2f}%)" if percentage is not None else ""
        later = f" ({later_percent:+.2f}%)" if later_percent is not None else ""
        comparisons.append((k1, k4))
        paragraphs.append(f"At SNR={sample['snr']}, mean KL is {k1:.6f}, {k2:.6f}, and {k4:.6f} nats at oversample 1, 2, and 4. "
            f"It {direction} by {abs(change):.6f} nats{relative} from 1x to 4x; 2x to 4x changes it by {k4-k2:+.6f} nats{later}.")
        ratio = sample["area_normalization"]["cartesian_over_polar"]
        area_mean = two["area_normalized_diagnostic"]["kl_nats"]["mean"]
        area_relative_changes.append(abs(area_mean-k2)/k2 if k2 else math.inf)
        area_details.append(f"SNR={sample['snr']}: {ratio:.9f} area multiplier changes 2x mean KL by {area_mean-k2:+.6g} nats")
        pearson = two["pearson_kl_vs_ctf_signal_norm"]
        signal_rows.append(two)
        correlation_text = f"{pearson:+.3f}" if pearson is not None else "undefined"
        signal_details.append(f"SNR={sample['snr']}: Pearson KL versus CTF-attenuated signal norm {correlation_text}; "
            f"lowest-signal-quartile mean KL {two['low_signal_quartile_mean_kl']:.6f} versus {two['other_particles_mean_kl']:.6f} for the rest; "
            f"{100*two['top_kl_quartile_in_low_signal_quartile_fraction']:.1f}% of the highest-KL quartile lies in the lowest-signal quartile")
        norm_details.append(f"SNR={sample['snr']}: particle-ring norm is {100*one['particle_norm_relative_to_4x']:.2f}% at 1x and {100*two['particle_norm_relative_to_4x']:.2f}% at 2x, relative to 4x")
    if comparisons:
        if all(k4 >= k1 for k1, k4 in comparisons):
            trend = "Increasing oversampling from 1x to 4x did not lower mean KL in either measured SNR condition. Improved interpolation convergence alone does not remove this posterior discrepancy in the current experiment."
        elif all(k4 < k1 for k1, k4 in comparisons):
            trend = "Increasing oversampling from 1x to 4x lowered mean KL in each measured SNR condition; the residual values above remain finite-sample discrepancies."
        else:
            trend = "The direction of the 1x-to-4x mean-KL change differs across measured SNR conditions; there is no uniform improvement in this sample."
        paragraphs = [" ".join(paragraphs) + " " + trend]
        area_conclusion = " Each mean changes by less than 1%; the area correction leaves almost all the observed discrepancy." if max(area_relative_changes) < .01 else ""
        paragraphs.append("Area-only normalization: " + "; ".join(area_details) + "." + area_conclusion + " No temperature is fitted.")
        tail_conclusion = (" The highest-KL quartile is not enriched in the lowest-signal quartile in either condition, which does not support a simple low-signal-tail explanation."
            if all(row["top_kl_quartile_in_low_signal_quartile_fraction"] <= .25 for row in signal_rows) else "")
        paragraphs.append("The 2x signal-norm diagnostics are " + "; ".join(signal_details) + ". "
            "A 25% overlap is the nominal unenriched fraction." + tail_conclusion + " These descriptive statistics do not establish causation or statistical significance.")
        paragraphs[-1] += " Noise variance is set separately for each particle to hold its nominal SNR fixed, so a smaller absolute CTF-attenuated signal norm also receives less noise; this correlation does not test a low-effective-SNR tail under fixed experimental noise."
        first = section["snr_results"][0]
        first_rows = {row["oversample"]: row for row in first["rows"]}
        roll = {row["oversample"]: row for row in first["cubic_kernel_rolloff"]["rows"]
                if row["original_grid_omega_over_pi"] == 1.}
        if all(os in roll for os in (1, 2, 4)):
            paragraphs.append(f"The independent cubic-kernel probe at original-grid Nyquist has mean amplitude "
                f"{roll[1]['mean_amplitude']:.6f}, {roll[2]['mean_amplitude']:.6f}, and {roll[4]['mean_amplitude']:.6f} at 1x, 2x, and 4x. "
                f"Template-ring norm is already {100*first_rows[1]['template_norm_relative_to_4x']:.3f}% at 1x and {100*first_rows[2]['template_norm_relative_to_4x']:.3f}% at 2x relative to 4x. "
                + "; ".join(norm_details) + ". The particle and template norms converge differently. "
                "These probes do not isolate angular truncation, spatial quadrature, or interpolated-noise covariance as the dominant source of KL.")
        paragraphs[-1] += f" Results describe this seeded N={section['particles']} cohort; values from a different cohort are not a paired before/after comparison."
    return paragraphs


def report_md(result):
    lines = ["# Synthetic 1ATP PKA Polar/GEMM benchmark", "", result["scope"], "",
        f"Model: `{result['model']['source']}`. {result['model'].get('subset', result['model'].get('warning', ''))}",
        f"Device: {result['environment']['device']}; PyTorch {result['environment']['torch']}; HIP {result['environment']['hip']}.", "",
        "## Method and limits", ""]
    lines += [f"- {x}" for x in result["contracts"]]
    if "canonical_layer_a" in result:
        section = result["canonical_layer_a"]
        lines += ["", "## Canonical D256 Layer-A algebra", "",
            "D=256, R=108, Nr=108, L=63, A=256; N=4, V=3, Q=3. " + section["scope"],
            section.get("snr_contract", ""),
            section["online_error_scope"], "",
            "| SNR | arithmetic | all-score relative L2 | online Top16-value relative L2 | L2 threshold | LSE max abs | Top16 set overlap % | fused online | pass |",
            "|---:|---|---:|---:|---:|---:|---:|---|---|"]
        for snr in section["snr_results"]:
            for name, row in snr["arithmetic"].items():
                lines.append(f"| {snr['snr']} | {name} | {row['relative_score_l2_error']:.6g} | {row['online_selected_score_relative_l2_error']:.6g} | {row['relative_l2_threshold']:.6g} | {row['online_lse_max_absolute_error']:.6g} | {row['top16_set_overlap_percent']:.3f} | {row['online_diagnostics']['fused_dft_online']} | {row['all_required_checks_pass']} |")
    if "correctness" in result:
        c = result["correctness"]
        lines += ["", "## Criterion I: two-layer FP64 oracle", "",
            f"D={c['box']}, N={c['particles']}, V={c['views']}, A={c['n_phi']}, Q={c['shifts']}, Nr={c['n_rings']}, L={c['bandlimit']}. Maximum template discarded/retained norm: {c['template_discarded_relative_norm_max']:.6g}.", "",
            "| SNR | arithmetic | score relative L2 | online LSE max abs | ordered Top16 exact | set overlap % |", "|---|---|---:|---:|---|---:|"]
        notes = []
        for s in c["snr_results"]:
            for name, m in s["layer_a"].items():
                lines.append(f"| {s['snr']} | {name} | {m['relative_score_l2_error']:.4g} | {m['online_lse_max_absolute_error']:.4g} | {m['top16_exact_ordered_match']} | {m['top16_set_overlap_percent']:.3f} |")
        lines += ["", "Layer B compares Cartesian FP64 with the FP64 polar-roll discretization; arithmetic effects are isolated in Layer A.", "",
            "| SNR | Cartesian reference | Cart median/p90 deg | FP64 Polar median/p90 deg | pose Top1 agree % | winner discrepancy median/p90 deg | Top16 overlap % | KL mean/max nats |", "|---|---|---|---|---:|---|---:|---|"]
        for s in c["snr_results"]:
            for name in ("cartesian_1x", "cartesian_2x"):
                m = s["layer_b"][name]
                def pair(key):
                    return f"{m[key]['median_deg']:.3f}/{m[key]['p90_deg']:.3f}"
                lines.append(f"| {s['snr']} | {name} | {pair('cartesian_planted_error')} | {pair('polar_planted_error')} | {m['top1_pose_agreement_percent']:.2f} | {pair('winner_angular_discrepancy')} | {m['top16_overlap_percent_mean']:.2f} | {m['posterior_kl_cart_to_polar_nats_mean']:.5g}/{m['posterior_kl_cart_to_polar_nats_max']:.5g} |")
            eq = s["layer_b"]["coarser_cartesian_time_to_accuracy"]
            notes += ["", f"SNR {s['snr']}: coarser Cartesian A={eq['n_phi']} median error {eq['cartesian_planted_error']['median_deg']:.3f} deg; equal accuracy within {eq['tolerance_deg']} deg: **{eq['equal_accuracy_within_tolerance']}**."]
            oversampling = s["layer_b"]["cartesian_1x_vs_2x"]
            notes.append(f"Cartesian 1x versus 2x: Top1 agreement {oversampling['top1_pose_agreement_percent']:.2f}%; mean KL(2x || 1x) {oversampling['posterior_kl_cart_to_polar_nats_mean']:.5g} nats.")
        lines += notes
        lines += ["", "Combined discretization + arithmetic versus Cartesian FP64 2x (1x variants are also in JSON):", "",
            "| SNR | Polar arithmetic | median/p90 planted deg | Top1 agree % | winner discrepancy median/p90 deg | Top16 overlap % | KL mean/max nats |",
            "|---|---|---|---:|---|---:|---|"]
        for s in c["snr_results"]:
            for name, m in s["layer_b"]["cartesian_2x"]["deployed_arithmetic"].items():
                err, discrepancy = m["polar_planted_error"], m["winner_angular_discrepancy"]
                lines.append(f"| {s['snr']} | {name} | {err['median_deg']:.3f}/{err['p90_deg']:.3f} | {m['top1_pose_agreement_percent']:.2f} | {discrepancy['median_deg']:.3f}/{discrepancy['p90_deg']:.3f} | {m['top16_overlap_percent_mean']:.2f} | {m['posterior_kl_cart_to_polar_nats_mean']:.5g}/{m['posterior_kl_cart_to_polar_nats_max']:.5g} |")
    if "performance" in result:
        p = result["performance"]
        lines += ["", "## Criterion II: fair performance hierarchy", "",
            f"D={p['box']}, {p['pixel_size_A']} A/px, cutoff {p['resolution_A']:.5f} A, R={p['radius']}, N={p['particles']}, V={p['views']}, A={p['angles']}, Q={p['shifts']}, L={p['bandlimit']}.", "",
            "| priority / method | scoring + online ms | effective MPose-particles/s | speedup vs primary FP32 | speedup vs primary same dtype | measured end-to-end ms |", "|---|---:|---:|---:|---:|---:|"]
        for r in p["rows"]:
            lines.append(f"| {r['priority']} / {r['method']} | {r['scoring_online']['median_ms']:.3f} | {r['mpose_particles_per_second']:.3f} | {r['speedup_vs_primary_fp32']:.3f} | {r['speedup_vs_primary_same_dtype']:.3f} | {r['end_to_end']['median_ms']:.3f} |")
        lines += ["", "Preparation is reported separately in JSON. End-to-end is independently timed (new reference gather, operand/particle preparation, scoring and reduction); the sum of component medians is also retained in JSON. Primary Cartesian uses 1x trilinear unique slices; Polar uses 2x cubic gather. Secondary v2 includes its own repeated slice preparation. Cached scoring and total time must both be considered.", "",
            "Coarser-grid time-to-accuracy below uses the same full-resolution particles as the timing run, SNR=0.01. The declared tolerance is not a statistical equivalence test.", ""]
        for eq in p["time_to_accuracy"]:
            lines.append(f"- {eq['matrix_dtype']}: Cartesian coarser median/p90 {eq['cartesian_error']['median_deg']:.3f}/{eq['cartesian_error']['p90_deg']:.3f} deg; Polar {eq['polar_error']['median_deg']:.3f}/{eq['polar_error']['p90_deg']:.3f} deg; equal within {eq['tolerance_deg']} deg: **{eq['equal_accuracy_within_tolerance']}**; measured Cartesian/Polar time ratio {eq['scoring_time_ratio_cartesian_over_polar']:.3f} (including prep: {eq['prep_plus_scoring_time_ratio_cartesian_over_polar']:.3f}).")
    if "scale_sweep" in result:
        lines += ["", "## Exact scaling grid and sampled Cartesian baseline", "",
            "D=256, R=108, Nr=108, L=63, Q=3, 1.06 A/px. Polar measures every pose with 11 warmed CUDA-event repeats; large Cartesian banks use at most six complete tiles and are extrapolated explicitly. Each N uses one fixed synthetic particle batch generated from 256 source frames and reused unchanged across V; the scored Fibonacci view bank still uses the full requested V.", "",
            "| N | V | method | mode | prepared scoring ms | end-to-end ms | peak GB | required unchunked GB |",
            "|---:|---:|---|---|---:|---:|---:|---:|"]
        for point in result["scale_sweep"]["points"]:
            for row in point["rows"]:
                peak = row.get("peak_allocated_bytes") or 0
                core = row.get("pure_scoring_prepared", row["scoring_online"])
                lines.append(f"| {point['N']} | {point['V']} | {row['method']} | {row.get('measurement_mode', 'unknown')} | {core['median_ms']:.4f} | {row['end_to_end']['median_ms']:.4f} | {peak/1e9:.4f} | {row.get('required_full_bank_gb', 0):.4f} |")
        lines += ["", "Cartesian end-to-end includes the measured tile's 3D slice gather, packing, GEMM and Top16/LSE; incomplete banks use median(tile) times total tiles. V>=1024 never runs all tiles. Polar end-to-end is explicitly the sum of directly measured whole-bank reference preparation, particle resampling/harmonic preparation, and each prepared-scoring sample; it is not an independently timed full pass. Reference gather/FFT preparation is warmed using one 64-view tile, matching the constructor's fixed internal tile shape, before one measured full-bank construction. Every requested full (N,V) scoring shape has a separate untimed warmup before its eleven samples.", "",
            "| N | V | dtype | particle prep ms | energy/radial GEMM ms | DFT Stage1 ms | Flash Stage2 ms | LSE-only ms | TopK overhead ms |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
        for point in result["scale_sweep"]["points"]:
            for row in point["rows"]:
                stages = row.get("stage_breakdown_ms")
                if stages:
                    lse = row.get("lse_only_no_topk_ms")
                    overhead = row.get("topk_overhead_ms")
                    lines.append(f"| {point['N']} | {point['V']} | {row['matrix_dtype']} | {stages['particle_harmonic_prep_ms']:.4f} | {stages['energy_and_radial_gemm_ms']:.4f} | {stages['dft_stage1_ms']:.4f} | {stages['flash_reduce_stage2_ms']:.4f} | {lse if lse is not None else ''} | {overhead if overhead is not None else ''} |")
        lines += ["", "OLS T = a + b (N V), including measured/sampled inputs as labeled above:", "",
            "| method | metric | points | a ms | b ns / particle-view | MPose-particles/s | MView-particles/s | R squared |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
        for fit in result["scale_sweep"].get("linear_fits", []):
            lines.append(f"| {fit['method']} | {fit['metric']} | {fit['points']} | {fit['fixed_overhead_ms']:.4f} | {fit['slope_ns_per_particle_view']:.4f} | {fit['asymptotic_mpose_particles_per_second']} | {fit['asymptotic_mview_particles_per_second']} | {fit['r_squared']} |")
    if "vram_structural_residency" in result:
        table = result["vram_structural_residency"]
        lines += ["", "## VRAM structural residency", "", table["definitions"], "",
            "| V | Cartesian A128 raw FP16/FP32 GB | Cartesian A256 raw FP16/FP32 GB | Polar cross-only FP16/FP32 GB | measured Polar full-bank FP16/FP32 GB |",
            "|---:|---:|---:|---|---|"]
        for row in table["rows"]:
            actual = []
            for dtype in ("fp16", "fp32"):
                values = [m["harmonic_bank_bytes"] for m in row["measured"] if m["matrix_dtype"] == dtype]
                actual.append(f"{max(values)/1e9:.4f}" if values else "pending")
            lines.append(f"| {row['views']} | {row['cartesian_a128_complex_fp16_bytes']/1e9:.4f} / {row['cartesian_a128_complex64_bytes']/1e9:.4f} | {row['cartesian_a256_complex_fp16_bytes']/1e9:.4f} / {row['cartesian_a256_complex64_bytes']/1e9:.4f} | {row['polar_active_cross_complex_fp16_bytes']/1e9:.4f} / {row['polar_active_cross_complex_fp32_bytes']/1e9:.4f} | {' / '.join(actual)} |")
        lines += ["", "The reported GPU memory property can differ from physical VRAM under WSL. Successful whole-bank allocation establishes residency for Polar; Cartesian full-bank values above are analytical bytes, while measured tile allocation is recorded separately. Cross-only storage is not total workspace or total scorer residency."]
    if "posterior_kl" in result:
        section = result["posterior_kl"]
        lines += ["", "## Layer-B KL investigation", "",
            f"PDB 1ATP, D={section['box']}, N={section['particles']}, V={section['views']}, A={section['angles']}, Q={section['shifts']}. Reference is Cartesian 2x FP64 at exactly the same poses and shifts.", "",
            "| SNR | Polar oversample | KL median | p75 | p90 | mean | max | mean drop from 1x % | Pearson KL / CTF signal norm | area-adjusted mean KL |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for snr in section["snr_results"]:
            for row in snr["rows"]:
                stats = row["kl_nats"]
                pearson = row["pearson_kl_vs_ctf_signal_norm"]
                lines.append(f"| {snr['snr']} | {row['oversample']} | {stats['median']:.6g} | {stats['p75']:.6g} | {stats['p90']:.6g} | {stats['mean']:.6g} | {stats['max']:.6g} | {row['mean_kl_drop_from_1x_percent']:.3f} | {pearson if pearson is not None else 'undefined'} | {row['area_normalized_diagnostic']['kl_nats']['mean']:.6g} |")
            area = snr["area_normalization"]
            lines += ["", f"SNR {snr['snr']}: lattice weight sum {area['cartesian_weight_sum_dc_excluded']:.8g}; polar disk weight sum {area['polar_weight_sum']:.8g}; ratio {area['cartesian_over_polar']:.8g}. {area['rule']}"]
        lines += ["", section["snr_results"][0]["interpretation"], "",
            "Cubic interpolation roll-off is separately probed with exact grid sinusoids at pi/4, pi/2, 3pi/4 and pi. JSON includes mean/minimum response at oversample 1–4, ring/template norm convergence, all per-particle KL values and CTF signal norms. These diagnostics distinguish interpolation and area effects without fitting a posterior temperature."]
        for paragraph in posterior_kl_interpretation(section):
            lines += ["", paragraph]
    if "completion" in result:
        c = result["completion"]
        lines += ["", "## Completion", "",
            f"Measured script work: {result['provenance'].get('wall_seconds', 0):.3f} seconds; below 180 seconds: {result.get('runtime_under_180_seconds', False)}.",
            f"Measured complete scale points: {c['completed_scale_points']}/{c['required_scale_points']}; matched prepared-core points: {c.get('prepared_scale_points', 0)}/{c['required_scale_points']}; original two-layer correctness: {c['correctness_complete']}; canonical D256 Layer A measured/pass: {c.get('canonical_layer_a_complete', False)}/{c.get('canonical_layer_a_pass', False)}; Layer B KL: {c['kl_complete']}; V=16384 residency (both dtypes): {c['residency_16384_complete']}.",
            "Incomplete rows remain explicitly pending; repeated bounded runs use --resume and preserve completed measurements."]
    lines += ["", "## Provenance", "", "- [PDB 1ATP](https://www.rcsb.org/structure/1ATP)",
        "- JSON records molecular SHA256, source SHA256, environment, seed, every timing sample and each bounded invocation.", ""]
    return "\n".join(lines)


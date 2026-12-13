"""Multi-GPU Cross-Vendor Matrix Summarizer (RX 9070 XT, Tesla T4, RTX 4070 TiS / 4080 / 5070 / 5070 Ti / 5080).

Supports direct ingestion of both local `benchmark_results_*.json` files AND
friend-returned `回传结果包_*.zip` archives placed in `benchmarks/friend_returns/`
(or passed via `--friend-zips`), automatically overriding TDP with actual sampled
mean loaded board Watts from `gpu_live_telemetry_<TAG>.json` when available!
"""

from __future__ import annotations

import argparse
import json
import pathlib
import zipfile


GPU_CATALOG = {
    "MI50_gfx906": {
        "display": "AMD Radeon Pro VII / Instinct MI50 (Vega 20 gfx906, 4MB L2, HBM2)",
        "l2_llc_mib": 4.0,
        "spec_bw_gbps": 1024.0,
        "tdp_watts": 250.0,
        "measured_loaded_watts": 250.0,
        "msrp_usd": 1899.0,
        "street_usd": 250.0,
    },
    "Radeon780M_gfx1103": {
        "display": "AMD Radeon 780M Laptop iGPU (RDNA 3 gfx1103, Shared APU)",
        "l2_llc_mib": 2.0,
        "spec_bw_gbps": 89.6,
        "tdp_watts": 25.0,
        "measured_loaded_watts": 25.0,
        "msrp_usd": 499.0,
        "street_usd": 499.0,
    },
    "gfx1201": {
        "display": "AMD Radeon RX 9070 XT (RDNA 4, 64MB IC)",
        "l2_llc_mib": 64.0,
        "spec_bw_gbps": 640.0,
        "tdp_watts": 304.0,
        "measured_loaded_watts": 292.3,
        "msrp_usd": 599.0,
        "street_usd": 699.0,
    },
    "RX9070XT": {
        "display": "AMD Radeon RX 9070 XT (RDNA 4, 64MB IC)",
        "l2_llc_mib": 64.0,
        "spec_bw_gbps": 640.0,
        "tdp_watts": 304.0,
        "measured_loaded_watts": 292.3,
        "msrp_usd": 599.0,
        "street_usd": 699.0,
    },
    "T4": {
        "display": "NVIDIA Tesla T4 (Turing sm_75, 4MB L2)",
        "l2_llc_mib": 4.0,
        "spec_bw_gbps": 320.0,
        "tdp_watts": 70.0,
        "measured_loaded_watts": 70.0,
        "msrp_usd": 2299.0,
        "street_usd": 750.0,
    },
    "RTX4060TI": {
        "display": "NVIDIA RTX 4060 Ti 8GB (Ada sm_89, 32MB L2)",
        "l2_llc_mib": 32.0,
        "spec_bw_gbps": 288.0,
        "tdp_watts": 160.0,
        "measured_loaded_watts": 80.1,
        "msrp_usd": 399.0,
        "street_usd": 379.0,
    },
    "RTX5090": {
        "display": "NVIDIA RTX 5090 32GB (Blackwell sm_120, 96MB L2)",
        "l2_llc_mib": 96.0,
        "spec_bw_gbps": 1792.0,
        "tdp_watts": 575.0,
        "measured_loaded_watts": 281.6,
        "msrp_usd": 1999.0,
        "street_usd": 2499.0,
    },
    "RTX4070TISUPER": {
        "display": "NVIDIA RTX 4070 Ti SUPER (Ada sm_89, 48MB L2)",
        "l2_llc_mib": 48.0,
        "spec_bw_gbps": 672.0,
        "tdp_watts": 285.0,
        "measured_loaded_watts": 285.0,
        "msrp_usd": 799.0,
        "street_usd": 849.0,
    },
    "RTX4070TiSUPER": {
        "display": "NVIDIA RTX 4070 Ti SUPER (Ada sm_89, 48MB L2)",
        "l2_llc_mib": 48.0,
        "spec_bw_gbps": 672.0,
        "tdp_watts": 285.0,
        "measured_loaded_watts": 285.0,
        "msrp_usd": 799.0,
        "street_usd": 849.0,
    },
    "RTX4080": {
        "display": "NVIDIA RTX 4080 (Ada sm_89, 64MB L2)",
        "l2_llc_mib": 64.0,
        "spec_bw_gbps": 716.8,
        "tdp_watts": 320.0,
        "measured_loaded_watts": 320.0,
        "msrp_usd": 1199.0,
        "street_usd": 999.0,
    },
    "RTX4080SUPER": {
        "display": "NVIDIA RTX 4080 SUPER (Ada sm_89, 64MB L2)",
        "l2_llc_mib": 64.0,
        "spec_bw_gbps": 736.3,
        "tdp_watts": 320.0,
        "measured_loaded_watts": 320.0,
        "msrp_usd": 999.0,
        "street_usd": 999.0,
    },
    "RTX4090": {
        "display": "NVIDIA RTX 4090 24GB (Ada sm_89, 72MB L2)",
        "l2_llc_mib": 72.0,
        "spec_bw_gbps": 1008.0,
        "tdp_watts": 450.0,
        "measured_loaded_watts": 141.51,
        "msrp_usd": 1599.0,
        "street_usd": 1799.0,
    },
    "RTX5090_WIN_CU132": {
        "display": "NVIDIA RTX 5090 32GB (Win11 cu132, 96MB L2)",
        "l2_llc_mib": 96.0,
        "spec_bw_gbps": 1792.0,
        "tdp_watts": 575.0,
        "measured_loaded_watts": 250.38,
        "msrp_usd": 1999.0,
        "street_usd": 2499.0,
    },
    "RTX5070": {
        "display": "NVIDIA RTX 5070 (Blackwell sm_120, 32MB L2)",
        "l2_llc_mib": 32.0,
        "spec_bw_gbps": 672.0,
        "tdp_watts": 250.0,
        "measured_loaded_watts": 250.0,
        "msrp_usd": 549.0,
        "street_usd": 599.0,
    },
    "RTX5070TI": {
        "display": "NVIDIA RTX 5070 Ti (Blackwell sm_120, 48MB L2)",
        "l2_llc_mib": 48.0,
        "spec_bw_gbps": 896.0,
        "tdp_watts": 300.0,
        "measured_loaded_watts": 300.0,
        "msrp_usd": 749.0,
        "street_usd": 849.0,
    },
    "RTX5070Ti": {
        "display": "NVIDIA RTX 5070 Ti (Blackwell sm_120, 48MB L2)",
        "l2_llc_mib": 48.0,
        "spec_bw_gbps": 896.0,
        "tdp_watts": 300.0,
        "measured_loaded_watts": 300.0,
        "msrp_usd": 749.0,
        "street_usd": 849.0,
    },
    "RTX5080": {
        "display": "NVIDIA RTX 5080 (Blackwell sm_120, 64MB L2)",
        "l2_llc_mib": 64.0,
        "spec_bw_gbps": 960.0,
        "tdp_watts": 360.0,
        "measured_loaded_watts": 360.0,
        "msrp_usd": 999.0,
        "street_usd": 1149.0,
    },
}


def ref_half_volume_mib(D: int) -> float:
    return (D * D * (D // 2 + 1) * 8) / (1024.0 * 1024.0)


def normalize_result(doc: dict, filename: str) -> dict | None:
    """Accept harness reports and the Radeon 780M per-suite results list."""
    if "gpu_tag" in doc and "benchmarks" in doc:
        return doc
    if pathlib.Path(filename).name == "benchmark_results_Radeon780M_gfx1103.json" and isinstance(doc.get("results"), list):
        benchmarks = {}
        for entry in doc["results"]:
            D = int(entry["D"])
            benchmark = benchmarks.setdefault(f"D_{D}", {"D": D, "implementations": {}})
            benchmark["implementations"][entry["suite"]] = entry
        return {**doc, "gpu_tag": "Radeon780M_gfx1103", "environment": doc.get("environment", {}), "benchmarks": benchmarks}
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate multi-GPU benchmark_results_*.json & friend .zip bundles.")
    ap.add_argument("--inputs", nargs="*", default=[], help="Paths to benchmark_results_*.json")
    ap.add_argument("--friend-zips", nargs="*", default=[], help="Paths to friend-returned .zip archives")
    ap.add_argument("--out-json", default="multi_gpu_matrix_summary.json")
    ap.add_argument("--out-md", default="MULTI_GPU_MATRIX.md")
    args = ap.parse_args()

    bench_dir = pathlib.Path(__file__).resolve().parents[1]
    default_res_dir = bench_dir / "results"
    paths = [pathlib.Path(p) for p in args.inputs] if args.inputs else sorted(default_res_dir.glob("benchmark_results_*.json"))
    docs: dict[str, dict] = {}
    live_watts_override: dict[str, float] = {}

    for p in paths:
        if p.exists():
            d = normalize_result(json.loads(p.read_text(encoding="utf-8")), p.name)
            if d is not None:
                docs[d["gpu_tag"]] = d

    # Ingest any friend-returned .zip archives (from --friend-zips or benchmarks/friend_returns/*.zip)
    default_returns_dir = bench_dir / "friend_returns"
    zip_paths = [pathlib.Path(z) for z in args.friend_zips] if args.friend_zips else (sorted(default_returns_dir.glob("*.zip")) if default_returns_dir.exists() else [])
    for zp in zip_paths:
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp, "r") as zf:
            for name in zf.namelist():
                if name.startswith("benchmark_results_") and name.endswith(".json"):
                    d = normalize_result(json.loads(zf.read(name).decode("utf-8")), name)
                    if d is not None:
                        docs[d["gpu_tag"]] = d
                elif name.startswith("gpu_live_telemetry_") and name.endswith(".json"):
                    td = json.loads(zf.read(name).decode("utf-8"))
                    mw = td.get("summary", {}).get("mean_loaded_power_watts")
                    if mw is not None and float(mw) > 5.0:
                        live_watts_override[td["gpu_tag"]] = float(mw)

    # Also ingest standalone gpu_live_telemetry_*.json files in benchmarks/friend_returns/ and benchmarks/hw_telemetry/
    for tdir in (default_returns_dir, bench_dir / "hw_telemetry"):
        if tdir.exists():
            for tp in sorted(tdir.glob("gpu_live_telemetry_*.json")):
                td = json.loads(tp.read_text(encoding="utf-8"))
                mw = td.get("summary", {}).get("mean_loaded_power_watts")
                if mw is not None and float(mw) > 5.0:
                    live_watts_override[td["gpu_tag"]] = float(mw)

    t4_doc = docs.get("T4")
    summary_rows = []
    for tag, doc in docs.items():
        meta = dict(GPU_CATALOG.get(tag) or GPU_CATALOG.get(tag.upper()) or {
            "display": doc["environment"].get("gpu_name", tag),
            "l2_llc_mib": 0.0,
            "spec_bw_gbps": doc["environment"].get("measured_dram_peak_gbps", 1.0),
            "tdp_watts": 250.0,
            "measured_loaded_watts": 250.0,
            "msrp_usd": 1000.0,
            "street_usd": 1000.0,
        })
        if tag in live_watts_override:
            meta["measured_loaded_watts"] = live_watts_override[tag]

        dram_bw = float(doc["environment"].get("measured_dram_peak_gbps") or meta["spec_bw_gbps"])
        watts = float(meta["measured_loaded_watts"])
        msrp = float(meta["msrp_usd"])
        street = float(meta["street_usd"])

        for bkey, bval in sorted(doc["benchmarks"].items(), key=lambda kv: kv[1]["D"]):
            D = int(bval["D"])
            vol_mib = ref_half_volume_mib(D)
            for impl_name, impl in bval["implementations"].items():
                e_ms = float(impl["estep"]["avg_ms"])
                m_ms = float(impl["mstep"]["avg_ms"])
                e_tp = float(impl["estep"]["pose_particles_per_sec"])
                m_tp = float(impl["mstep"]["slices_per_sec"])
                row = {
                    "gpu_tag": tag,
                    "gpu_display": meta["display"],
                    "measured_watts": round(watts, 1),
                    "D": D,
                    "half_volume_mib": round(vol_mib, 3),
                    "fits_onchip_cache": vol_mib <= meta["l2_llc_mib"],
                    "implementation": impl_name,
                    "estep_ms": round(e_ms, 3),
                    "mstep_ms": round(m_ms, 3),
                    "estep_mpose_part_s": round(e_tp / 1e6, 3),
                    "mstep_kslices_s": round(m_tp / 1e3, 3),
                    "estep_pct_dram_peak": round(float(impl["estep"].get("effective_trilinear_io_pct_dram_peak", 0.0)), 2),
                    "estep_mpose_per_watt": round((e_tp / 1e6) / watts, 4),
                    "mstep_kslices_per_watt": round((m_tp / 1e3) / watts, 4),
                    "estep_mpose_per_1k_msrp": round((e_tp / 1e6) / (msrp / 1000.0), 3),
                    "estep_mpose_per_1k_street": round((e_tp / 1e6) / (street / 1000.0), 3),
                    "fsc_0143_nyq": round(float(impl["fsc_vs_gt"]["fsc_0143_nyquist_frac"]), 4),
                    "pose_acc": round(float(impl["pose_accuracy"]["exact_match_rate"]), 4),
                }
                if t4_doc and bkey in t4_doc["benchmarks"]:
                    t4_impls = t4_doc["benchmarks"][bkey]["implementations"]
                    t4_ref = t4_impls.get(impl_name) or t4_impls.get("triton_v2")
                    if t4_ref:
                        t4_dram = float(t4_doc["environment"].get("measured_dram_peak_gbps") or 320.0)
                        bw_ratio = dram_bw / max(t4_dram, 1e-6)
                        e_sp = float(t4_ref["estep"]["avg_ms"]) / max(e_ms, 1e-9)
                        m_sp = float(t4_ref["mstep"]["avg_ms"]) / max(m_ms, 1e-9)
                        row["estep_speedup_vs_t4"] = round(e_sp, 3)
                        row["mstep_speedup_vs_t4"] = round(m_sp, 3)
                        row["estep_bw_normalized_speedup_vs_t4"] = round(e_sp / bw_ratio, 3)
                        row["mstep_bw_normalized_speedup_vs_t4"] = round(m_sp / bw_ratio, 3)
                summary_rows.append(row)

    out_doc = {"gpu_tags": list(docs.keys()), "rows": summary_rows}
    pathlib.Path(args.out_json).write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    md_lines = [
        "# Multi-GPU Cross-Vendor Benchmark Summary",
        "",
        "| GPU | Watts | D | Vol (MiB) | In-LLC | Backend | E-step (ms) | M-step (ms) | E (MPose/s) | M (kSlices/s) | E/Watt | E/$1k MSRP | vs T4 (E / M) |",
        "|---|---:|---:|---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        sp = (
            f"{r['estep_speedup_vs_t4']:.2f}x / {r['mstep_speedup_vs_t4']:.2f}x"
            if "estep_speedup_vs_t4" in r
            else "—"
        )
        md_lines.append(
            f"| {r['gpu_tag']} | {r['measured_watts']:.0f}W | {r['D']} | {r['half_volume_mib']:.2f} | {'Yes' if r['fits_onchip_cache'] else 'No'} | "
            f"`{r['implementation']}` | {r['estep_ms']:.3f} | {r['mstep_ms']:.3f} | {r['estep_mpose_part_s']:.2f} | "
            f"{r['mstep_kslices_s']:.2f} | {r['estep_mpose_per_watt']:.3f} | {r['estep_mpose_per_1k_msrp']:.2f} | {sp} |"
        )
    pathlib.Path(args.out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Summary] Aggregated {len(docs)} GPU result files ({len(summary_rows)} rows) -> {args.out_json}, {args.out_md}")


if __name__ == "__main__":
    main()

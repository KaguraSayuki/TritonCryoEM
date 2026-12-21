"""Aggregate K=3 CryoAgentBench-8 evaluation JSONs with CS-standard statistics.

Computes per-model and pooled metrics across K=3 independent replicate trials:
  - pass@1 (mean +/- SD across K=3 trials), pass@3 (>=1/3), pass^3 (3/3 consistency)
  - Completion tokens (mean +/- SD), reasoning/CoT tokens (mean +/- SD), wall-clock (mean +/- SD)
  - Estimated API cost in USD at 6.70 CNY/USD strictly from logged tokens x official pricing
  - Exact two-sided McNemar test on paired task outcomes (bare_no_kit vs with_agent_kit)
  - v1 vs v2 prompt/interface refinement comparison
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import statistics
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "benchmarks" / "results" / "agent_eval_v023"
FX_CNY_PER_USD = 6.70

MODEL_SPECS_V2 = [
    ("DeepSeek V4.1 Flash", "DS-F", [f"eval_cryoagentbench8_deepseek_flash_v2_t{i}.json" for i in (1, 2, 3)]),
    ("DeepSeek V4 Pro", "DS-P", [f"eval_cryoagentbench8_deepseek_v4_pro_v2_t{i}.json" for i in (1, 2, 3)]),
    ("GLM-5.3 Flash", "GLM-F", [f"eval_cryoagentbench8_glm53_flash_v2_t{i}.json" for i in (1, 2, 3)]),
    ("GLM-5.3 Flagship", "GLM-P", [f"eval_cryoagentbench8_glm53_flagship_v2_t{i}.json" for i in (1, 2, 3)]),
]

MODEL_SPECS_V1 = [
    ("DeepSeek V4.1 Flash", [
        "eval_cryoagentbench8_deepseek_flash_costonly.json",
        "eval_cryoagentbench8_deepseek_flash_t2.json",
        "eval_cryoagentbench8_deepseek_flash_t3.json",
    ]),
    ("DeepSeek V4 Pro", [
        "eval_cryoagentbench8_deepseek_v4_pro_costonly.json",
        "eval_cryoagentbench8_deepseek_v4_pro_t2.json",
    ]),
    ("GLM-5.3 Flash", [
        "eval_cryoagentbench8_glm53_flash.json",
        "eval_cryoagentbench8_glm53_flash_t2.json",
        "eval_cryoagentbench8_glm53_flash_t3.json",
    ]),
    ("GLM-5.3 Flagship", [
        "eval_cryoagentbench8_glm53_flagship.json",
        "eval_cryoagentbench8_glm53_flagship_t2.json",
        "eval_cryoagentbench8_glm53_flagship_t3.json",
    ]),
]


def _exact_mcnemar_two_sided(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (n01, n10)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return m, s


def _extract_trial(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    pr = obj["pricing_assumptions_per_1M"]
    out: dict[str, Any] = {"file": path.name, "pricing_cny_per_1m": pr}
    for cond in ("bare_no_kit", "with_agent_kit"):
        c = obj["conditions"][cond]
        runs = c["runs"]
        cny = (
            c["prompt_cache_miss_tokens"] * pr["input_miss_per_m"]
            + c["prompt_cache_hit_tokens"] * pr["input_hit_per_m"]
            + c["completion_tokens"] * pr["output_per_m"]
        ) / 1e6
        reas = sum(int(r["usage"].get("reasoning_tokens", 0)) for r in runs)
        out[cond] = {
            "passed": int(c["passed"]),
            "total": int(c["total"]),
            "pass_pct": 100.0 * c["passed"] / c["total"],
            "budget_caps": int(c.get("budget_exceeded_count", 0)),
            "comp_tok": int(c["completion_tokens"]),
            "reas_tok": reas,
            "vis_tok": max(0, int(c["completion_tokens"]) - reas),
            "miss_tok": int(c["prompt_cache_miss_tokens"]),
            "hit_tok": int(c["prompt_cache_hit_tokens"]),
            "total_tok": int(c["total_tokens"]),
            "cny": cny,
            "usd": cny / FX_CNY_PER_USD,
            "wall_s": float(c["total_wall_s"]),
            "task_pass": [bool(r["passed"]) for r in runs],
            "task_turns": [int(r["turns"]) for r in runs],
            "task_len_trunc": [
                (not bool(r["passed"])) and ("length" in (r.get("finish_reasons") or [])) and int(r["turns"]) <= 2
                for r in runs
            ],
            "task_used_prim": [bool(r.get("used_triton_cryoem_autograd", False)) for r in runs],
        }
    return out


def summarize_v2() -> dict[str, Any]:
    # Generic credential-pattern verification across all archived JSON files
    all_jsons = sorted(RES_DIR.glob("*.json"))
    secret_re = re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|[0-9a-f]{32}\.[A-Za-z0-9]{12,})")
    leaks = [f.name for f in all_jsons if secret_re.search(f.read_text(encoding="utf-8"))]
    assert not leaks, f"SECRET LEAK DETECTED IN: {leaks}"

    models_out: list[dict[str, Any]] = []
    pooled_bare_pass = 0
    pooled_kit_pass = 0
    pooled_bare_op = 0
    pooled_kit_op = 0
    pooled_n01 = 0
    pooled_n10 = 0
    pooled_bare_usd_trials: list[float] = [0.0, 0.0, 0.0]
    pooled_kit_usd_trials: list[float] = [0.0, 0.0, 0.0]
    pooled_bare_comp_trials: list[float] = [0.0, 0.0, 0.0]
    pooled_kit_comp_trials: list[float] = [0.0, 0.0, 0.0]
    pooled_bare_reas_trials: list[float] = [0.0, 0.0, 0.0]
    pooled_kit_reas_trials: list[float] = [0.0, 0.0, 0.0]
    pooled_bare_wall_trials: list[float] = [0.0, 0.0, 0.0]
    pooled_kit_wall_trials: list[float] = [0.0, 0.0, 0.0]
    op_indices = (0, 1, 2, 4, 5)  # T1, T2, T3, T5, T6

    for name, short, files in MODEL_SPECS_V2:
        trials = [_extract_trial(RES_DIR / fn) for fn in files]
        rec: dict[str, Any] = {"name": name, "short": short, "k_trials": len(trials)}
        n01 = 0
        n10 = 0
        for t_idx, tr in enumerate(trials):
            for ti in range(8):
                bp = tr["bare_no_kit"]["task_pass"][ti]
                kp = tr["with_agent_kit"]["task_pass"][ti]
                if (not bp) and kp:
                    n01 += 1
                elif bp and (not kp):
                    n10 += 1
            pooled_bare_usd_trials[t_idx] += tr["bare_no_kit"]["usd"]
            pooled_kit_usd_trials[t_idx] += tr["with_agent_kit"]["usd"]
            pooled_bare_comp_trials[t_idx] += tr["bare_no_kit"]["comp_tok"]
            pooled_kit_comp_trials[t_idx] += tr["with_agent_kit"]["comp_tok"]
            pooled_bare_reas_trials[t_idx] += tr["bare_no_kit"]["reas_tok"]
            pooled_kit_reas_trials[t_idx] += tr["with_agent_kit"]["reas_tok"]
            pooled_bare_wall_trials[t_idx] += tr["bare_no_kit"]["wall_s"]
            pooled_kit_wall_trials[t_idx] += tr["with_agent_kit"]["wall_s"]
        pooled_n01 += n01
        pooled_n10 += n10

        for cond in ("bare_no_kit", "with_agent_kit"):
            cs = [tr[cond] for tr in trials]
            p_m, p_s = _mean_sd([c["pass_pct"] for c in cs])
            cnt_m, cnt_s = _mean_sd([float(c["passed"]) for c in cs])
            comp_m, comp_s = _mean_sd([float(c["comp_tok"]) for c in cs])
            reas_m, reas_s = _mean_sd([float(c["reas_tok"]) for c in cs])
            vis_m, vis_s = _mean_sd([float(c["vis_tok"]) for c in cs])
            usd_m, usd_s = _mean_sd([c["usd"] for c in cs])
            cny_m, cny_s = _mean_sd([c["cny"] for c in cs])
            wall_m, wall_s = _mean_sd([c["wall_s"] for c in cs])
            per_task_passes = [sum(1 for c in cs if c["task_pass"][ti]) for ti in range(8)]
            per_task_len = [sum(1 for c in cs if c["task_len_trunc"][ti]) for ti in range(8)]
            pass_at_3 = sum(1 for x in per_task_passes if x >= 1)
            pass_pow_3 = sum(1 for x in per_task_passes if x == len(cs))
            op_passes = sum(per_task_passes[i] for i in op_indices)
            if cond == "bare_no_kit":
                pooled_bare_pass += sum(c["passed"] for c in cs)
                pooled_bare_op += op_passes
            else:
                pooled_kit_pass += sum(c["passed"] for c in cs)
                pooled_kit_op += op_passes
            rec[cond] = {
                "trial_passed": [c["passed"] for c in cs],
                "passed_mean": round(cnt_m, 2),
                "passed_sd": round(cnt_s, 2),
                "pass1_pct_mean": round(p_m, 1),
                "pass1_pct_sd": round(p_s, 1),
                "pass_at_3": pass_at_3,
                "pass_at_3_pct": round(100.0 * pass_at_3 / 8.0, 1),
                "pass_pow_3": pass_pow_3,
                "pass_pow_3_pct": round(100.0 * pass_pow_3 / 8.0, 1),
                "op5_passed": op_passes,
                "op5_total": 5 * len(cs),
                "per_task_passes": per_task_passes,
                "per_task_len_trunc": per_task_len,
                "comp_tok_mean": round(comp_m, 1),
                "comp_tok_sd": round(comp_s, 1),
                "reas_tok_mean": round(reas_m, 1),
                "reas_tok_sd": round(reas_s, 1),
                "vis_tok_mean": round(vis_m, 1),
                "vis_tok_sd": round(vis_s, 1),
                "reas_share_pct": round(100.0 * reas_m / max(comp_m, 1.0), 1),
                "usd_mean": round(usd_m, 4),
                "usd_sd": round(usd_s, 4),
                "cny_mean": round(cny_m, 4),
                "cny_sd": round(cny_s, 4),
                "wall_s_mean": round(wall_m, 1),
                "wall_s_sd": round(wall_s, 1),
                "budget_caps_total": sum(c["budget_caps"] for c in cs),
            }
        rec["mcnemar"] = {
            "n01_kit_only": n01,
            "n10_bare_only": n10,
            "p_two_sided": _exact_mcnemar_two_sided(n01, n10),
        }
        models_out.append(rec)

    # v1 baseline summary for ablation comparison
    v1_summary: list[dict[str, Any]] = []
    for name, files in MODEL_SPECS_V1:
        ts = [_extract_trial(RES_DIR / fn) for fn in files]
        bm, bs = _mean_sd([t["bare_no_kit"]["pass_pct"] for t in ts])
        km, ks = _mean_sd([t["with_agent_kit"]["pass_pct"] for t in ts])
        t4_k = sum(1 for t in ts if t["with_agent_kit"]["task_pass"][3])
        t7_k = sum(1 for t in ts if t["with_agent_kit"]["task_pass"][6])
        v1_summary.append({
            "name": name,
            "k_trials": len(ts),
            "bare_pct_mean": round(bm, 1),
            "bare_pct_sd": round(bs, 1),
            "kit_pct_mean": round(km, 1),
            "kit_pct_sd": round(ks, 1),
            "kit_trial_passed": [t["with_agent_kit"]["passed"] for t in ts],
            "kit_t4_passes": t4_k,
            "kit_t7_passes": t7_k,
        })

    # Pooled summary across all 4 models x 3 trials (96 paired task runs/side)
    bare_trial_pcts = [
        100.0 * sum(m["bare_no_kit"]["trial_passed"][ti] for m in models_out) / 32.0
        for ti in range(3)
    ]
    kit_trial_pcts = [
        100.0 * sum(m["with_agent_kit"]["trial_passed"][ti] for m in models_out) / 32.0
        for ti in range(3)
    ]
    bp_m, bp_s = _mean_sd(bare_trial_pcts)
    kp_m, kp_s = _mean_sd(kit_trial_pcts)
    bu_m, bu_s = _mean_sd(pooled_bare_usd_trials)
    ku_m, ku_s = _mean_sd(pooled_kit_usd_trials)
    bc_m, bc_s = _mean_sd(pooled_bare_comp_trials)
    kc_m, kc_s = _mean_sd(pooled_kit_comp_trials)
    br_m, br_s = _mean_sd(pooled_bare_reas_trials)
    kr_m, kr_s = _mean_sd(pooled_kit_reas_trials)
    bw_m, bw_s = _mean_sd(pooled_bare_wall_trials)
    kw_m, kw_s = _mean_sd(pooled_kit_wall_trials)

    pooled = {
        "total_task_runs_per_side": 96,
        "bare_passed_total": pooled_bare_pass,
        "kit_passed_total": pooled_kit_pass,
        "bare_pass1_pct_mean": round(bp_m, 1),
        "bare_pass1_pct_sd": round(bp_s, 1),
        "kit_pass1_pct_mean": round(kp_m, 1),
        "kit_pass1_pct_sd": round(kp_s, 1),
        "bare_op5_passed": pooled_bare_op,
        "kit_op5_passed": pooled_kit_op,
        "op5_total": 60,
        "bare_comp_tok_mean": round(bc_m, 1),
        "bare_comp_tok_sd": round(bc_s, 1),
        "kit_comp_tok_mean": round(kc_m, 1),
        "kit_comp_tok_sd": round(kc_s, 1),
        "bare_reas_tok_mean": round(br_m, 1),
        "bare_reas_tok_sd": round(br_s, 1),
        "kit_reas_tok_mean": round(kr_m, 1),
        "kit_reas_tok_sd": round(kr_s, 1),
        "bare_usd_mean": round(bu_m, 4),
        "bare_usd_sd": round(bu_s, 4),
        "kit_usd_mean": round(ku_m, 4),
        "kit_usd_sd": round(ku_s, 4),
        "usd_reduction_pct": round(100.0 * (1.0 - ku_m / bu_m), 1),
        "comp_reduction_ratio": round(bc_m / kc_m, 2),
        "reas_reduction_ratio": round(br_m / kr_m, 2),
        "bare_wall_s_mean": round(bw_m, 1),
        "bare_wall_s_sd": round(bw_s, 1),
        "kit_wall_s_mean": round(kw_m, 1),
        "kit_wall_s_sd": round(kw_s, 1),
        "wall_speedup_ratio": round(bw_m / kw_m, 2),
        "mcnemar": {
            "n01_kit_only": pooled_n01,
            "n10_bare_only": pooled_n10,
            "p_two_sided": _exact_mcnemar_two_sided(pooled_n01, pooled_n10),
        },
    }

    report = {
        "benchmark": "CryoAgentBench-8",
        "kit_version": "v0.2.3-v2",
        "k_trials": 3,
        "fx_cny_per_usd": FX_CNY_PER_USD,
        "secret_leaks_checked": len(all_jsons),
        "models": models_out,
        "pooled": pooled,
        "v1_ablation": v1_summary,
    }
    out_path = RES_DIR / "summary_k3_v2.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    rep = summarize_v2()
    print(f"Verified {rep['secret_leaks_checked']} JSON files (0 secret leaks). Saved summary_k3_v2.json.\n")
    print("=== v2 K=3 MODEL SUMMARY (USD @ 6.70 CNY/USD) ===")
    for m in rep["models"]:
        b, k, mc = m["bare_no_kit"], m["with_agent_kit"], m["mcnemar"]
        print(
            f"{m['name']:20s} | Bare: {b['pass1_pct_mean']:4.1f}+/-{b['pass1_pct_sd']:4.1f}% "
            f"(pass@3={b['pass_at_3']}/8, pass^3={b['pass_pow_3']}/8) "
            f"comp={b['comp_tok_mean']/1e3:4.1f}+/-{b['comp_tok_sd']/1e3:3.1f}k (CoT {b['reas_share_pct']:4.1f}%) "
            f"${b['usd_mean']:.4f}+/-{b['usd_sd']:.4f} {b['wall_s_mean']:5.0f}s"
        )
        print(
            f"{'':20s} | Kit : {k['pass1_pct_mean']:4.1f}+/-{k['pass1_pct_sd']:4.1f}% "
            f"(pass@3={k['pass_at_3']}/8, pass^3={k['pass_pow_3']}/8) "
            f"comp={k['comp_tok_mean']/1e3:4.1f}+/-{k['comp_tok_sd']/1e3:3.1f}k (CoT {k['reas_share_pct']:4.1f}%) "
            f"${k['usd_mean']:.4f}+/-{k['usd_sd']:.4f} {k['wall_s_mean']:5.0f}s "
            f"| McNemar n01={mc['n01_kit_only']} n10={mc['n10_bare_only']} p={mc['p_two_sided']:.2e}"
        )
        print(f"{'':20s} | Per-task Bare={b['per_task_passes']} | Kit={k['per_task_passes']}")
    p = rep["pooled"]
    print("\n=== POOLED (4 models x K=3 = 96 paired runs/side) ===")
    print(
        f"Pass@1: {p['bare_passed_total']}/96 ({p['bare_pass1_pct_mean']}+/-{p['bare_pass1_pct_sd']}%) -> "
        f"{p['kit_passed_total']}/96 ({p['kit_pass1_pct_mean']}+/-{p['kit_pass1_pct_sd']}%) "
        f"[{p['kit_passed_total']/p['bare_passed_total']:.2f}x] | McNemar n01={p['mcnemar']['n01_kit_only']}, "
        f"n10={p['mcnemar']['n10_bare_only']}, p={p['mcnemar']['p_two_sided']:.2e}"
    )
    print(
        f"Operational 5 tasks (T1/2/3/5/6): {p['bare_op5_passed']}/60 ({100*p['bare_op5_passed']/60:.1f}%) -> "
        f"{p['kit_op5_passed']}/60 ({100*p['kit_op5_passed']/60:.1f}%)"
    )
    print(
        f"Comp tokens (sum 4 models): {p['bare_comp_tok_mean']:.0f}+/-{p['bare_comp_tok_sd']:.0f} -> "
        f"{p['kit_comp_tok_mean']:.0f}+/-{p['kit_comp_tok_sd']:.0f} ({p['comp_reduction_ratio']}x fewer); "
        f"CoT: {p['bare_reas_tok_mean']:.0f} -> {p['kit_reas_tok_mean']:.0f} ({p['reas_reduction_ratio']}x fewer)"
    )
    print(
        f"USD cost (sum 4 models): ${p['bare_usd_mean']:.4f}+/-{p['bare_usd_sd']:.4f} -> "
        f"${p['kit_usd_mean']:.4f}+/-{p['kit_usd_sd']:.4f} (-{p['usd_reduction_pct']}%)"
    )
    print(
        f"Wall time (sum 4 models): {p['bare_wall_s_mean']:.0f}+/-{p['bare_wall_s_sd']:.0f}s -> "
        f"{p['kit_wall_s_mean']:.0f}+/-{p['kit_wall_s_sd']:.0f}s ({p['wall_speedup_ratio']}x faster)"
    )
    print("\n=== v1 -> v2 ABLATION ===")
    for v1, v2 in zip(rep["v1_ablation"], rep["models"]):
        k2 = v2["with_agent_kit"]
        print(
            f"{v1['name']:20s}: v1 (K={v1['k_trials']}) kit={v1['kit_pct_mean']:4.1f}+/-{v1['kit_pct_sd']:4.1f}% "
            f"(T4={v1['kit_t4_passes']}/{v1['k_trials']}, T7={v1['kit_t7_passes']}/{v1['k_trials']}) -> "
            f"v2 (K=3) kit={k2['pass1_pct_mean']:4.1f}+/-{k2['pass1_pct_sd']:4.1f}% "
            f"(T4={k2['per_task_passes'][3]}/3, T7={k2['per_task_passes'][6]}/3)"
        )


if __name__ == "__main__":
    main()

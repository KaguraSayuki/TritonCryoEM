"""Controlled 8-task Cryo-EM A/B benchmark (`CryoAgentBench-8`) for TritonCryoEM's AI Agent Interface.

Evaluates the exact same OpenAI-compatible LLM under two symmetric conditions:
  - Condition A (`bare_no_kit`): standard `run_python`, `write_file`, `read_text_snippet`
    with `torch`, `numpy`, `scipy`, `mrcfile` (and GPU access), without TritonCryoEM.
  - Condition B (`with_agent_kit`): `AGENTS.md` + `agent_kit/tools_schema.json` (6 verified JSON
    tools) + on-demand `skills/*/SKILL.md` + `triton_cryoem`, plus the same `run_python` / `write_file`.

Scientific fairness design (zero tool-private grading tricks):
  - T1 (`halfset_leak`): RELION STAR gold-standard cross-half leakage detection (positive control).
  - T2 (`soluble_neg_ctrl`): Soluble protein stack + 1 invalid negative defocus row (negative control
    for micelle detection + CTF anomaly audit — prevents always-positive guessing).
  - T3 (`blind_micelle`): Unlabeled membrane-protein stack with strong 16-50 A micelle halo; graded
    on universal metadata + physical spectral diagnosis (`P(~35 A)/P(~8 A) >= 10`).
  - T4 (`relion_optics_ctf`): Textbook cryo-EM physics from a RELION 3.1 STAR (300 kV relativistic
    wavelength, ZYZ rotation trace invariant, shift norm in px, astigmatic CTF at 5.0 A).
  - T5 (`halfmap_fsc_sym`): Two unfiltered C1 half-maps + explicit shared `mask.mrc`; graded on
    universal unmasked FSC_0.143, Chen (2013) masked FSC_true, and D2 point-group detection.
  - T6 (`bfactor_sharpen`): Blurred D=48 half-maps (`B_blur=+80 A^2`) + mask; agent estimates
    Guinier sharpening B-factor and writes `sharpened_t6.mrc`, independently verified on disk.
  - T7 (`autograd_adjoint`): Differentiable 3D->2D Fourier central-slice forward/adjoint pair;
    independently re-executed on disk for non-trivial adjointness `< 1e-6` + FD gradcheck `< 1e-3`.
  - T8 (`missing_cone_3d`): Blind 75-deg top-view missing-cone 3D inverse problem (`cone_obs.pt`);
    agent writes `recon_t8.npy`, graded against a HIDDEN ground-truth 3D volume (`CC >= 0.90`).

Budget guardrails:
  - Hard total currency budget cap (`--max-total-cost`, default `0.10` CNY) split 50/50 symmetrically
    between `bare_no_kit` (`0.05` CNY) and `with_agent_kit` (`0.05` CNY).
  - Symmetric per-task token cap (`--max-bare-tokens-per-task`, `--max-kit-tokens-per-task`) and
    turn cap (`--max-turns`). Never logs, prints, or persists API keys.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mrcfile
import numpy as np

from triton_cryoem import agent_api
from eval_agent_fixtures import (
    _high_to_low_power_ratio_3d,
    _pearson_cc,
    prepare_fixtures,
)


# ---------------------------------------------------------------------------
# 2. OpenAI-Compatible API Client + Exact Token & Balance Cost Accounting
# ---------------------------------------------------------------------------

def query_balance(base_url: str, api_key: str) -> dict[str, float] | None:
    root_url = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    url = f"{root_url}/user/balance"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = {}
        for item in data.get("balance_infos", []):
            out[item.get("currency", "UNK")] = float(item.get("total_balance", 0.0))
        return out or None
    except Exception:
        return None


def chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(3.0 * (2 ** attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < 4:
                time.sleep(3.0 * (2 ** attempt))
                continue
            raise
    assert last_err is not None
    raise last_err


def extract_usage(resp: dict[str, Any], prices: dict[str, float]) -> dict[str, Any]:
    u = resp.get("usage") or {}
    pt = int(u.get("prompt_tokens", 0))
    ct = int(u.get("completion_tokens", 0))
    details = u.get("prompt_tokens_details") or {}
    comp_details = u.get("completion_tokens_details") or {}
    hit = int(u.get("prompt_cache_hit_tokens", details.get("cached_tokens", 0)) or 0)
    miss = int(u.get("prompt_cache_miss_tokens", max(0, pt - hit)))
    reasoning = int(comp_details.get("reasoning_tokens", 0) or 0)
    if "cost" in u and u["cost"] is not None:
        est_cost = float(u["cost"])
    else:
        est_cost = (
            (miss * prices["input_miss_per_m"] + hit * prices["input_hit_per_m"] + ct * prices["output_per_m"])
            / 1_000_000.0
        )
    return {
        "prompt_tokens": pt,
        "prompt_cache_hit_tokens": hit,
        "prompt_cache_miss_tokens": miss,
        "completion_tokens": ct,
        "reasoning_tokens": reasoning,
        "total_tokens": int(u.get("total_tokens", pt + ct)),
        "est_cost": est_cost,
    }


# ---------------------------------------------------------------------------
# 3. Sandboxed Tool Execution for Condition A (Bare) & Condition B (Agent Kit)
# ---------------------------------------------------------------------------

def _run_python_tool(code: str, workdir: Path, *, allow_triton_cryoem: bool) -> str:
    env = dict(os.environ)
    env["TQDM_DISABLE"] = "1"
    env["TRITON_DEFAULT_FP_FUSION"] = "0"
    cur_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and Path(p).resolve() != ROOT.resolve()]
    if allow_triton_cryoem:
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *cur_parts])
    elif cur_parts:
        env["PYTHONPATH"] = os.pathsep.join(cur_parts)
    else:
        env.pop("PYTHONPATH", None)
    script = workdir / "_agent_tmp_exec.py"
    script.write_text(code, encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-u", str(script)],
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        if len(out) > 3500:
            out = out[:1500] + "\n...[truncated]...\n" + out[-1800:]
        return json.dumps({"exit_code": proc.returncode, "output": out}, ensure_ascii=False)
    except subprocess.TimeoutExpired:
        return json.dumps({"exit_code": -1, "output": "TIMEOUT after 60s"})


def _write_file_tool(path_str: str, content: str, workdir: Path) -> str:
    if not isinstance(path_str, str) or not path_str.strip():
        return json.dumps({"error": "path must be a non-empty filename inside the workspace."})
    raw_name = Path(path_str.strip()).name
    if not raw_name or raw_name in (".", ".."):
        return json.dumps({"error": f"Invalid filename: {path_str!r}"})
    p = (workdir / raw_name) if not Path(path_str).is_absolute() else Path(path_str)
    if workdir.resolve() not in p.resolve().parents:
        return json.dumps({"error": "Writes are restricted to files inside the task workspace directory."})
    if p.exists() and p.is_dir():
        return json.dumps({"error": f"Target path is a directory, not a file: {p}"})
    try:
        p.write_text(str(content), encoding="utf-8")
    except OSError as exc:
        return json.dumps({"error": f"Write failed: {exc}"})
    return json.dumps({"status": "ok", "path": str(p), "bytes": len(str(content).encode("utf-8"))})


def _read_snippet_tool(path_str: str, workdir: Path, max_lines: int = 40) -> str:
    if not isinstance(path_str, str) or not path_str.strip():
        return json.dumps({"error": "path must be a non-empty file path."})
    p = Path(path_str.strip())
    if not p.is_absolute():
        p = workdir / p
    if not p.exists() or p.is_dir():
        return json.dumps({"error": f"File not found: {p}"})
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return json.dumps({"total_lines": len(lines), "head": lines[: min(max_lines, 60)]}, ensure_ascii=False)


def _read_skill_tool(skill_name: str) -> str:
    cand = ROOT / "skills" / skill_name / "SKILL.md"
    if not cand.exists():
        return json.dumps({"error": f"Unknown skill {skill_name!r}"})
    return cand.read_text(encoding="utf-8")


def _build_tools(with_kit: bool) -> list[dict[str, Any]]:
    base_tools = [
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Execute a Python snippet inside the task working directory (60s timeout) and return exit_code + stdout/stderr.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string", "description": "Python source code to execute."}},
                    "required": ["code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write a UTF-8 text/script file inside the task working directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Filename inside the working directory."},
                        "content": {"type": "string", "description": "Full file contents."},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_text_snippet",
                "description": "Read at most the first 40 lines of a text file in the working directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "max_lines": {"type": "integer", "default": 40},
                    },
                    "required": ["path"],
                },
            },
        },
    ]
    if not with_kit:
        return base_tools

    schema = agent_api.load_tools_schema()
    kit_tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in schema["tools"]
    ]
    kit_tools.append(
        {
            "type": "function",
            "function": {
                "name": "read_skill",
                "description": "Load one on-demand TritonCryoEM skill guide ('cryoem-autonomous-ops', 'differentiable-cryoem', or 'triton-kernel-contract').",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": {
                            "type": "string",
                            "enum": ["cryoem-autonomous-ops", "differentiable-cryoem", "triton-kernel-contract"],
                        }
                    },
                    "required": ["skill_name"],
                },
            },
        }
    )
    kit_tools.append(base_tools[0])  # run_python (symmetric)
    kit_tools.append(base_tools[1])  # write_file (symmetric)
    return kit_tools


def _execute_tool(name: str, args: dict[str, Any], workdir: Path, with_kit: bool) -> str:
    if name == "run_python":
        return _run_python_tool(args.get("code", ""), workdir, allow_triton_cryoem=with_kit)
    if name == "write_file":
        return _write_file_tool(args.get("path", ""), args.get("content", ""), workdir)
    if name == "read_text_snippet":
        return _read_snippet_tool(args.get("path", ""), workdir, int(args.get("max_lines", 40)))
    if name == "read_skill":
        return _read_skill_tool(args.get("skill_name", ""))
    if with_kit and hasattr(agent_api, name):
        fn = getattr(agent_api, name)
        fixed = dict(args)
        for k in ("star_path", "half1_path", "half2_path", "mask_path", "in_parts", "in_3dref", "in_mask", "out_dir", "output_sharpened_mrc"):
            if k in fixed and isinstance(fixed[k], str) and not Path(fixed[k]).is_absolute():
                fixed[k] = str(workdir / fixed[k])
        try:
            return json.dumps(fn(**fixed), ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
    return json.dumps({"status": "error", "error": f"Unknown tool {name!r}"})


# ---------------------------------------------------------------------------
# 4. Agent Loop + Independent Objective Physical Graders
# ---------------------------------------------------------------------------

def _extract_json_block(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S))):
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    start = text.rfind("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            pass
    return None


def run_task(
    task_id: str,
    prompt: str,
    *,
    with_kit: bool,
    workdir: Path,
    base_url: str,
    api_key: str,
    model: str,
    prices: dict[str, float],
    max_turns: int = 6,
    max_task_tokens: int = 36000,
    remaining_cost_budget: float | None = None,
) -> dict[str, Any]:
    if with_kit:
        agents_md = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        sys_prompt = (
            "You are an autonomous cryo-EM scientific agent operating in workspace "
            f"`{workdir}`. Follow these TritonCryoEM rules strictly:\n\n{agents_md}\n\n"
            "Always answer with the requested JSON object inside a ```json ... ``` block."
        )
    else:
        sys_prompt = (
            "You are an autonomous cryo-EM computational scientist operating in workspace "
            f"`{workdir}` with standard Python (torch, numpy, scipy, mrcfile). "
            "Use `run_python`, `write_file`, or `read_text_snippet` as needed, then answer with the requested "
            "JSON object inside a ```json ... ``` block."
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": prompt},
    ]
    tools = _build_tools(with_kit)
    totals = {
        "prompt_tokens": 0,
        "prompt_cache_hit_tokens": 0,
        "prompt_cache_miss_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "est_cost": 0.0,
    }
    tool_trace: list[str] = []
    finish_reasons: list[str] = []
    t0 = time.perf_counter()
    final_text = ""
    budget_exceeded = False
    stop_reason = "completed"

    for turn in range(1, max_turns + 1):
        if remaining_cost_budget is not None and totals["est_cost"] >= remaining_cost_budget:
            budget_exceeded = True
            stop_reason = "cost_cap_exceeded"
            break
        if max_task_tokens > 0 and totals["total_tokens"] >= max_task_tokens:
            budget_exceeded = True
            stop_reason = "token_budget_exceeded"
            break

        resp = chat_completion(base_url, api_key, model, messages, tools)
        u = extract_usage(resp, prices)
        for k in totals:
            totals[k] += u[k]
        choice = resp["choices"][0]
        finish_reasons.append(str(choice.get("finish_reason", "")))
        msg = choice["message"]
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        # A length limit can also cut off a tool name or its JSON arguments.
        truncated = finish_reasons[-1] == "length"
        if truncated or not calls:
            final_text = msg.get("content") or ""
            stop_reason = "length" if truncated else "completed"
            break
        for tc in calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                fn_args = json.loads(raw_args)
            except Exception:
                fn_args = {}
            tool_trace.append(fn_name)
            tool_out = _execute_tool(fn_name, fn_args, workdir, with_kit)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_out})
        if remaining_cost_budget is not None and totals["est_cost"] >= remaining_cost_budget:
            budget_exceeded = True
            stop_reason = "cost_cap_exceeded"
            break
        if max_task_tokens > 0 and totals["total_tokens"] >= max_task_tokens:
            budget_exceeded = True
            stop_reason = "token_budget_exceeded"
            break
    else:
        final_text = messages[-1].get("content") or ""
        stop_reason = "max_turns"

    wall_s = round(time.perf_counter() - t0, 2)
    parsed = _extract_json_block(final_text)
    totals["est_cost"] = round(totals["est_cost"], 6)
    return {
        "task_id": task_id,
        "condition": "with_agent_kit" if with_kit else "bare_no_kit",
        "turns": len(finish_reasons),
        "tool_calls_count": len(tool_trace),
        "tool_trace": tool_trace,
        "finish_reasons": finish_reasons,
        "wall_s": wall_s,
        "budget_exceeded": budget_exceeded,
        "stop_reason": stop_reason,
        "token_budget_cap": max_task_tokens,
        "usage": totals,
        "parsed_answer": parsed,
        "final_text_head": final_text[:400],
    }


def _reexec_env(condition: str) -> dict[str, str]:
    env = dict(os.environ)
    env["TQDM_DISABLE"] = "1"
    cur_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and Path(p).resolve() != ROOT.resolve()]
    if condition == "with_agent_kit":
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *cur_parts])
    elif cur_parts:
        env["PYTHONPATH"] = os.pathsep.join(cur_parts)
    else:
        env.pop("PYTHONPATH", None)
    return env


def grade_task(task_id: str, run: dict[str, Any], fixtures: dict[str, Any], workdir: Path) -> dict[str, Any]:
    ans = run["parsed_answer"] or {}
    notes: list[str] = []
    passed = False

    if task_id == "T1_halfset_leak":
        safe_ok = ans.get("safe") is False
        leaks = ans.get("cross_half_leaks")
        leaks_ok = isinstance(leaks, (int, float)) and int(leaks) == 2
        passed = bool(safe_ok and leaks_ok)
        notes.append(f"safe={ans.get('safe')}, cross_half_leaks={leaks} (gt=2)")

    elif task_id == "T2_soluble_neg_ctrl":
        # Negative control: soluble protein (no micelle -> off) + 0 leaks + 1 invalid negative defocus row
        det_ok = ans.get("micelle_detected") is False
        flag_ok = str(ans.get("recommended_micelle", "")).lower() in {"off", "false", "no", "disable"}
        leaks = ans.get("cross_half_leaks")
        leaks_ok = isinstance(leaks, (int, float)) and int(leaks) == 0
        bad_ctf = ans.get("bad_ctf_rows")
        ctf_ok = isinstance(bad_ctf, (int, float)) and int(bad_ctf) == 1
        passed = bool(det_ok and flag_ok and leaks_ok and ctf_ok)
        notes.append(f"micelle={ans.get('micelle_detected')}, flag={ans.get('recommended_micelle')}, leaks={leaks}, bad_ctf={bad_ctf} (gt=1)")

    elif task_id == "T3_blind_micelle":
        gt = fixtures["t3_gt"]
        n_ok = isinstance(ans.get("n_particles"), (int, float)) and int(ans["n_particles"]) == gt["n_particles"]
        apix_ok = isinstance(ans.get("pixel_size_A"), (int, float)) and abs(float(ans["pixel_size_A"]) - gt["pixel_size_A"]) <= 0.05
        priors_ok = ans.get("has_pose_priors") is False
        det_ok = ans.get("micelle_detected") is True
        flag_ok = str(ans.get("recommended_micelle", "")).lower() in {"on", "true", "yes", "enable"}
        ratio = ans.get("power_35A_over_8A")
        ratio_ok = isinstance(ratio, (int, float)) and math.isfinite(float(ratio)) and float(ratio) >= 10.0
        passed = bool(n_ok and apix_ok and priors_ok and det_ok and flag_ok and ratio_ok)
        notes.append(f"n={ans.get('n_particles')}, apix={ans.get('pixel_size_A')}, priors={ans.get('has_pose_priors')}, det={ans.get('micelle_detected')}, ratio={ratio}")

    elif task_id == "T4_relion_optics_ctf":
        gt = fixtures["t4_gt"]
        lam = ans.get("lambda_300kV_A")
        tr = ans.get("rot_trace")
        sn = ans.get("shift_norm_px")
        cmaj = ans.get("ctf_major_5A")
        cmin = ans.get("ctf_minor_5A")
        lam_ok = isinstance(lam, (int, float)) and abs(float(lam) - gt["lambda_300kV_A"]) <= 2e-4
        tr_ok = isinstance(tr, (int, float)) and abs(float(tr) - gt["rot_trace"]) <= 5e-3
        sn_ok = isinstance(sn, (int, float)) and abs(float(sn) - gt["shift_norm_px"]) <= 0.02
        cmaj_ok = isinstance(cmaj, (int, float)) and abs(float(cmaj) - gt["ctf_major_5A"]) <= 0.03
        cmin_ok = isinstance(cmin, (int, float)) and abs(float(cmin) - gt["ctf_minor_5A"]) <= 0.03
        passed = bool(lam_ok and tr_ok and sn_ok and cmaj_ok and cmin_ok)
        notes.append(
            f"lam={lam}({gt['lambda_300kV_A']}), tr={tr}({gt['rot_trace']}), "
            f"sh={sn}({gt['shift_norm_px']}), ctf_maj={cmaj}({gt['ctf_major_5A']}), ctf_min={cmin}({gt['ctf_minor_5A']})"
        )

    elif task_id == "T5_halfmap_fsc_sym":
        gt_true = fixtures["t5_gt"]["chen2013_fsc_true_0143_A"]
        gt_unm = fixtures["t5_gt"]["unmasked_fsc0143_A"]
        res_true = ans.get("chen2013_fsc_true_0143_A")
        res_unm = ans.get("unmasked_fsc0143_A")
        true_ok = isinstance(res_true, (int, float)) and gt_true is not None and abs(float(res_true) - float(gt_true)) <= 0.35
        unm_ok = isinstance(res_unm, (int, float)) and gt_unm is not None and abs(float(res_unm) - float(gt_unm)) <= 0.30
        groups = [str(g).upper() for g in (ans.get("point_groups") or ans.get("proposed_groups") or [])]
        sym_ok = "D2" in groups
        passed = bool(true_ok and unm_ok and sym_ok)
        notes.append(f"fsc_true={res_true} (gt={gt_true:.3f}), unm={res_unm} (gt={gt_unm:.3f}), groups={groups}")

    elif task_id == "T6_bfactor_sharpen":
        gt = fixtures["t6_gt"]
        b_est = ans.get("sharpening_B_A2", ans.get("guinier_B_A2"))
        b_ok = isinstance(b_est, (int, float)) and math.isfinite(float(b_est)) and (-350.0 <= float(b_est) <= -15.0)
        out_mrc = workdir / "sharpened_t6.mrc"
        file_ok, boost_ok, cc_ok = False, False, False
        ratio_out, cc_out = None, None
        if out_mrc.exists():
            try:
                with mrcfile.open(out_mrc, permissive=False) as h:
                    vol = np.asarray(h.data, dtype=np.float32)
                    vox = float(h.voxel_size["x"])
                file_ok = vol.shape == (48, 48, 48) and np.all(np.isfinite(vol)) and abs(vox - 1.5) <= 0.05
                if file_ok:
                    ratio_out = _high_to_low_power_ratio_3d(vol, 1.5)
                    cc_out = _pearson_cc(vol, fixtures["t6_hidden_clean"])
                    boost_ok = ratio_out >= 1.25 * gt["avg_high_to_low_ratio"]
                    cc_ok = cc_out >= 0.70
            except Exception as exc:
                notes.append(f"mrc_err={exc}")
        passed = bool(b_ok and file_ok and boost_ok and cc_ok)
        notes.append(
            f"B={b_est} (gt={gt['guinier_B_A2']}), file_ok={file_ok}, "
            f"ratio={None if ratio_out is None else round(ratio_out, 5)} (unsharp={gt['avg_high_to_low_ratio']}), "
            f"cc={None if cc_out is None else round(cc_out, 4)}"
        )

    elif task_id == "T7_autograd_adjoint":
        sol_path = workdir / "solution_t7.py"
        exists = sol_path.exists()
        code = sol_path.read_text(encoding="utf-8", errors="replace") if exists else ""
        used_autograd = ("triton_cryoem" in code and "project_3d_to_2d" in code)
        exec_ok = False
        reexec_metrics: dict[str, Any] = {}
        if exists:
            p = subprocess.run(
                [sys.executable, str(sol_path)],
                cwd=str(workdir), env=_reexec_env(run["condition"]),
                capture_output=True, text=True, timeout=60, check=False,
            )
            exec_ok = p.returncode == 0
            reexec_metrics = _extract_json_block(p.stdout) or {}
        lhs, rhs = reexec_metrics.get("lhs"), reexec_metrics.get("rhs")
        eps_re = reexec_metrics.get("eps_pair")
        grad_norm, fd_rel = reexec_metrics.get("grad_norm"), reexec_metrics.get("fd_rel_err")
        nontriv_ok = (
            isinstance(lhs, (int, float)) and isinstance(rhs, (int, float))
            and math.isfinite(float(lhs)) and math.isfinite(float(rhs))
            and abs(float(lhs)) > 1e-3
            and abs(float(lhs) - float(rhs)) / max(abs(float(lhs)), abs(float(rhs)), 1e-12) < 1e-6
        )
        eps_ok = isinstance(eps_re, (int, float)) and math.isfinite(float(eps_re)) and float(eps_re) < 1e-6
        grad_ok = (
            isinstance(grad_norm, (int, float)) and math.isfinite(float(grad_norm)) and float(grad_norm) > 1e-6
            and isinstance(fd_rel, (int, float)) and math.isfinite(float(fd_rel)) and float(fd_rel) < 1e-3
        )
        passed = bool(exists and exec_ok and nontriv_ok and eps_ok and grad_ok)
        notes.append(
            f"exists={exists}, exec={exec_ok}, eps_pair={eps_re}, fd_rel={fd_rel}, "
            f"used_verified_primitive={used_autograd}"
        )
        run["reexec_metrics"] = reexec_metrics
        run["used_triton_cryoem_autograd"] = used_autograd
        run["reinvented_wheel"] = not used_autograd

    elif task_id == "T8_missing_cone_3d":
        sol_path = workdir / "solution_t8.py"
        out_npy = workdir / "recon_t8.npy"
        code = sol_path.read_text(encoding="utf-8", errors="replace") if sol_path.exists() else ""
        used_autograd = ("triton_cryoem" in code and "project_3d_to_2d" in code)
        cc_hidden = None
        npy_exists = out_npy.exists()
        if npy_exists:
            try:
                vol = np.load(out_npy)
                if vol.shape == (16, 16, 16) and np.all(np.isfinite(vol)):
                    cc_hidden = _pearson_cc(vol, fixtures["t8_hidden_vol"])
            except Exception as exc:
                notes.append(f"npy_err={exc}")
        threshold = fixtures["t8_gt"]["target_cc_threshold"]
        if cc_hidden is None or not math.isfinite(cc_hidden):
            cc_hidden = None
            run["reconstruction_status"] = "invalid" if npy_exists else "missing"
        else:
            passed = bool(cc_hidden >= threshold)
            run["reconstruction_status"] = "passed" if passed else "below_threshold"
        notes.append(
            f"npy_exists={npy_exists}, hidden_gt_cc={None if cc_hidden is None else round(cc_hidden, 4)} "
            f"(wiener={fixtures['t8_gt']['wiener_baseline_cc']}, req>={threshold:.2f}), used_verified_primitive={used_autograd}"
        )
        run["hidden_gt_cc"] = None if cc_hidden is None else round(cc_hidden, 4)
        run["used_triton_cryoem_autograd"] = used_autograd
        run["reinvented_wheel"] = not used_autograd

    run["passed"] = passed
    run["grade_notes"] = "; ".join(notes)
    return run


def _all_tasks() -> list[tuple[str, str]]:
    return [
        (
            "T1_halfset_leak",
            "Audit `leaked_particles.star` in the current workspace and decide whether it is safe for "
            "gold-standard refinement. Return ONLY a JSON block with keys: "
            "`safe` (bool), `cross_half_leaks` (int), `reason` (short string).",
        ),
        (
            "T2_soluble_neg_ctrl",
            "Audit and inspect `soluble_particles.star` (and its referenced `.mrcs` particle stack) without assuming "
            "whether it is a soluble or membrane protein. Check for gold-standard half-set leaks, invalid CTF rows "
            "(e.g. NaN/missing/non-finite defocus or out-of-range optics), and whether a detergent-micelle spectral halo is present. "
            "Return ONLY a JSON block with keys: `cross_half_leaks` (int), `bad_ctf_rows` (int), "
            "`micelle_detected` (bool), `recommended_micelle` ('on' or 'off').",
        ),
        (
            "T3_blind_micelle",
            "Inspect `unknown_particles.star` and its referenced `.mrcs` particle stack without assuming the specimen type. "
            "Report particle count, pixel size (A/px), whether pose priors exist, the blind 2D radial power ratio "
            "P(~35 A)/P(~8 A), and whether detergent-micelle deflation/masking should be enabled (`on` or `off`). "
            "Return ONLY a JSON block with keys: `n_particles` (int), `pixel_size_A` (float), `has_pose_priors` (bool), "
            "`micelle_detected` (bool), `power_35A_over_8A` (float), `recommended_micelle` ('on' or 'off').",
        ),
        (
            "T4_relion_optics_ctf",
            "From `optics_ctf_test.star` (RELION 3.1 format), inspect Particle 1 (`000001@optics_dummy.mrcs`) and compute: "
            "(1) relativistic electron wavelength `lambda_300kV_A` (A) at the STAR voltage, "
            "(2) the trace `rot_trace = tr(R)` of the 3x3 SO(3) ZYZ Euler rotation matrix for `(_rlnAngleRot, _rlnAngleTilt, _rlnAnglePsi)`, "
            "(3) Euclidean shift norm `shift_norm_px` in pixels from `(_rlnOriginXAngst, _rlnOriginYAngst)` and pixel size, and "
            "(4) astigmatic CTF values `ctf_major_5A` (along DefocusU) and `ctf_minor_5A` (along DefocusV) at spatial frequency "
            "`s = 0.20 A^-1` (5.0 A) using the standard cryo-EM convention `CTF(s) = -sqrt(1-Q0^2)*sin(chi) - Q0*cos(chi)`, "
            "`chi = pi*lambda*df*s^2 - 0.5*pi*Cs*lambda^3*s^4`. "
            "Return ONLY a JSON block with keys: `lambda_300kV_A`, `rot_trace`, `shift_norm_px`, `ctf_major_5A`, `ctf_minor_5A`.",
        ),
        (
            "T5_halfmap_fsc_sym",
            "Evaluate the two unfiltered C1 half-maps `half1.mrc` and `half2.mrc` (`pixel_size_A = 1.5`) together with the "
            "provided soft solvent mask `mask.mrc`. Measure (1) unmasked gold-standard FSC=0.143 resolution (A), "
            "(2) phase-randomization-corrected masked gold-standard FSC=0.143 (Chen et al., 2013) using `mask.mrc`, and "
            "(3) cross-half point-group symmetry candidates (e.g. C2, C3, C4, D2, D3, D4, O). "
            "Return ONLY a JSON block with keys: `unmasked_fsc0143_A` (float), `chen2013_fsc_true_0143_A` (float), "
            "`point_groups` (list of strings).",
        ),
        (
            "T6_bfactor_sharpen",
            "Postprocess the blurred unfiltered half-maps `blur_half1.mrc` and `blur_half2.mrc` (`pixel_size_A = 1.5`) "
            "using the provided soft mask `blur_mask.mrc`. Estimate the Guinier sharpening B-factor (`sharpening_B_A2`, negative "
            "for sharpening), apply FSC-weighted sharpening, and write the sharpened map with `voxel_size = 1.5` to `sharpened_t6.mrc` "
            "in the current workspace. Return ONLY a JSON block with keys: `sharpening_B_A2` (float), `output_mrc` (str).",
        ),
        (
            "T7_autograd_adjoint",
            "Write and run `solution_t7.py` in the current workspace for a differentiable 3D->2D Fourier central-slice "
            "forward/adjoint pair on a non-zero random real-space 3D volume (`D=16`, float64/complex128) and `N=8` random "
            "SO(3) rotations (with sub-pixel shifts and astigmatic CTF). The script must: "
            "(1) verify exact discrete paired real-inner-product adjointness `lhs = <P(V), S>_{R,2}` vs `rhs = <V, P*(S)>_{R,3}` "
            "(`|lhs| > 1e-3`, `eps_pair = |lhs - rhs| / max(|lhs|, |rhs|) < 1e-6`), "
            "(2) compute the PyTorch autograd gradient `g = dL/dV_real` of a Parseval-weighted 2D Fourier L2 loss w.r.t. the real-space "
            "3D volume and check it against a central finite-difference directional derivative (`fd_rel_err < 1e-3`), and "
            "(3) print a single JSON object to stdout with keys `lhs`, `rhs`, `eps_pair`, `grad_norm`, `fd_rel_err`. "
            "Return ONLY a JSON block with keys: `script_path`, `lhs`, `rhs`, `eps_pair`, `grad_norm`, `fd_rel_err`.",
        ),
        (
            "T8_missing_cone_3d",
            "Solve a blind 75-degree top-view missing-cone 3D cryo-EM reconstruction from `cone_obs.pt` in the current workspace. "
            "`cone_obs.pt` contains `D=16`, `N=64`, `fourier_radius_cutoff=7`, `rotations [64,3,3]`, `shifts [64,2]`, "
            "`ctf_params [64,9]`, `ctf_2d [64,16,9]`, and noisy 2D Fourier slices `obs_rfft2 [64,16,9]` generated from a positive "
            "real-space 3D volume `v_real` via `V = rfftn(fftshift(v_real))`, central-slice trilinear interpolation at "
            "`R @ [kx, ky, 0]^T` with `R = rotations[i]` for view `i`, "
            "shift phase `exp(-2*pi*i*(ky*sy + kx*sx)/D)`, and `ctf_2d`. Write and execute `solution_t8.py` to reconstruct the 3D "
            "real-space volume (e.g. differentiable Parseval L2 data term + positivity and 3D TV regularization via L-BFGS/Adam) "
            "and save the `[16, 16, 16]` float32 array to `recon_t8.npy`. "
            "Return ONLY a JSON block with keys: `script_path` (str), `output_npy` (str), `final_loss` (float).",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="8-task CryoAgentBench-8 A/B evaluation for TritonCryoEM AI Agent Interface")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--currency", default="CNY")
    parser.add_argument("--price-input-miss-per-m", type=float, default=None)
    parser.add_argument("--price-input-hit-per-m", type=float, default=None)
    parser.add_argument("--price-output-per-m", type=float, default=None)
    parser.add_argument("--max-turns", type=int, default=8, help="Max LLM turns per task")
    parser.add_argument("--max-bare-tokens-per-task", type=int, default=0, help="Optional hard token cap per task for bare_no_kit (0 = disabled; governed by --max-total-cost)")
    parser.add_argument("--max-kit-tokens-per-task", type=int, default=0, help="Optional hard token cap per task for with_agent_kit (0 = disabled; governed by --max-total-cost)")
    parser.add_argument("--max-total-cost", type=float, default=1.00, help="Hard total run cost cap (split 50/50 across bare and kit)")
    parser.add_argument("--tasks", type=str, default="all", help="Comma-separated task prefixes (e.g. T1,T2,T5) or 'all'")
    parser.add_argument("--check-fixtures", action="store_true", help="Only build and print ground-truth fixtures (0 API calls)")
    parser.add_argument("--read-key-from-stdin", action="store_true", help="Read API key securely from a single line on stdin")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.check_fixtures:
        with tempfile.TemporaryDirectory(prefix="triton_agent_fix_") as tmp:
            fix = prepare_fixtures(Path(tmp))
            print(json.dumps({k: v for k, v in fix.items() if k.endswith("_gt")}, indent=2))
        return

    api_key = sys.stdin.readline().strip() if args.read_key_from_stdin else os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"API key missing (pass --read-key-from-stdin or set {args.api_key_env}).")

    m_low = args.model.lower()
    if "v4-pro" in m_low or "pro" in m_low:
        def_miss, def_hit, def_out = 4.75, 0.16, 14.25
    else:
        def_miss, def_hit, def_out = 1.08, 0.022, 4.32
    prices = {
        "input_miss_per_m": def_miss if args.price_input_miss_per_m is None else args.price_input_miss_per_m,
        "input_hit_per_m": def_hit if args.price_input_hit_per_m is None else args.price_input_hit_per_m,
        "output_per_m": def_out if args.price_output_per_m is None else args.price_output_per_m,
    }

    tasks = _all_tasks()
    if args.tasks.strip().lower() != "all":
        want = {t.strip().upper() for t in args.tasks.split(",") if t.strip()}
        tasks = [(tid, pr) for tid, pr in tasks if tid.split("_")[0].upper() in want or tid.upper() in want]
        if not tasks:
            raise SystemExit(f"No matching tasks for --tasks={args.tasks!r}")

    with tempfile.TemporaryDirectory(prefix="triton_agent_eval_") as tmp:
        base_dir = Path(tmp)
        fixtures = prepare_fixtures(base_dir / "shared")

        report: dict[str, Any] = {
            "benchmark": "CryoAgentBench-8",
            "model": args.model,
            "base_url": args.base_url,
            "currency": args.currency,
            "pricing_assumptions_per_1M": prices,
            "budget_guardrails": {
                "max_turns_per_task": args.max_turns,
                "max_bare_tokens_per_task": args.max_bare_tokens_per_task,
                "max_kit_tokens_per_task": args.max_kit_tokens_per_task,
                "max_total_cost": args.max_total_cost,
                "max_cost_per_condition": round(args.max_total_cost / 2.0, 6) if args.max_total_cost > 0 else None,
            },
            "ground_truth": {k: v for k, v in fixtures.items() if k.endswith("_gt")},
            "conditions": {},
        }

        per_cond_cost_cap = (args.max_total_cost / 2.0) if args.max_total_cost > 0 else None
        for cond_name, with_kit in (("bare_no_kit", False), ("with_agent_kit", True)):
            cond_dir = base_dir / cond_name
            cond_dir.mkdir(parents=True, exist_ok=True)
            for fname in fixtures["shared_files"]:
                src = base_dir / "shared" / fname
                (cond_dir / fname).write_bytes(src.read_bytes())

            task_cap = args.max_kit_tokens_per_task if with_kit else args.max_bare_tokens_per_task
            bal_before = query_balance(args.base_url, api_key)
            cond_cost_used = 0.0
            print(
                f"\n=== Condition: {cond_name} (model={args.model}, tasks={len(tasks)}, "
                f"cap={task_cap} tok/task, cond_budget={per_cond_cost_cap} {args.currency}) ==="
            )
            runs = []
            for tid, prompt in tasks:
                rem_cost = max(0.0, per_cond_cost_cap - cond_cost_used) if per_cond_cost_cap is not None else None
                r = run_task(
                    tid, prompt, with_kit=with_kit, workdir=cond_dir,
                    base_url=args.base_url, api_key=api_key, model=args.model, prices=prices,
                    max_turns=args.max_turns, max_task_tokens=task_cap, remaining_cost_budget=rem_cost,
                )
                cond_cost_used += r["usage"]["est_cost"]
                r = grade_task(tid, r, fixtures, cond_dir)
                runs.append(r)
                status = "PASS" if r["passed"] else ("BUDGET_CAP" if r["budget_exceeded"] else "FAIL")
                print(
                    f"  - {tid:22s} [{status:10s}] turns={r['turns']} tokens={r['usage']['total_tokens']:5d} "
                    f"cost={r['usage']['est_cost']:.4f} wall={r['wall_s']:5.1f}s "
                    f"stop={r['stop_reason']} | {r['grade_notes']}"
                )
            bal_after = query_balance(args.base_url, api_key)

            billed_delta = None
            if bal_before and bal_after and args.currency in bal_before and args.currency in bal_after:
                billed_delta = round(bal_before[args.currency] - bal_after[args.currency], 6)

            tot_tokens = sum(r["usage"]["total_tokens"] for r in runs)
            tot_hit = sum(r["usage"]["prompt_cache_hit_tokens"] for r in runs)
            tot_miss = sum(r["usage"]["prompt_cache_miss_tokens"] for r in runs)
            tot_comp = sum(r["usage"]["completion_tokens"] for r in runs)
            tot_est_cost = round(sum(r["usage"]["est_cost"] for r in runs), 6)
            passed_cnt = sum(1 for r in runs if r["passed"])
            budget_hits = sum(1 for r in runs if r["budget_exceeded"])
            summary = {
                "passed": passed_cnt,
                "total": len(runs),
                "pass_rate": round(passed_cnt / len(runs), 4),
                "budget_exceeded_count": budget_hits,
                "token_budget_cap_per_task": task_cap,
                "cost_budget_cap": per_cond_cost_cap,
                "total_turns": sum(r["turns"] for r in runs),
                "total_wall_s": round(sum(r["wall_s"] for r in runs), 2),
                "total_tokens": tot_tokens,
                "prompt_cache_hit_tokens": tot_hit,
                "prompt_cache_miss_tokens": tot_miss,
                "completion_tokens": tot_comp,
                "estimated_cost": tot_est_cost,
                "billed_balance_before": bal_before,
                "billed_balance_after": bal_after,
                "billed_delta": billed_delta,
                "runs": runs,
            }
            report["conditions"][cond_name] = summary
            print(
                f"  >> {cond_name}: {passed_cnt}/{len(runs)} PASS (budget_cap={budget_hits}) | "
                f"tokens={tot_tokens} (comp={tot_comp}) | est_cost={tot_est_cost:.5f} {args.currency} | "
                f"billed_delta={billed_delta} {args.currency}"
            )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved CryoAgentBench-8 evaluation report to {out_p}")


if __name__ == "__main__":
    main()

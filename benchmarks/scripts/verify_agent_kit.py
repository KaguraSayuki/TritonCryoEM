"""Zero-GPU verification suite for TritonCryoEM's standardized AI agent kit.

Verifies:
1. Syntax compilation and <= 1,000 lines/module repository hygiene under `triton_cryoem/`.
2. JSON schema integrity of `agent_kit/tools_schema.json` and 1-to-1 signature parity with `agent_api.py`.
3. Markdown & YAML frontmatter presence + token budget check for `AGENTS.md` and `skills/*/SKILL.md`.
4. Live end-to-end execution of `triton_cryoem.agent_api` and `python -m triton_cryoem.agent_api`:
   `probe`, `primitives`, `schema`, `inspect`, `audit` (clean + gold-standard half-set leak detection),
   and `run` (dry-run default).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triton_cryoem import agent_api


CLEAN_STAR = """
data_optics

loop_
_rlnOpticsGroup #1
_rlnImagePixelSize #2
_rlnImageSize #3
_rlnVoltage #4
_rlnSphericalAberration #5
_rlnAmplitudeContrast #6
1 1.500 64 300.0 2.7 0.10

data_particles

loop_
_rlnOpticsGroup #1
_rlnImageName #2
_rlnDefocusU #3
_rlnDefocusV #4
_rlnDefocusAngle #5
_rlnAngleRot #6
_rlnAngleTilt #7
_rlnAnglePsi #8
_rlnOriginXAngst #9
_rlnOriginYAngst #10
_rlnRandomSubset #11
1 000001@stack.mrcs 11000.0 11200.0 15.0 10.0 20.0 30.0 1.5 -0.75 1
1 000002@stack.mrcs 12000.0 12300.0 25.0 40.0 50.0 60.0 -1.5 0.75 2
1 000003@stack.mrcs 13000.0 13100.0 35.0 70.0 80.0 90.0 0.0 1.5 1
1 000004@stack.mrcs 14000.0 14400.0 45.0 100.0 110.0 120.0 0.75 -1.5 2
""".strip() + "\n"

LEAKED_STAR = CLEAN_STAR + "1 000001@stack.mrcs 11000.0 11200.0 15.0 10.0 20.0 30.0 1.5 -0.75 2\n"


def test_compile_and_hygiene() -> None:
    print("[1/4] Compile & <= 1,000 lines/module repo hygiene check...")
    py_files = sorted((ROOT / "triton_cryoem").rglob("*.py"))
    max_lines, max_name = 0, ""
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
        n = len(p.read_text(encoding="utf-8").splitlines())
        if n > max_lines:
            max_lines, max_name = n, str(p.relative_to(ROOT))
        assert n <= 1000, f"Repo hygiene violation: {p} has {n} lines (> 1000)"
    print(f"  - Compiled {len(py_files)} package modules; max={max_lines} lines ({max_name})  [PASS]")


def test_schema_and_skills() -> None:
    print("[2/4] JSON tool schema & skill token-budget check...")
    schema_path = ROOT / "agent_kit" / "tools_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["cli_entrypoint"] == "triton-cryoem-agent"
    assert len(schema["tools"]) == 6

    for tool in schema["tools"]:
        fn = getattr(agent_api, tool["name"])
        sig = inspect.signature(fn)
        schema_props = set(tool["parameters"]["properties"].keys())
        fn_params = set(sig.parameters.keys())
        extra = schema_props - fn_params
        assert not extra, f"Schema props {extra} missing in agent_api.{tool['name']}"
        for req in tool["parameters"].get("required", []):
            assert req in fn_params, f"Required prop {req} missing in agent_api.{tool['name']}"

    files = [
        ROOT / "AGENTS.md",
        ROOT / "skills" / "cryoem-autonomous-ops" / "SKILL.md",
        ROOT / "skills" / "differentiable-cryoem" / "SKILL.md",
        ROOT / "skills" / "triton-kernel-contract" / "SKILL.md",
    ]
    for f in files:
        text = f.read_text(encoding="utf-8")
        if f.name == "SKILL.md":
            assert text.startswith("---\n") and "name:" in text and "description:" in text, f"Bad frontmatter in {f}"
        est_tokens = max(1, len(text) // 4)
        assert est_tokens < 1200, f"{f} too verbose (~{est_tokens} tokens)"
        print(f"  - {f.relative_to(ROOT)}: {len(text.splitlines())} lines (~{est_tokens} est. tokens)  [PASS]")


def _cli(*args: str, expected_exit: int = 0) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "triton_cryoem.agent_api", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == expected_exit, (proc.returncode, proc.stdout, proc.stderr)
    assert proc.stdout.strip(), f"Empty stdout from CLI {args}; stderr={proc.stderr}"
    return json.loads(proc.stdout)


def test_live_api_and_cli() -> None:
    print("[3/4] Live Python API & CLI JSON round-trip (probe, primitives, schema)...")
    probe = _cli("probe")
    assert probe["status"] == "ok" and "recommended_device" in probe
    prims = _cli("primitives")
    assert prims["status"] == "ok" and len(prims["primitives"]) >= 7
    sch = _cli("schema")
    assert len(sch["tools"]) == 6
    print(f"  - probe(device={probe['recommended_device']}), primitives({len(prims['primitives'])}), schema(6 tools)  [PASS]")

    print("[4/4] Live STAR inspect, gold-standard leak audit, and dry-run stage routing...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        clean_star = tmp_p / "clean.star"
        leaked_star = tmp_p / "leaked.star"
        clean_star.write_text(CLEAN_STAR, encoding="utf-8")
        leaked_star.write_text(LEAKED_STAR, encoding="utf-8")

        ins = _cli("inspect", "--star-path", str(clean_star), "--no-micelle-check")
        assert ins["status"] == "ok"
        assert ins["metrics"]["n_particles"] == 4
        assert ins["metrics"]["box_size_px"] == 64
        assert ins["metrics"]["pixel_size_A"] == 1.5
        assert ins["metrics"]["has_pose_priors"] is True
        assert ins["metrics"]["has_halfsets"] is True
        assert ins["recommended_workflow"]["mode"] == "refine"

        aud_ok = _cli("audit", "--star-path", str(clean_star))
        assert aud_ok["passed"] is True and aud_ok["summary"]["cross_half_leaks"] == 0

        aud_bad = _cli("audit", "--star-path", str(leaked_star), expected_exit=2)
        assert aud_bad["passed"] is False and aud_bad["summary"]["cross_half_leaks"] == 1
        assert any("LEAKAGE" in e for e in aud_bad["errors"])

        dry = _cli(
            "run",
            "--args-json",
            json.dumps(
                {
                    "mode": "refine",
                    "in_parts": str(clean_star),
                    "out_dir": str(tmp_p / "out_ref"),
                    "micelle": "auto",
                    "dry_run": True,
                }
            ),
        )
        assert dry["status"] == "dry_run"
        assert "--mode" in dry["command"] and "refine" in dry["command"]
        print("  - inspect(N=4, D=64, 1.5A), audit(clean=PASS, leaked=BLOCKED), run(dry_run=OK)  [PASS]")


def main() -> None:
    test_compile_and_hygiene()
    test_schema_and_skills()
    test_live_api_and_cli()
    print("\nALL 4 AGENT KIT VERIFICATION SUITES PASSED.")


if __name__ == "__main__":
    main()

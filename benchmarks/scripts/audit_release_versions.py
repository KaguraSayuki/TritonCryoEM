"""Automated release version-consistency and hygiene auditor for TritonCryoEM.

Treats `pyproject.toml` (`[project].version`) as the Single Source of Truth (SSOT)
and verifies that every mandatory package module, schema, README badge/header,
bridge guide, and benchmark kit references the exact same release version.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def read_ssot_version() -> str:
    text = _read("pyproject.toml")
    m = re.search(r'(?m)^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"\s*$', text)
    if not m:
        raise RuntimeError("Could not parse [project].version from pyproject.toml")
    return m.group(1)


def audit_release_versions() -> tuple[str, list[str], list[str]]:
    ver = read_ssot_version()
    failures: list[str] = []
    passed: list[str] = []

    def _expect_regex(rel: str, pattern: str, label: str) -> None:
        path = ROOT / rel
        if not path.exists():
            failures.append(f"[MISSING] {rel} ({label})")
            return
        text = path.read_text(encoding="utf-8")
        if re.search(pattern, text, re.MULTILINE):
            passed.append(f"{rel} ({label})")
        else:
            failures.append(f"[STALE]   {rel}: expected {label} matching {ver}")

    # Tier 1: Mandatory exact-match files (MUST update on every release bump)
    _expect_regex("CITATION.cff", rf"^version:\s*{re.escape(ver)}\s*$", "CITATION.cff version")
    _expect_regex("triton_cryoem/__init__.py", rf'^__version__\s*=\s*"{re.escape(ver)}"\s*$', "__init__.__version__")
    _expect_regex("triton_cryoem/kernels.py", rf'^__version__\s*=\s*"{re.escape(ver)}"\s*$', "kernels.__version__")
    _expect_regex("triton_cryoem/agent_api.py", rf'^__version__\s*=\s*"{re.escape(ver)}"\s*$', "agent_api.__version__")

    schema_rel = "agent_kit/tools_schema.json"
    schema_path = ROOT / schema_rel
    if not schema_path.exists():
        failures.append(f"[MISSING] {schema_rel}")
    else:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if schema.get("package_version") == ver:
            passed.append(f"{schema_rel} (package_version)")
        else:
            failures.append(f"[STALE]   {schema_rel}: package_version={schema.get('package_version')!r} != {ver!r}")

    _expect_regex("README.md", rf"^# TritonCryoEM \(`v{re.escape(ver)}`\)", "README.md H1 title")
    _expect_regex("README.md", rf"badge/version-{re.escape(ver)}-", "README.md version badge")
    _expect_regex("README_ZH.md", rf"^# TritonCryoEM \(`v{re.escape(ver)}`\)", "README_ZH.md H1 title")
    _expect_regex("README_ZH.md", rf"badge/version-{re.escape(ver)}-", "README_ZH.md version badge")
    _expect_regex("docs/README.md", rf"v{re.escape(ver)}", "docs/README.md active release section")
    _expect_regex("docs/RELION_BRIDGE.md", rf"v{re.escape(ver)}", "docs/RELION_BRIDGE.md active version")
    _expect_regex("docs/RELION_BRIDGE_ZH.md", rf"v{re.escape(ver)}", "docs/RELION_BRIDGE_ZH.md active version")
    _expect_regex(
        "friend_benchmark_kit/run_friend_benchmark.py",
        rf"v{re.escape(ver)}|__version__",
        "friend_benchmark_kit runner version",
    )
    _expect_regex(
        "friend_benchmark_kit/build_standalone_zip.py",
        rf"v{re.escape(ver)}",
        "friend_benchmark_kit zip builder version",
    )
    _expect_regex(
        "friend_benchmark_kit/README.md",
        rf"v{re.escape(ver)}",
        "friend_benchmark_kit README zip version",
    )

    # Repo hygiene check: every module under triton_cryoem/ <= 1,000 lines
    for py_path in sorted((ROOT / "triton_cryoem").rglob("*.py")):
        n_lines = len(py_path.read_text(encoding="utf-8").splitlines())
        if n_lines > 1000:
            failures.append(f"[HYGIENE] {py_path.relative_to(ROOT)} has {n_lines} lines (> 1,000)")

    return ver, passed, failures


def main() -> int:
    ver, passed, failures = audit_release_versions()
    print(f"TritonCryoEM Release Audit (SSOT pyproject.toml = v{ver})")
    print(f"  Passed checks : {len(passed)}")
    print(f"  Failed checks : {len(failures)}")
    for item in failures:
        print(f"  FAIL -> {item}")
    if failures:
        print("\nRELEASE AUDIT FAILED: update stale version files before tagging a release.")
        return 1
    print("\nRELEASE AUDIT PASSED: all mandatory versioned files and hygiene rules are in sync.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

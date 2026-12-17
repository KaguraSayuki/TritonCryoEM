"""Automated repository structure & hygiene gate for TritonCryoEM releases.

Prevents duplicate copies of canonical root files, stray archives (.zip / .tar.gz / .mrc),
non-ASCII tracked paths, uncategorized top-level directories, oversized Python monoliths,
and broken Markdown links.
"""

from __future__ import annotations

import hashlib
import pathlib
import posixpath
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

LOCKED_ROOT_SHA256 = {
    "cryo_bench_harness.py": "746AA49B5557EF12256AE3F6024CCF1AA3E92BF278699DA1B50929B1B5872162",
    "SPEC.md": "5F6AE2E81EE062DF4F41460E4EBF95DD0517C899934F7938EC83C1A3A3CDBCEE",
    "01_probe_roofline.py": "A855E008844EA96BD3DC21196A32C1C058DB02540E150CB58712C096F52B0EEF",
}

SINGLE_SOURCE_ROOT_FILES = {
    "cryo_bench_harness.py",
    "triton_cryoem_kernels.py",
    "SPEC.md",
    "01_probe_roofline.py",
    "HARDWARE_FACTS.md",
}

ALLOWED_TOP_LEVEL_DIRS = {
    ".github",
    "benchmarks",
    "docs",
    "figures",
    "friend_benchmark_kit",
    "paper",
    "tests",
    "triton_cryoem",
}

FORBIDDEN_EXTENSIONS = {
    ".zip", ".tar", ".gz", ".7z", ".mrc", ".mrcs", ".map", ".pse",
    ".log", ".pt", ".pth", ".npy", ".npz", ".pyc",
}

MAX_PYTHON_LINES = 1000


def _git_tracked_files() -> list[str]:
    res = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def test_locked_referee_sha256_intact() -> None:
    for rel, expected in LOCKED_ROOT_SHA256.items():
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing canonical root referee file: {rel}"
        digest = hashlib.sha256(p.read_bytes()).hexdigest().upper()
        assert digest == expected, f"SHA-256 lock violated for {rel}: {digest} != {expected}"


def test_no_duplicate_copies_of_canonical_root_files() -> None:
    tracked = _git_tracked_files()
    for rel in tracked:
        name = pathlib.PurePosixPath(rel).name
        if name in SINGLE_SOURCE_ROOT_FILES:
            assert rel == name, (
                f"Duplicate copy of canonical root file {name!r} committed at {rel!r}; "
                "reference the single root file instead."
            )


def test_clean_top_level_layout_and_no_binary_archives() -> None:
    tracked = _git_tracked_files()
    for rel in tracked:
        assert all(ord(ch) < 128 for ch in rel), f"Non-ASCII tracked path causes cross-platform Git quoting issues: {rel!r}"
        parts = pathlib.PurePosixPath(rel).parts
        name = parts[-1].lower()
        assert name not in {"agents.md", ".env"}, f"Local file tracked: {rel}"
        assert "verification_notes" not in name, f"Internal review notes tracked: {rel}"
        assert not name.startswith(("nvidia_smi_q_", "benchmark_log_")), f"Raw device log tracked: {rel}"
        assert rel not in {"hardware_probe.json", "HARDWARE_FACTS.md"}, f"Local probe output tracked: {rel}"
        if len(parts) > 1:
            assert parts[0] in ALLOWED_TOP_LEVEL_DIRS, f"Uncategorized top-level directory {parts[0]!r} in {rel!r}"
        ext = pathlib.PurePosixPath(rel).suffix.lower()
        assert ext not in FORBIDDEN_EXTENSIONS, f"Binary archive or volume file committed to Git: {rel!r}"
        if parts[0] == "figures":
            assert ext != ".pdf", f"Duplicate vector PDF figure committed under figures/: {rel!r}"


def test_no_loose_scripts_at_benchmarks_root() -> None:
    tracked = _git_tracked_files()
    allowed_bench_root = {"benchmarks/__init__.py", "benchmarks/README.md"}
    for rel in tracked:
        parts = pathlib.PurePosixPath(rel).parts
        if parts[0] == "benchmarks" and len(parts) == 2:
            assert rel in allowed_bench_root, (
                f"Loose file at benchmarks/ root ({rel!r}). Place in a benchmark subdirectory."
            )


def test_markdown_relative_links_resolve() -> None:
    tracked = _git_tracked_files()
    # A local, ignored target can pass exists() but disappear in a fresh clone.
    published = set(tracked)
    for rel in tracked:
        published.update(str(parent) for parent in pathlib.PurePosixPath(rel).parents)
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for rel in tracked:
        if not rel.endswith(".md"):
            continue
        md_path = REPO_ROOT / rel
        text = md_path.read_text(encoding="utf-8")
        # Display math can contain a bracketed expression evaluated at (s).
        text_no_code = re.sub(r"```.*?```|\$\$.*?\$\$", "", text, flags=re.DOTALL)
        for raw_target in link_re.findall(text_no_code):
            target = raw_target.strip().split()[0].split("#")[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "../../issues", "../../releases")):
                continue
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(rel), target))
            assert resolved in published, f"Unpublished target in {rel}: {raw_target!r} -> {resolved}"
            assert (REPO_ROOT / resolved).exists(), f"Missing link target in {rel}: {resolved}"


def test_python_module_line_limit() -> None:
    tracked = _git_tracked_files()
    oversized: list[tuple[int, str]] = []
    for rel in tracked:
        if not rel.endswith(".py") or rel in LOCKED_ROOT_SHA256:
            continue
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        n_lines = len(p.read_text(encoding="utf-8").splitlines())
        if n_lines > MAX_PYTHON_LINES:
            oversized.append((n_lines, rel))
    assert not oversized, (
        f"Tracked Python module(s) exceed {MAX_PYTHON_LINES} lines (excluding SHA-256 locked referee files): "
        + ", ".join(f"{rel} ({n})" for n, rel in sorted(oversized, reverse=True))
    )


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("ALL REPO HYGIENE GATES PASSED!")

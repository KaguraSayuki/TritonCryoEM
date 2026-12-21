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
    "agent_kit",
    "benchmarks",
    "docs",
    "figures",
    "friend_benchmark_kit",
    "paper",
    "skills",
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
        assert name not in {".env"}, f"Local file tracked: {rel}"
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


def _cm_underscore_flanks(s: str, pos: int) -> tuple[bool, bool]:
    prev_ch = s[pos - 1] if pos > 0 else " "
    next_ch = s[pos + 1] if pos + 1 < len(s) else " "
    prev_ws, next_ws = prev_ch.isspace(), next_ch.isspace()
    prev_punct = (not prev_ws) and (not prev_ch.isalnum())
    next_punct = (not next_ws) and (not next_ch.isalnum())
    left_flank = (not next_ws) and ((not next_punct) or prev_ws or prev_punct)
    right_flank = (not prev_ws) and ((not prev_punct) or next_ws or next_punct)
    return (
        left_flank and ((not right_flank) or prev_punct),
        right_flank and ((not left_flank) or next_punct),
    )


def test_markdown_mathjax_gfm_safe() -> None:
    """Catch CommonMark/GFM conflicts that corrupt MathJax rendering on GitHub."""
    inline_re = re.compile(r"(?<!\\)\$(?!\$)(?!`)(.+?)(?<!\\)\$")
    code_re = re.compile(r"`[^`]*`")
    link_url_re = re.compile(r"\]\([^)]*\)")
    list_re = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
    issues: list[str] = []

    for rel in _git_tracked_files():
        if not rel.endswith(".md") or rel in LOCKED_ROOT_SHA256:
            continue
        raw_lines = (REPO_ROOT / rel).read_text(encoding="utf-8").splitlines()
        lines, in_fence = [], False
        for line in raw_lines:
            if line.strip().startswith("```"):
                in_fence = not in_fence
                lines.append("")
            else:
                lines.append("" if in_fence else line)

        in_dd, dd_start, dd_buf = False, 0, []
        blocks: list[tuple[int, str]] = []
        cur_start, cur_lines = 0, []

        def flush() -> None:
            if cur_lines:
                blocks.append((cur_start, "\n".join(cur_lines)))
                cur_lines.clear()

        for ln, line in enumerate(lines, 1):
            s = line.strip()
            if not in_dd and s.startswith("$$") and s.endswith("$$") and len(s) > 4:
                flush()
                issues.append(f"{rel}:{ln} single-line $$ block")
                continue
            if s == "$$":
                flush()
                if not in_dd:
                    in_dd, dd_start, dd_buf = True, ln, []
                else:
                    in_dd = False
                    joined = "\n".join(dd_buf)
                    if "](" in joined:
                        issues.append(f"{rel}:{dd_start} markdown link '](' inside $$ block")
                    if len(re.findall(r"(?<!\\)\*", joined)) >= 2:
                        issues.append(f"{rel}:{dd_start} multiple '*' inside $$ block (use \\ast)")
                    u_open = []
                    for um in re.finditer(r"(?<!\\)_", joined):
                        co, cc = _cm_underscore_flanks(joined, um.start())
                        if cc and u_open:
                            issues.append(f"{rel}:{dd_start} CommonMark flanking '_' pair inside $$ block")
                            break
                        if co:
                            u_open.append(um.start())
                continue
            if in_dd:
                dd_buf.append(line)
                continue
            if not s or s.startswith("#") or s.startswith("|") or list_re.match(line):
                flush()
                if s and not s.startswith("#"):
                    cur_start = ln
                    cur_lines.append(line)
                    if s.startswith("|"):
                        flush()
            else:
                if not cur_lines:
                    cur_start = ln
                cur_lines.append(line)
        flush()
        if in_dd:
            issues.append(f"{rel}:{dd_start} unclosed $$ block")

        for ln, text in blocks:
            masked = code_re.sub(lambda m: " " * len(m.group(0)), text)
            masked = link_url_re.sub(lambda m: "]" + " " * (len(m.group(0)) - 1), masked)
            masked = re.sub(r"\$`[^`]*`\$", lambda m: " " * len(m.group(0)), masked)
            cells = masked.split("|") if text.lstrip().startswith("|") else [masked]
            for cell in cells:
                if len(re.findall(r"(?<!\\)\$", cell)) % 2 != 0:
                    issues.append(f"{rel}:{ln} unbalanced '$' in paragraph/cell")
                spans = list(inline_re.finditer(cell))
                if not spans:
                    continue
                for m in spans:
                    if "](" in m.group(1):
                        issues.append(f"{rel}:{ln} markdown link '](' inside inline math")
                    if text.lstrip().startswith("|") and "|" in m.group(1):
                        issues.append(f"{rel}:{ln} unescaped '|' in table math")
                openers = []
                for um in re.finditer(r"(?<!\\)_", cell):
                    idx = um.start()
                    co, cc = _cm_underscore_flanks(cell, idx)
                    si = next((i for i, m in enumerate(spans) if m.start() < idx < m.end()), -1)
                    if cc and openers:
                        op_idx, op_si = openers.pop()
                        if op_si != -1 or si != -1 or any(op_idx < m.start() < idx for m in spans):
                            issues.append(f"{rel}:{ln} CommonMark '_' emphasis crosses inline math")
                    elif co:
                        openers.append((idx, si))
                math_stars = [
                    sm.start()
                    for sm in re.finditer(r"(?<!\\)\*", cell)
                    if any(m.start() < sm.start() < m.end() for m in spans)
                ]
                if len(math_stars) >= 2:
                    issues.append(f"{rel}:{ln} multiple '*' inside inline math (use \\ast)")

    assert not issues, "GitHub GFM/MathJax rendering hazards detected:\n  " + "\n  ".join(issues)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("ALL REPO HYGIENE GATES PASSED!")

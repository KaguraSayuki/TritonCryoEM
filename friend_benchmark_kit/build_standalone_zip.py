"""Build a standalone zero-Git `.zip` bundle for friends from canonical root files.

Avoids committing duplicate copies of `cryo_bench_harness.py`, `triton_cryoem_kernels.py`,
`SPEC.md`, and `01_probe_roofline.py` or `.zip` archives into the Git repository.
"""

from __future__ import annotations

import argparse
import pathlib
import zipfile


def build_zip(out_path: pathlib.Path | None = None) -> pathlib.Path:
    kit_dir = pathlib.Path(__file__).resolve().parent
    repo_root = kit_dir.parent
    if out_path is None:
        dist_dir = repo_root / "dist"
        dist_dir.mkdir(parents=True, exist_ok=True)
        out_path = dist_dir / "TritonCryoEM_Friend_Bench_v0.2.3.zip"

    root_files = [
        "LICENSE",
        "SPEC.md",
        "01_probe_roofline.py",
        "cryo_bench_harness.py",
        "triton_cryoem_kernels.py",
    ]
    kit_files = [
        "README.md",
        "Run_Benchmark_Windows.bat",
        "bootstrap_windows.ps1",
        "run_friend_benchmark.sh",
        "run_friend_benchmark.py",
        "tune_hard_em.py",
        "_triton_selfcheck.py",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in root_files:
            src = repo_root / fn
            assert src.exists(), f"Missing canonical root file: {src}"
            zf.write(src, arcname=f"TritonCryoEM_Friend_Bench/{fn}")
        # The legacy root module is a shim; its implementation lives in-package.
        for src in sorted((repo_root / "triton_cryoem").glob("*.py")):
            zf.write(src, arcname=f"TritonCryoEM_Friend_Bench/triton_cryoem/{src.name}")
        for src in sorted((repo_root / "triton_cryoem" / "metal").glob("*")):
            if src.suffix in (".py", ".metal"):
                zf.write(src, arcname=f"TritonCryoEM_Friend_Bench/triton_cryoem/metal/{src.name}")
        for fn in kit_files:
            src = kit_dir / fn
            assert src.exists(), f"Missing kit file: {src}"
            zf.write(src, arcname=f"TritonCryoEM_Friend_Bench/{fn}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build standalone friend benchmark zip into dist/")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()
    p = build_zip(args.out)
    print(f"Built standalone benchmark archive ({p.stat().st_size / 1024:.1f} KiB): {p}")

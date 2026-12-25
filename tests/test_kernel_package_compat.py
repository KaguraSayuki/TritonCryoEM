"""Legacy imports and standalone delivery keep the packaged kernel identity."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def _isolated_import(directory, source):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(directory))
    subprocess.run([sys.executable, "-c", source], cwd=directory, env=env,
                   check=True, capture_output=True, text=True)


def test_package_import_needs_no_root_kernel(tmp_path):
    shutil.copytree(ROOT / "triton_cryoem", tmp_path / "triton_cryoem",
                    ignore=shutil.ignore_patterns("__pycache__"))
    _isolated_import(tmp_path, """
from pathlib import Path
import triton_cryoem
from triton_cryoem import _kernels_impl, kernels
assert Path(triton_cryoem.__file__).parent.parent == Path.cwd()
assert kernels.triton_project is _kernels_impl.triton_project
assert not Path('triton_cryoem_kernels.py').exists()
""")


def test_standalone_kit_legacy_import_and_locked_harness(tmp_path):
    from friend_benchmark_kit.build_standalone_zip import build_zip

    archive = build_zip(tmp_path / "standalone.zip")
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(tmp_path)
    directory = tmp_path / "TritonCryoEM_Friend_Bench"
    # Planning in the extracted kit requires only the standard library.
    subprocess.run(
        [sys.executable, "-IS", "tune_hard_em.py", "--preview", "hip",
         "--units", "96", "--lanes", "64", "--out", "preview.json"],
        cwd=directory, check=True, capture_output=True, text=True,
    )
    preview = json.loads((directory / "preview.json").read_text())
    assert preview["mode"] == "preview"
    assert "plan" not in preview["results"][0]
    assert preview["policy"] == "preserve"
    assert preview["results"][0]["E"] == ["public"]
    subprocess.run(
        [sys.executable, "-IS", "tune_hard_em.py", "--preview", "cuda", "--guarded",
         "--units", "170", "--lanes", "32", "--cache-mib", "96", "--out", "guarded.json"],
        cwd=directory, check=True, capture_output=True, text=True,
    )
    guarded = json.loads((directory / "guarded.json").read_text())
    assert guarded["policy"] == "guarded"
    assert len(guarded["results"][0]["E"]) > 1
    _isolated_import(directory, """
from pathlib import Path
import triton_cryoem_kernels as legacy
from triton_cryoem import AutoHardEM, _kernels_impl, kernels
from triton_cryoem_kernels import _ctf_at, _prepare_ctf
import cryo_bench_harness
assert legacy is _kernels_impl is kernels._impl
assert Path(_kernels_impl.__file__).parent.parent == Path.cwd()
assert _ctf_at is _kernels_impl._ctf_at
assert _prepare_ctf is _kernels_impl._prepare_ctf
import sys
suites = cryo_bench_harness.discover_triton_suites(True)[1]
if sys.platform == "darwin":
    from triton_cryoem import metal
    assert Path(metal.__file__).resolve().parent == Path.cwd() / "triton_cryoem" / "metal"
    for shader in ("operators.metal", "pose.metal"):
        assert Path(metal.__file__).with_name(shader).is_file()
    assert len(suites) == 2
    assert kernels.triton_project is metal.project
    sys.exit(0)
assert len(suites) == 3
old = legacy.IS_HIP
try:
    legacy.IS_HIP = False
    assert all('waves_per_eu' not in c.kwargs
               for c in kernels.make_autotune_configs('estep'))
finally:
    legacy.IS_HIP = old
""")

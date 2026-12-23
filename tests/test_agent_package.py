"""The installed CLI must work without a checkout, even with a decoy in cwd."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def test_wheel_schema_and_dev_dependencies(tmp_path):
    source = tmp_path / "src"
    for name in ("triton_cryoem", "agent_kit"):
        shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("LICENSE", "README.md", "pyproject.toml", "triton_cryoem_kernels.py"):
        shutil.copy2(ROOT / name, source / name)
    subprocess.run([sys.executable, "-c",
                    "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
                   cwd=source, check=True, capture_output=True, text=True)
    installed = tmp_path / "installed"
    with zipfile.ZipFile(next((source / "dist").glob("*.whl"))) as wheel:
        wheel.extractall(installed)
    # Prevent an accidental successful lookup from cwd or an editable install.
    cwd = tmp_path / "other"
    (cwd / "agent_kit").mkdir(parents=True)
    (cwd / "agent_kit/tools_schema.json").write_text("{}")
    script = """
from pathlib import Path
from importlib.metadata import distribution
from packaging.requirements import Requirement
from triton_cryoem import agent_api
assert Path(agent_api.__file__).resolve().is_relative_to(Path('..', 'installed').resolve())
dist = distribution("triton-cryoem")
dev = {r.name.lower() for r in map(Requirement, dist.requires)
       if r.marker and r.marker.evaluate({"extra": "dev"})}
cli = next(ep for ep in dist.entry_points if ep.name == "triton-cryoem-agent")
assert cli.load()(["schema"]) == 0
relion = next(ep for ep in dist.entry_points if ep.name == "triton-cryoem-relion")
assert callable(relion.load())
assert {"pillow", "matplotlib"} <= dev
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=cwd, check=True,
                            env=dict(os.environ, PYTHONPATH=str(installed)), capture_output=True, text=True)
    expected = json.loads((ROOT / "agent_kit/tools_schema.json").read_text(encoding="utf-8"))
    assert json.loads(result.stdout) == expected

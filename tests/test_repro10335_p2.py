"""CPU checks for the public 10335 Phase 2 entry point."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest

from benchmarks.cryoem.repro10335.p2 import FOV, Paths, SCHEDULE
from benchmarks.cryoem.repro10335.p2.__main__ import guard_evaluation


@pytest.fixture
def paths(request):
    folder = tempfile.TemporaryDirectory(prefix="p2 ")
    request.addfinalizer(folder.cleanup)
    paths = Paths(Path(folder.name))
    for target in (
        paths.source, paths.phase1 / "screen360.json", paths.halves,
        paths.jitter / "spectra.npy", paths.jitter / "ctf.npy",
        paths.jitter / "math_v3" / "noise_regression.npy",
        paths.jitter / "math_v3" / "signal_prior_regression.npy",
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    return paths


def verify(paths, step, passed):
    record = dict(t=step, passed=passed, selected_group="D2", map_group=[
        [[x, 0, 0], [0, y, 0], [0, 0, x * y]] for x in (1, -1) for y in (1, -1)])
    (paths.phase1 / f"verify{step}.json").write_text(json.dumps(record), encoding="utf-8")


def test_phase2_check_only_needs_no_evaluation_labels_or_gpu(paths):
    verify(paths, 420, True)
    result = subprocess.run(
        [sys.executable, "-m", "benchmarks.cryoem.repro10335.p2", "--data", str(paths.root), "--check-only"],
        check=True, capture_output=True, text=True)
    assert "420" in result.stdout and not paths.output.exists()
    with pytest.raises(PermissionError):
        guard_evaluation("open", (paths.jitter.parent / "evaluation" / "jitter_yx_px.npy",))
    guard_evaluation("open", (paths.jitter / "spectra.npy",))


def test_phase2_requires_verified_d2_and_fresh_output(paths):
    verify(paths, 420, False)
    with pytest.raises(ValueError, match="D2"):
        paths.validate()
    verify(paths, 480, True)
    assert paths.validate()["t"] == 480
    paths.require_fresh_output()
    paths.output.mkdir()
    with pytest.raises(FileExistsError):
        paths.require_fresh_output()


def test_phase2_grid_and_pass_order():
    assert [v for _, v, _ in SCHEDULE] == [4096] * 3 + [8192] * 3
    assert [d for _, _, d in SCHEDULE] == [1.5, 1., 1., .75, .5, .5]
    assert [r for r, _, _ in SCHEDULE] == [FOV / 6, FOV / 6, 30, 36, 44, FOV / 2.7]

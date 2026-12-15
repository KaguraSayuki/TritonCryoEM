"""Small CPU-only checks for the EMPIAR-10335 tutorial. No network or archived images."""
from contextlib import nullcontext
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from benchmarks.cryoem import pf10335_inputs as prep
from triton_cryoem.relion_bridge import Block, Loop


def test_download_reuses_verified_files_and_rejects_corruption(tmp_path, monkeypatch):
    manifest = prep.hashes()
    assert len(manifest) == 406
    assert manifest["run_data.star"] == "a6deae003d03f7a05c2bef31ff645a07c9d074635af360f35a0fb345e23631d4"
    files = {"run_data.star": hashlib.sha256(b"test content").hexdigest()}
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return BytesIO(b"bad" if len(calls) == 1 else b"test content")

    monkeypatch.setattr(prep, "urlopen", fetch)
    prep.acquire(tmp_path, files, True)
    prep.acquire(tmp_path, files, True)
    assert calls == [base + "run_data.star" for base in prep.ARCHIVES]
    with pytest.raises(ValueError, match="SHA-256"):
        prep.acquire(tmp_path, {"run_data.star": "0" * 64}, True)
    assert len(calls) == 2


def test_translation_sign_and_seed():
    delta, radii = prep.jitter(4)
    np.testing.assert_allclose(delta[0], [2.3167152, -3.1366961], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(delta, axis=1), radii, rtol=1e-6)
    # A +3, -2 physical shift must move the peak to row 3, column D-2.
    obs = np.ones((1, 128, 65), np.complex64)
    prep.translate(obs, np.array([[-3, 2]], np.float32), "cpu")
    peak = np.fft.irfft2(obs[0]).argmax()
    assert divmod(peak, 128) == (3, 126)


@pytest.fixture
def work():
    # Keep nested fixture paths below the Windows legacy path limit.
    with TemporaryDirectory() as path:
        yield Path(path)


def test_prepare_four_synthetic_particles(work, monkeypatch):
    tmp_path = work
    # Use shuffled stack references so that a stack-major rewrite would break the check.
    names = ["a.mrcs", "b.mrcs"]
    groups = [(0, 1), (1, 0), (0, 0), (1, 1)]
    rows = []
    for i, (stack, index) in enumerate(groups):
        rows.append(dict(
            _rlnImageName=f"{index+1}@{names[stack]}", _rlnOriginX="2", _rlnOriginY="-3",
            _rlnDetectorPixelSize="5.4", _rlnMagnification="50000", _rlnVoltage="300",
            _rlnDefocusU=str(10000 + 500*i), _rlnDefocusV="13000", _rlnDefocusAngle="30",
            _rlnSphericalAberration="2.7", _rlnAmplitudeContrast=".1", _rlnPhaseShift="0",
            _rlnBeamTiltX="0", _rlnBeamTiltY="0",
        ))
    images = np.random.default_rng(5).normal(size=(2, 2, 128, 128)).astype(np.float32)
    monkeypatch.setattr(prep, "N", 4)
    monkeypatch.setattr(prep, "hashes", lambda: dict.fromkeys(["run_data.star", *names]))
    monkeypatch.setattr(prep, "acquire", lambda *args: None)
    monkeypatch.setattr(prep, "read_star", lambda _: [Block("particles", loops=[Loop(list(rows[0]), rows)])])
    monkeypatch.setattr(prep.mrcfile, "open",
                        lambda path, **kw: nullcontext(SimpleNamespace(data=images[names.index(path.name)])))
    monkeypatch.setattr(sys, "argv", ["prep", "--data", str(tmp_path), "--source", str(tmp_path),
                                     "--device", "cpu"])
    monkeypatch.setattr(prep.torch, "set_num_threads", lambda n: None)
    prep.main()
    root = tmp_path / prep.EXPERIMENT
    assert np.bincount(np.load(tmp_path / "blind/half_ids.npy")).tolist() == [2, 2]
    shifts = np.load(root / "evaluation/stack_shifts_yx_px.npy")
    np.testing.assert_array_equal(shifts, np.tile([3, -2], (4, 1)))
    delta = np.load(root / "evaluation/jitter_yx_px.npy")
    raw = np.stack([images[i, j] for i, j in groups])
    yy, xx = np.mgrid[-64:64, -64:64]
    outer = raw[:, yy**2 + xx**2 > 52**2]
    norm = -(raw - outer.mean(1)[:, None, None]) / outer.std(1)[:, None, None]
    expected = np.fft.rfft2(np.fft.ifftshift(norm, axes=(-2, -1))) / 128
    expected[:, 0, 0] = expected[:, 64, :] = expected[:, :, -1] = 0
    fy, fx = np.fft.fftfreq(128)[:, None], np.fft.rfftfreq(128)[None, :]
    for name, t in (("calibrated", shifts), ("jittered", shifts-delta)):
        path = root / name
        obs = np.load(path / "spectra.npy")
        target = expected * np.exp(2j*np.pi*(fy*t[:, 0, None, None]+fx*t[:, 1, None, None]))
        assert obs.dtype == np.complex64
        np.testing.assert_allclose(obs, target, atol=2e-5)
        ctf = np.load(path / "ctf.npy")
        assert ctf.shape == (4, 9) and ctf.dtype == np.float32
        np.testing.assert_allclose(ctf[:, 0], (10000 + 500*np.arange(4)) * (1.072/1.08)**2)
        np.testing.assert_allclose(ctf[:, 4], 2.7e7 * (1.072/1.08)**4)
        for key in ("noise_regression", "signal_prior_regression"):
            curve = np.load(path / "math_v3" / f"{key}.npy")
            assert curve.dtype == np.float32 and curve.shape == (65,) and (curve > 0).all()
        assert not (path / "jitter_yx_px.npy").exists()
    with pytest.raises(SystemExit):
        prep.main()

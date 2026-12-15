"""CPU-only gate, provenance, and signed spectral invariants for blind refinement."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.cryoem import empiar10335_fused_refine as refine


def test_refinement_operator_defaults_and_resume(tmp_path):
    parser = argparse.ArgumentParser()
    refine.add_refinement_options(parser)
    first = tmp_path / "global_0_half1.pt"
    def modes(*flags, state=None):
        return refine._phase_modes(parser.parse_args(flags), state, first)

    assert modes() == (True, None, "auto")
    assert modes("--legacy-estep", "--mstep-method", "scatter64") == (False, None, "scatter64")
    assert modes("--fp16-coefficients") == (True, "fp16", "auto")
    assert modes(state={}) == (False, None, "scatter64")
    assert modes(state={"history": [{"halves": [{"requested_mstep": "factorized"}]}]}) == (
        False, None, "factorized")
    with pytest.raises(ValueError, match="E-step mode"):
        modes("--factorized-estep", state={})
    with pytest.raises(ValueError, match="compressed"):
        modes("--legacy-estep", "--fp16-coefficients")
    torch.save(dict(factorized_estep=True, coeff_storage="fp16", mstep_method="auto"), first)
    assert modes() == (True, "fp16", "auto")
    with pytest.raises(ValueError, match="precision"):
        modes("--factorized-estep")


def test_stencil_products_and_mixed_order_fallback():
    pytest.importorskip("triton")
    from triton_cryoem import _polar_shift_wmma as wm
    offsets = refine.build_shift_stencil(2, .75, device="cpu")
    centers = torch.arange(24).reshape(3, 4, 1, 2)
    shifts = (centers + offsets).flatten(1, 2)
    for grid in (shifts, shifts[0]):
        for part, plan in zip(grid.chunk(4, -2), wm._stencil_products(grid, 4)):
            assert all(torch.equal(x, y) for x, y in zip(wm._product(part), plan))
    shifts[:, 25:50] = shifts[:, 25:50].flip(1)
    assert wm._stencil_products(shifts, 4) == [None]*4
    assert all(wm._product(part) for part in shifts.chunk(4, 1))


def test_global_auto_delegates_to_mstep(monkeypatch):
    pytest.importorskip("triton")
    from triton_cryoem import _mstep
    acc = refine.InVRAMAccumulator(8, device="cpu")
    monkeypatch.setattr(_mstep, "global_mstep", lambda *args: args[-1])
    args = (acc, torch.empty(2, 8, 5), None, None, None, torch.ones(2, 1), torch.ones(40), 2.)
    assert refine._global_backproject(*args) == "auto"
    assert refine._global_backproject(*args, method="scatter64") == "scatter64"


def _centering_test_phase(d, translation):
    k = torch.fft.fftfreq(d, dtype=torch.float64)*d
    z, y, x = torch.meshgrid(
        k, k, torch.arange(d//2+1, dtype=torch.float64), indexing="ij")
    return torch.exp((-2j*np.pi/d)*(
        x*translation[0]+y*translation[1]+z*translation[2]))


def test_fixed_half_centering_subpixel_full_spectrum(monkeypatch):
    pytest.importorskip("scipy.optimize")
    monkeypatch.setattr(refine, "PIXEL", 1.5)
    d = 32
    generator = torch.Generator().manual_seed(10335)
    anchor = torch.fft.rfftn(torch.randn(
        d, d, d, generator=generator, dtype=torch.float64))
    frozen = refine._make_centering_anchor(anchor)
    original_values = frozen["values"].clone()
    shift = torch.tensor([.7, -1.1, .35], dtype=torch.float64)
    moving = anchor*_centering_test_phase(d, shift)
    radial = refine.radial_grid(d, dtype=torch.float64)
    contamination = torch.fft.rfftn(torch.randn(
        d, d, d, generator=generator, dtype=torch.float64))
    moving = moving+100.*contamination*(radial > d*refine.PIXEL/8.)
    before = moving.clone()

    corrected, translation, details = refine._center_global_volume(
        moving, radius=12., anchor=frozen)

    assert details["status"] == "applied", details
    assert details["method"] == "fixed_half_fourier_correlation"
    assert details["fit_radius"] == d*refine.PIXEL/8.
    assert details["peak_correlation"] == pytest.approx(1., abs=1e-9)
    assert translation.dtype == moving.real.dtype
    assert translation.device == moving.device
    torch.testing.assert_close(translation, -shift, atol=1e-6, rtol=0)
    torch.testing.assert_close(
        corrected, before*_centering_test_phase(d, translation),
        atol=2e-3, rtol=2e-6)
    torch.testing.assert_close(moving, before, atol=0, rtol=0)
    torch.testing.assert_close(frozen["values"], original_values, atol=0, rtol=0)
    assert frozen["values"].numel() < anchor.numel()//10


def test_fixed_half_centering_local_intensity_change(monkeypatch):
    pytest.importorskip("scipy.optimize")
    monkeypatch.setattr(refine, "PIXEL", 1.072)
    d = 64
    q = torch.arange(d, dtype=torch.float32) - d // 2
    z, y, x = torch.meshgrid(q, q, q, indexing="ij")
    xyz = torch.stack((x, y, z), dim=-1)
    centers = torch.tensor([[-8., 1., -4.], [9., -3., 5.], [1., 10., -5.]])
    stddevs = torch.tensor([4., 3.5, 2.])
    bumps = torch.exp(
        -(xyz[..., None, :] - centers).square().sum(dim=-1)
        / (2 * stddevs.square()))
    density = (bumps * torch.tensor([1., 1., .4])).sum(dim=-1)
    changed = (bumps * torch.tensor([1., 1.10, .4])).sum(dim=-1)
    anchor = torch.fft.rfftn(torch.fft.ifftshift(density))
    moving = torch.fft.rfftn(torch.fft.ifftshift(changed))

    radius = d * refine.PIXEL / 6
    _, old_anchor_translation = refine.recenter_fourier_volume(
        anchor.clone(), radius=radius)
    _, old_moving_translation = refine.recenter_fourier_volume(
        moving.clone(), radius=radius)
    assert (torch.as_tensor(old_moving_translation)
            - torch.as_tensor(old_anchor_translation)).norm() > 1.

    _, translation, details = refine._center_global_volume(
        moving, radius=5., anchor=anchor)

    assert details["status"] == "applied", details
    assert details["fit_radius"] == 5.
    assert translation.norm() < .01
    assert details["peak_correlation"] >= details["initial_correlation"]


@pytest.mark.parametrize("case,reason", [
    ("zero_volume", "zero_energy"),
    ("zero_anchor", "zero_energy"),
    ("nan_volume", "nonfinite_volume"),
    ("nan_anchor", "nonfinite_anchor"),
    ("one_axis", "underconstrained_spectrum"),
    ("empty_band", "underconstrained_band"),
    ("anticorrelated", "unreliable_peak"),
])
def test_fixed_half_centering_rejects_degenerate_inputs(monkeypatch, case, reason):
    monkeypatch.setattr(refine, "PIXEL", 1.5)
    d = 16
    generator = torch.Generator().manual_seed(17)
    anchor = torch.fft.rfftn(torch.randn(
        d, d, d, generator=generator, dtype=torch.float64))
    moving = anchor.clone()
    radius = 3.
    if case == "zero_volume":
        moving.zero_()
    elif case == "zero_anchor":
        anchor.zero_()
    elif case == "nan_volume":
        moving[0, 0, 1] = complex(float("nan"), 0.)
    elif case == "nan_anchor":
        anchor[0, 0, 1] = complex(float("nan"), 0.)
    elif case == "one_axis":
        anchor.zero_()
        anchor[0, 0, 1] = 1.
        moving = anchor.clone()
    elif case == "empty_band":
        radius = .5
    elif case == "anticorrelated":
        pytest.importorskip("scipy.optimize")
        moving = -anchor

    corrected, translation, details = refine._center_global_volume(
        moving, radius=radius, anchor=anchor)

    assert corrected is moving
    assert torch.equal(translation, torch.zeros_like(translation))
    assert details["status"] == "rejected"
    assert details["reason"] == reason


def test_initial_global_centering_preserves_centroid(monkeypatch):
    monkeypatch.setattr(refine, "PIXEL", 1.5)
    volume = torch.zeros(16, 16, 9, dtype=torch.complex64)
    expected = volume.clone()
    shift = torch.tensor([1., -2., .5])
    calls = []

    def recenter(value, *, radius):
        calls.append((value, radius))
        return expected, shift

    monkeypatch.setattr(refine, "recenter_fourier_volume", recenter)
    corrected, translation, details = refine._center_global_volume(
        volume, radius=10., anchor=None)
    assert corrected is expected
    assert translation is shift
    assert len(calls) == 1
    assert calls[0][0] is volume
    assert calls[0][1] == 16*refine.PIXEL/6.
    assert details["method"] == "initial_centroid"


@pytest.mark.parametrize("done", [False, True])
@pytest.mark.parametrize("version", [None, "per-pass-centroid"])
def test_global_pass_rejects_stale_checkpoint_before_resume(tmp_path, done, version):
    path = tmp_path/"global_0_half1.pt"
    state = dict(done=done)
    if version is not None:
        state["centering_version"] = version
    torch.save(state, path)
    with pytest.raises(ValueError, match="Incompatible Phase2 centering checkpoint"):
        refine.global_pass(
            None, None, None, None, None, None, None, None,
            radius=3., views=1, shift_step=1., wide=True,
            batch=1, timer=None, path=path, anchor=None)
    assert path.exists()
    assert torch.load(path, weights_only=False) == state


def test_phase2_centering_version_gate(tmp_path):
    path = tmp_path/"state.pt"
    with pytest.raises(ValueError, match="Incompatible Phase2 centering checkpoint"):
        refine._require_centering_version(dict(completed_passes=2), path)
    refine._require_centering_version(
        dict(centering_version=refine._CENTERING_VERSION), path)


@pytest.mark.parametrize("wide,anchor", [(True, {}), (False, None)])
def test_global_pass_requires_correct_anchor_mode(tmp_path, wide, anchor):
    with pytest.raises(ValueError, match="anchor"):
        refine.global_pass(
            None, None, None, None, None, None, None, None,
            radius=3., views=1, shift_step=1., wide=wide,
            batch=1, timer=None, path=tmp_path/"unused.pt", anchor=anchor)


def _phase1_fixture(tmp_path, *, step=600, passed=True, radius=None):
    path = tmp_path/"phase1"
    path.mkdir()
    torch.save({"V": torch.zeros(8, 8, 5, dtype=torch.complex64)}, path/"phase1.pt")
    torch.save({"step": step, "config": {"iterations": 600}}, path/"checkpoint.pt")
    (path/"blind_gate.json").write_text(json.dumps(dict(step=step,
        radius=refine.D*refine.PIXEL/6. if radius is None else radius,
        gate=dict(morphology_pass=passed))))
    return path


@pytest.mark.parametrize("step,passed,radius", [(599, True, None), (600, False, None), (600, True, 8.)])
def test_phase2_rejects_partial_failed_or_low_band_phase1(tmp_path, step, passed, radius):
    with pytest.raises(RuntimeError):
        refine.require_phase1(_phase1_fixture(tmp_path, step=step, passed=passed, radius=radius))


def test_phase2_accepts_only_final_matching_phase1_gate(tmp_path):
    path = _phase1_fixture(tmp_path)
    assert refine.require_phase1(path)["step"] == 600
    gate = json.loads((path/"blind_gate.json").read_text())
    gate["step"] = 599
    (path/"blind_gate.json").write_text(json.dumps(gate))
    with pytest.raises(RuntimeError, match="do not agree"):
        refine.require_phase1(path)


def test_common_seed_is_strictly_bandlimited_after_signed_window():
    d = 32
    axis = torch.arange(d, dtype=torch.float64)-d//2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    rho = torch.cos(2*torch.pi*x/8)*torch.exp(-(x*x+y*y+z*z)/90)
    rho = torch.roll(rho, (2, -3, 1), (0, 1, 2))
    volume = torch.fft.rfftn(torch.fft.ifftshift(rho))
    seed, translation = refine.make_common_seed(volume)
    outside = refine.radial_grid(d) > d*refine.PIXEL/6.
    assert torch.count_nonzero(seed[outside]) == 0
    signed = torch.fft.irfftn(seed, s=(d,)*3)
    assert float(signed.min()) < -.1 and float(signed.max()) > .1
    assert bool(torch.isfinite(translation).all())
    half1, half2 = seed.clone(), seed.clone()
    half1[0, 0, 1] = 0
    assert half1.data_ptr() != half2.data_ptr()
    assert not torch.equal(half1, half2)


def test_source_precision_uses_same_noise_for_native_and_oversampled_frequency():
    noise = torch.linspace(1., 65., 65)
    native = refine._source_precision(noise, 60., size=128).reshape(128, 65)
    padded = refine._source_precision(noise, 90., size=192).reshape(192, 97)
    # Fourier coordinates 12/128 and 18/192 denote the same physical frequency.
    torch.testing.assert_close(native[0, 12], padded[0, 18])
    assert native[0, 0] == padded[0, 0] == 0
    assert native[0, 61] == padded[0, 91] == 0


def test_phase_randomized_fsc_measures_null_and_labels_shared_band():
    rng = np.random.default_rng(14)
    d = 32
    r = refine.radial_grid(d).numpy()
    common = np.fft.irfftn(np.fft.rfftn(rng.normal(size=(d,)*3))*(r < 5), s=(d,)*3, axes=(0, 1, 2))
    a = common+.2*rng.normal(size=(d,)*3)
    b = common+.2*rng.normal(size=(d,)*3)
    result = refine.gold_standard_fsc(a, b, replicates=3, seed=42)
    assert len(result["unmasked"]) == d//2+1
    assert result["null_replicates"] == 3
    assert result["common_seed_cutoff_A"] == 6.
    assert float(np.mean(result["unmasked"][1:4])) > .8
    assert abs(float(np.mean(result["unmasked"][8:]))) < .1
    for name in ("unmasked", "FSC_true", "phase_randomized_masked_mean", "phase_randomized_masked_sd"):
        assert np.isfinite(result[name]).all()
    with pytest.raises(ValueError):
        refine.gold_standard_fsc(a, b, replicates=1)


def test_freeze_manifest_requires_both_terminal_branches_and_binds_identity_inputs(tmp_path, monkeypatch):
    output, inputs = tmp_path/"outputs", tmp_path/"inputs"
    output.mkdir()
    inputs.mkdir()
    monkeypatch.setattr(refine, "OUT", output)
    monkeypatch.setattr(refine, "INPUT", inputs)
    monkeypatch.setattr(refine, "require_phase2", lambda: None)
    stage0 = output/"stage0"
    stage0.mkdir()
    (stage0/"metrics.json").write_text('{"complete": true}')
    c1 = output/"phase3/c1"
    c1.mkdir(parents=True)
    (c1/"status.json").write_text('{"state":"completed","selected_group":"C1"}')
    for name in ("final.mrc", "half1_unfiltered.mrc", "half2_unfiltered.mrc", "assignments.npz"):
        (c1/name).write_bytes(name.encode())
    with pytest.raises(RuntimeError, match="Both local branches"):
        refine.freeze_blind_manifest()
    auto = output/"phase3/auto"
    auto.mkdir()
    (auto/"status.json").write_text('{"state":"no_detection","selected_group":null}')
    for name in ("spectra.npy", "ctf.npy", "half_ids.npy", "blind_no_poses_no_shifts.star",
                 "math_v3/noise_regression.npy", "math_v3/signal_prior_regression.npy"):
        p = inputs/name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(name.encode())
    result = refine.freeze_blind_manifest()
    assert result["completed"] and not result["reference_or_oracle_accessed"]
    assert result["particle_order"]["identity_field"] == "_rlnImageName"
    assert "blind_no_poses_no_shifts.star" in result["inputs"]
    assert result["branches"][1]["state"] == "no_detection"
    assert "blind_manifest.json" not in result["files"]
    manifest = output/"blind_manifest.json"
    expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert (output/"blind_manifest.sha256").read_text().strip() == expected
    # Re-freezing never hashes and then overwrites its own sidecar.
    again = refine.freeze_blind_manifest()
    assert "blind_manifest.sha256" not in again["files"]

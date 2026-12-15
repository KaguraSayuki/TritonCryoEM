"""Fast CPU contracts for the 10335 one-command run, local refinement and FSC."""
import json

import numpy as np
import pytest
from scipy import fft

from benchmarks.cryoem.repro10335 import guard_evaluation, paths, post, robust
from benchmarks.cryoem.repro10335.__main__ import commands, parse_args, run
from benchmarks.cryoem.repro10335 import p3


def test_driver_plan_does_not_write_or_download(tmp_path, capsys):
    root = tmp_path / "new run"
    args = parse_args(["--data", str(root), "--download", "--plan"])
    plan = dict(commands(args))
    assert list(plan) == ["prepare", "p1", "p2", "p3", "post"]
    assert plan["prepare"][-1] == "--download"
    assert all("--download" not in plan[k] for k in ("p1", "p2", "p3", "post"))
    run(args)
    assert not root.exists()
    assert "repro10335.post" in capsys.readouterr().out
    args = parse_args(["--data", str(root), "--from-step", "p2", "--through", "p3"])
    assert list(dict(commands(args))) == ["p2", "p3"]
    paths(root)["p3"].mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run(args)
    with pytest.raises(SystemExit):
        parse_args(["--data", str(root), "--from-step", "post", "--through", "p1"])


def test_fit_and_post_handoff(tmp_path):
    folders = paths(tmp_path)
    p2, p3dir = folders["p2"], folders["p3"]
    jitter = folders["prepare"] / "jittered"
    halves = tmp_path / "blind" / "half_ids.npy"
    files = [halves, p2 / "state.pt", p2 / "global_5_half1.pt", p2 / "global_5_half2.pt",
             jitter / "spectra.npy", jitter / "ctf.npy", jitter / "math_v3/noise_regression.npy",
             jitter / "math_v3/signal_prior_regression.npy"]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    metrics = dict(complete=True, symmetry="D2", peak_rounds=[1, 2, 3, 4],
                   noise_control=True, fundamental_domain=True, inherit_phase1_symmetry=True)
    prov = dict(particle_input=str(jitter), half_ids=str(halves), phase1_used_oracle_shifts=False)
    (p2 / "metrics.json").write_text(json.dumps(metrics))
    (p2 / "provenance.json").write_text(json.dumps(prov))
    p3.check_inputs(tmp_path)
    prov["phase1_used_oracle_shifts"] = True
    (p2 / "provenance.json").write_text(json.dumps(prov))
    with pytest.raises(ValueError):
        p3.check_inputs(tmp_path)
    for forbidden in ("evaluation/test", "calibrated/spectra.npy", "6J6K.pdb", "source/run_data.star"):
        with pytest.raises(PermissionError):
            guard_evaluation("open", (tmp_path / forbidden,))
    guard_evaluation("open", (jitter / "spectra.npy",))
    assert not p3dir.exists()
    with pytest.raises(FileNotFoundError):
        post.check_inputs(folders)


def test_small_fixed_mask_and_hermitian_noise():
    from benchmarks.cryoem.empiar10335_fused_refine import gold_standard_fsc
    rng = np.random.default_rng(17)
    k = np.arange(-12, 12)
    r = np.sqrt(sum(v**2 for v in np.ix_(k, k, k)))
    a, b = np.exp(-r**2 / 12) + rng.normal(0, .03, (2, 24, 24, 24))
    mask = robust.envelope((a + b) / 2)
    np.testing.assert_array_equal(mask, robust.envelope(-(a + b) / 2))
    assert mask.min() == 0 and mask.max() == 1
    result = gold_standard_fsc(a, b, replicates=2, mask=mask)
    assert result["mask_fraction"] == pytest.approx(mask.mean())
    with pytest.raises(ValueError):
        gold_standard_fsc(a, b, replicates=2, mask=mask * 2)
    phase = robust.phase_pair(rng, 24)
    axes = (1, 2, 3)
    back = fft.rfftn(fft.irfftn(phase, axes=axes), axes=axes)
    np.testing.assert_allclose(back, phase, rtol=0, atol=2e-6)


def test_paired_randomizations_on_small_half_maps(monkeypatch):
    from triton_cryoem.blind_diagnostics import shell_fsc

    for key, value in dict(D=16, FIRST=3, LAST=7, TRIALS=16).items():
        monkeypatch.setattr(robust, key, value)
    rng = np.random.default_rng(10335)
    pair = rng.standard_normal((2, 16, 16, 16), dtype=np.float32)
    mask = rng.uniform(0, 1, size=pair.shape[1:]).astype(np.float32)
    masked = shell_fsc(*(pair * mask))
    ref = dict(masked=masked, FSC_true=masked, correction_start_shell=3, randomization_start_shell=1)
    pairs = {key: pair for key in ("0", "4", "5")}
    report = robust.estimate(pairs, mask, {key: ref for key in pairs})
    rows = report["rows"]
    for key in pairs:
        np.testing.assert_array_equal(rows[key]["mean_null"], rows["4"]["mean_null"])
        assert np.all(rows[key]["sem"] > 0)
    with pytest.raises(ValueError, match="disagrees"):
        robust.estimate(pairs, np.ones_like(mask), {key: ref for key in pairs})


def test_robust_crossing_and_no_extrapolation():
    # The fixed 43..58 band brackets a known crossing between shells 52 and 53.
    masked = np.linspace(.96, -.04, 65)
    report = {"masked": masked, "FSC_true": masked.copy()}
    zeros = np.zeros((128, 16))
    row = robust.corrected_row(report, zeros, np.random.default_rng(355002))
    assert row["estimate"] == pytest.approx(128 * 1.072 / ((.96 - .143) * 64))
    np.testing.assert_allclose(row["MC95"], row["estimate"])
    no_crossing = {"masked": np.ones(65), "FSC_true": np.ones(65)}
    row = robust.corrected_row(no_crossing, zeros, np.random.default_rng(355002))
    assert row["estimate"] is None and row["MC95"] is None
    e = post.shift_errors(np.array([[0, 0], [3, 4]]), np.zeros((2, 2)))
    assert e["above_4px"] == 1 and e["median_px"] == 2.5


def test_model_mask_does_not_report_a_boundary_as_crossing():
    from benchmarks.cryoem.repro10335 import model
    points = np.array([[6., 6., 6.], [7., 5., 6.], [9., 7., 8.]])
    density = model.atoms_to_density(points, (16, 16, 16), 1., sigma_A=1.)
    meta = [("A", "GLY", str(i), "CA") for i in range(3)]
    result = model.compute_map_model_metrics(density, points, 1., meta)
    assert result["cc_mask"] == pytest.approx(1.)
    assert result["map_model_fsc05_A"] is None

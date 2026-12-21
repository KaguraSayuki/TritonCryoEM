"""Regression cases at the lightweight agent / RELION boundary."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import mrcfile
import numpy as np
import pytest
import torch

from triton_cryoem import agent_api as api
from triton_cryoem.relion.particles import Particles, resolve_devices


def volume(path, shape=(24, 24, 24), *, pixel=1.5, seed=10, stack=False):
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.random.default_rng(seed).standard_normal(shape, dtype=np.float32))
        if stack:
            f.set_image_stack()
        else:
            f.set_volume()
        f.voxel_size = pixel
    return path


def dataset(base, names=("1@x.mrcs", "2@x.mrcs"), halves=(1, 2)):
    base.mkdir(exist_ok=True)
    stack = base / "x.mrcs"
    if not stack.exists():
        volume(stack, (16, 24, 24), stack=True)
    fields = ["ImageName", "ImagePixelSize", "DefocusU", "DefocusV", "DefocusAngle",
              "Voltage", "SphericalAberration", "AmplitudeContrast", "AngleRot", "AngleTilt", "AnglePsi"]
    if halves is not None:
        fields.append("RandomSubset")
    rows = [f"{name} 1.5 15000 15500 10 300 2.7 0.1 0 0 0" +
            (f" {halves[i]}" if halves is not None else "") for i, name in enumerate(names)]
    path = base / "p.star"
    path.write_text("data_particles\nloop_\n" + "".join(f"_rln{x}\n" for x in fields)
                    + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def hardlink(source, dest):
    try:
        os.link(source, dest)
    except OSError as exc:
        pytest.skip(f"Hard links unavailable: {exc}")


@pytest.mark.parametrize("alias", ["1@x.mrcs", "000001@./x.mrcs", "x.mrcs", "1@alias.mrcs"])
def test_cross_half_identity(tmp_path, alias):
    path = dataset(tmp_path, ("1@x.mrcs", alias))
    if "alias" in alias:
        hardlink(tmp_path / "x.mrcs", tmp_path / "alias.mrcs")
    result = api.audit_star_integrity(path)
    assert not result["passed"] and result["summary"]["cross_half_leaks"] == 1
    with pytest.raises(ValueError, match="both halves"):
        Particles(path)
    for dry in (True, False):
        assert api.run_stage("reconstruct", path, tmp_path / "out", device="cpu", dry_run=dry)["status"] == "error"
    assert not (tmp_path / "out").exists()


def test_different_slices_allowed_and_implicit_aliases_grouped(tmp_path):
    path = dataset(tmp_path, ("1@x.mrcs", "2@alias.mrcs"))
    hardlink(tmp_path / "x.mrcs", tmp_path / "alias.mrcs")
    assert api.audit_star_integrity(path)["passed"]
    assert Particles(path).half.tolist() == [1, 2]
    dataset(tmp_path, ("1@x.mrcs", "1@alias.mrcs", "2@x.mrcs"), None)
    halves = Particles(path).half
    assert halves[0] == halves[1] != halves[2]
    dataset(tmp_path, ("1@x.mrcs", "1@alias.mrcs"), None)
    assert not api.audit_star_integrity(path)["passed"]
    with pytest.raises(ValueError, match="distinct"):
        Particles(path)


def test_split_survives_relocation_and_row_permutation(tmp_path):
    names = [f"{i}@x.mrcs" for i in range(1, 17)]
    star = dataset(tmp_path / "a", names, None)
    halves = Particles(star).half
    assert np.bincount(halves).tolist() == [0, 8, 8]
    shutil.copytree(star.parent, tmp_path / "b")
    moved = dataset(tmp_path / "b", names[::-1], None)
    np.testing.assert_array_equal(Particles(moved).half[::-1], halves)
    # An absolute path in the relocated STAR must identify the same stack.
    absolute = [n.replace("x.mrcs", str(moved.parent / "x.mrcs")) for n in names]
    dataset(moved.parent, [f"'{name}'" for name in absolute], None)
    np.testing.assert_array_equal(Particles(moved).half, halves)


def test_ambiguous_paths_fail_closed_and_absolute_paths_work(tmp_path, monkeypatch):
    path = dataset(tmp_path / "source")
    other = tmp_path / "work"
    other.mkdir()
    volume(other / "x.mrcs", (2, 32, 32), stack=True)
    monkeypatch.chdir(other)
    assert api.inspect_dataset(path, run_micelle_check=False)["status"] == "error"
    assert not api.audit_star_integrity(path)["passed"]
    with pytest.raises(ValueError, match="Ambiguous"):
        Particles(path)
    dataset(path.parent, [f"'{i}@{path.parent / 'x.mrcs'}'" for i in (1, 2)])
    assert Particles(path).sizes == [24, 24]
    assert api.inspect_dataset(path, run_micelle_check=False)["metrics"]["box_size_px"] == 24


def test_project_root_resolution_and_missing_stacks(tmp_path, monkeypatch):
    path = dataset(tmp_path / "job")
    (path.parent / "x.mrcs").rename(tmp_path / "x.mrcs")
    monkeypatch.chdir(tmp_path / "job")
    assert api.inspect_dataset(path, run_micelle_check=False)["metrics"]["box_size_px"] == 24
    assert Particles(path).sizes == [24, 24]
    (tmp_path / "x.mrcs").unlink()
    report = api.audit_star_integrity(path)
    assert report["summary"]["missing_stack_count"] == 1 and report["warnings"]
    assert api.run_stage("reconstruct", path, tmp_path / "out", device="cpu", dry_run=False)["status"] == "error"


@pytest.mark.parametrize("bad", ["2.5", "bad", "nan", "inf", "0", "3"])
def test_invalid_subset_counted_once(tmp_path, bad):
    path = dataset(tmp_path, halves=(1, bad))
    result = api.audit_star_integrity(path)
    assert not result["passed"]
    assert any("1 row(s) have invalid _rlnRandomSubset" in e for e in result["errors"])
    with pytest.raises(ValueError):
        Particles(path)


def test_cli_json_and_exit_codes(tmp_path, capsys):
    path = dataset(tmp_path)
    args = ["audit", "--star-path", str(path)]
    assert api.main(args) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    dataset(tmp_path, ("1@x.mrcs", "1@x.mrcs"))
    assert api.main(args) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    path.write_text("data_particles\nloop_\n_rlnImageName\n_rlnRandomSubset\n1@x.mrcs\n")
    for invalid in (args, ["audit"], ["audit", "--args-json", "{"], ["audit", "--args-json", "[]"],
                    ["run", "--mode", "unknown"], ["audit", "--invalid-option"]):
        assert api.main(invalid) == 1
        assert json.loads(capsys.readouterr().out)["status"] == "error"


def evaluate(a, b, **kw):
    return api.evaluate_halfmaps(a, b, auto_mask=False, detect_symmetry=False, **kw)


def test_halfmap_swaps_and_self_comparison(tmp_path):
    a = volume(tmp_path / "a.mrc")
    b = volume(tmp_path / "b.mrc", seed=20)
    left = evaluate(a, b, include_fsc_curve=True)
    right = evaluate(b, a, include_fsc_curve=True)
    assert left["status"] == right["status"] == "ok"
    np.testing.assert_allclose(left["metrics"]["fsc_unmasked"], right["metrics"]["fsc_unmasked"])
    assert evaluate(a, a)["status"] == "error"
    hardlink(a, tmp_path / "alias.mrc")
    assert evaluate(a, tmp_path / "alias.mrc")["status"] == "error"


@pytest.mark.parametrize("target", ["half2", "mask"])
@pytest.mark.parametrize("mismatch", ["voxel", "anisotropy", "axes", "start", "origin", "shape"])
def test_mismatched_grids_rejected_before_output(tmp_path, target, mismatch):
    a = volume(tmp_path / "a.mrc")
    b = volume(tmp_path / "b.mrc", seed=20)
    mask = volume(tmp_path / "mask.mrc", seed=30)
    with mrcfile.open(mask, "r+") as m:
        m.data[:] = .5
    bad = b if target == "half2" else mask
    with mrcfile.open(bad, "r+") as f:
        if mismatch == "voxel":
            f.voxel_size = 3.
        elif mismatch == "anisotropy":
            f.voxel_size = (1.5, 1.6, 1.5)
        elif mismatch == "axes":
            f.header.mapc, f.header.mapr = 2, 1
        elif mismatch == "start":
            f.header.nxstart = 1
        elif mismatch == "origin":
            f.header.origin.z = 3.
        else:
            f.set_data(np.zeros((22,)*3, np.float32))
            f.voxel_size = 1.5
    out = tmp_path / "out.mrc"
    for pixel in (None, 1.5):
        assert evaluate(a, b, pixel_size_A=pixel, mask_path=mask, output_sharpened_mrc=out)["status"] == "error"
        assert not out.exists()
    if target == "half2":
        assert evaluate(b, a)["status"] == "error"


def test_pixel_override_for_missing_sampling_and_output_origin(tmp_path):
    a = volume(tmp_path / "a.mrc", pixel=0.)
    b = volume(tmp_path / "b.mrc", pixel=0., seed=20)
    for path in (a, b):
        with mrcfile.open(path, "r+") as f:
            f.header.origin.x = 2.5
            f.header.nystart = 3
    assert evaluate(a, b)["status"] == "error"
    out = tmp_path / "out.mrc"
    assert evaluate(a, b, pixel_size_A=1.5, output_sharpened_mrc=out)["status"] == "ok"
    with mrcfile.open(out) as f:
        assert f.voxel_size.x == 1.5 and f.header.origin.x == 2.5 and f.header.nystart == 3


def test_xpu_detection_selects_a_valid_relion_backend(tmp_path, monkeypatch):
    star = dataset(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "xpu", SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1,
        get_device_name=lambda i: "Test XPU",
        get_device_properties=lambda i: SimpleNamespace(total_memory=12 << 30)), raising=False)
    probe = api.probe_hardware()
    assert probe["recommended_device"] == "xpu:0"
    result = api.run_stage("blind", star, tmp_path / "out")
    assert result["status"] == "dry_run" and result["device"] == "cpu" and result["warnings"]
    assert resolve_devices(None, result["device"]) == (torch.device("cpu"),)
    for kw in (dict(device="xpu:0"), dict(devices="xpu:0,cpu")):
        assert api.run_stage("blind", star, tmp_path / "out", **kw)["status"] == "error"


def test_blind_preflight_does_not_parse_ignored_shifts(tmp_path):
    path = dataset(tmp_path)
    text = path.read_text().replace("loop_", "_rlnImageSize 24\n_rlnOriginXAngst invalid\nloop_")
    path.write_text(text)
    assert not api.audit_star_integrity(path)["passed"]
    assert api.run_stage("blind", path, tmp_path / "out", device="cpu")["status"] == "dry_run"
    assert api.run_stage("refine", path, tmp_path / "out", device="cpu")["status"] == "error"


def test_cli_blocks_cross_half_alias_before_reconstruction(tmp_path):
    from triton_cryoem.relion.cli import main

    path = dataset(tmp_path, ("1@x.mrcs", "1@alias.mrcs"))
    hardlink(tmp_path / "x.mrcs", tmp_path / "alias.mrcs")
    out = tmp_path / "out"
    assert main(["--mode", "reconstruct", "--device", "cpu", "--in_parts", str(path),
                 "--o", str(out)]) == 1
    assert (out / "RELION_JOB_EXIT_FAILURE").is_file()
    assert not list(out.glob("*.mrc"))


def test_stage_arguments_cannot_replace_audited_inputs(tmp_path):
    path = dataset(tmp_path)
    for args in (["--in_parts", "other.star"], ["--mode=blind"], ["--device", "xpu:0"]):
        result = api.run_stage("reconstruct", path, tmp_path / "out", device="cpu", extra_args=args)
        assert result["status"] == "error"
    result = api.run_stage("refine", path, tmp_path / "out", device="cpu", extra_args=["--shift_step", "1"])
    assert result["status"] == "dry_run"
    assert result["command"][-2:] == ["--shift_step", "1"]

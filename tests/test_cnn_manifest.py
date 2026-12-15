"""Manifest validation uses empty markers, never real images or spectra."""

import json
import os

import pytest

from triton_cryoem.legacy.cnn_manifest import read_manifest


@pytest.fixture
def sources(tmp_path):
    for key in ("spectra", "images", "ctf", "noise", "shifts_yx"):
        (tmp_path / f"{key}.npy").touch()
    shared = dict(ctf="ctf.npy", noise="noise.npy", shifts_yx="shifts_yx.npy",
                  pixel_size=1.1, sigma_px=7.)
    return [dict(shared, group="A", split="train", spectra="spectra.npy",
                 shift_unit="px", mass_kda=60., step_px=4, extent_px=32),
            dict(shared, group="B", split="valid", images="images.npy",
                 shift_unit="angstrom", diameter_angstrom=48., score_shell=5,
                 fit_radius=9., global_extent_px=24.)]


def _read(folder, sources):
    path = folder / "manifest.json"
    path.write_text(json.dumps({"sources": sources}), encoding="utf-8")
    return read_manifest(path)


def test_manifest_relative_paths_units_and_metadata(tmp_path, sources):
    sources[1]["ctf"] = str(tmp_path / "ctf.npy")
    entries = _read(tmp_path, sources)
    assert len(entries) == 2
    for source, entry, primary in zip(sources, entries, ("spectra", "images")):
        keys = {primary, "ctf", "noise", "shifts_yx"}
        assert entry["file_signature"].keys() == keys
        for key in keys:
            path = (tmp_path / source[key]).resolve()
            assert entry[key] == str(path)
            assert entry["file_signature"][key] == {"size": 0, "mtime_ns": path.stat().st_mtime_ns}
        for key in source.keys() - keys:
            assert entry[key] == source[key]


@pytest.mark.parametrize("change", [
    {"group": " A "}, {"group": ""}, {"split": "train"}, {"split": "test"},
    {"step_pxx": 4}, {"shift_unit": "nm"}, {"mass_kda": 70.},
    {"spectra": "images.npy"}, {"noise": "absent.npy"}, {"ctf": "bad.npz"},
    {"images": "./spectra.npy"},
])
def test_manifest_invalid_entry(tmp_path, sources, change):
    sources[1].update(change)
    with pytest.raises(ValueError):
        _read(tmp_path, sources)


@pytest.mark.parametrize("key", ["spectra", "mass_kda", "shifts_yx", "pixel_size", "sigma_px"])
def test_manifest_missing_field(tmp_path, sources, key):
    del sources[0][key]
    with pytest.raises(ValueError):
        _read(tmp_path, sources)


def test_manifest_rejects_hardlinked_particle_stacks(tmp_path, sources):
    alias = tmp_path / "alias.npy"
    try:
        os.link(tmp_path / "spectra.npy", alias)
    except OSError as exc:
        pytest.skip(f"hard links unavailable on this volume: {exc}")
    sources[1]["images"] = str(alias)
    with pytest.raises(ValueError, match="duplicate particle"):
        _read(tmp_path, sources)

"""CPU unit tests for the blind EMPIAR-10786 GPCR pipeline. No external data required."""
from __future__ import annotations

import json
import numpy as np
import pytest
import torch

from benchmarks.cryoem import empiar10786_blind_io as io
from triton_cryoem.micelle import diagnose_micelle_spectrum
from triton_cryoem.postprocess import build_half_solvent_mask, compute_gold_standard_wiener_filter
from benchmarks.cryoem import pack_empiar10786_compact as pack


def test_morton_table_and_band_splits():
    tbl = pack.build_gpcr_radial_morton_table(d0=320, r_max=159)
    kx, ky = tbl["kx"], tbl["ky"]
    assert len(kx) == tbl["band_splits"][-1]
    assert np.all((kx > 0) | ((kx == 0) & (ky >= 0)))
    assert np.all(kx * kx + ky * ky <= 159 * 159)
    assert len(np.unique(kx.astype(np.int64) * 320 + ky.astype(np.int64))) == len(kx)
    b0, b1, b2, b3 = tbl["band_splits"]
    assert 0 == b0 < b1 < b2 < b3
    assert tbl["prefix_counts"][62] == b1
    assert tbl["prefix_counts"][94] == b2
    assert tbl["prefix_counts"][159] == b3


def test_blind_io_roundtrip_and_whitelist(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "_TOTAL", 4)
    cache = tmp_path / "compact"
    out = tmp_path / "run"
    cache.mkdir()
    tbl = pack.build_gpcr_radial_morton_table(d0=320, r_max=159)
    borders = tbl["band_splits"]
    band_lens = np.diff(borders).tolist()
    torch.save({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in tbl.items()}, cache / "coord_table.pt")

    rng = np.random.default_rng(10786)
    imgs = rng.normal(size=(4, 320, 320)).astype(np.float32)
    specs = np.fft.rfft2(np.fft.fftshift(-imgs, axes=(-2, -1)), axes=(-2, -1)).astype(np.complex64)
    disk = specs.reshape(4, -1)[:, tbl["flat_rfft_idx"]]

    alloc = 3
    ctf_base = np.array([16000.0, 16400.0, 0.3, 0.01969, 2.7e7, 0.07, 0.835, 0.0, 0.0], dtype=np.float32)
    for h in (0, 1):
        sub = disk[h::2]
        sc_mm = np.memmap(cache / f"half{h}_scales.f32", mode="w+", dtype=np.float32, shape=(alloc, 3))
        for j, w in enumerate(band_lens):
            q, s = pack.quantize_band_np(sub[:, borders[j] : borders[j + 1]])
            mm = np.memmap(cache / f"half{h}_band{j}.i16", mode="w+", dtype=np.int16, shape=(alloc, w, 2))
            mm[:2] = q
            mm.flush()
            del mm
            sc_mm[:2, j] = s
        sc_mm.flush()
        del sc_mm
        # First verify prepare() strictly rejects unexpected/pose metadata keys.
        torch.save(
            {
                "N": 2,
                "row_ids": torch.tensor([h, h + 2], dtype=torch.long),
                "CTF": torch.from_numpy(np.stack([ctf_base, ctf_base])),
                "R_gt_forbidden": torch.eye(3).repeat(2, 1, 1),
            },
            cache / f"half{h}_meta.pt",
        )

    summary = {
        "box_D0": 320,
        "apix": 0.835,
        "n_half0": 2,
        "n_half1": 2,
        "n_total": 4,
        "max_per_half_alloc": alloc,
        "band_lengths": band_lens,
        "band_splits": borders,
        "prefix_counts": {str(k): v for k, v in tbl["prefix_counts"].items()},
    }
    (cache / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="Unexpected metadata keys"):
        io.prepare(cache, out)

    for h in (0, 1):
        torch.save(
            {
                "N": 2,
                "row_ids": torch.tensor([h, h + 2], dtype=torch.long),
                "CTF": torch.from_numpy(np.stack([ctf_base, ctf_base])),
            },
            cache / f"half{h}_meta.pt",
        )

    rec = io.prepare(cache, out)
    assert rec["counts"] == [2, 2]
    assert rec["metadata_whitelist"] == ["N", "CTF", "row_ids"]

    for h in (0, 1):
        st = io.Stream(cache, out, h)
        assert set(st.meta.keys()) == {"N", "CTF", "row_ids"}
        got = st.read_compact_batch(0, 2, borders[-1], torch.device("cpu"))
        exp = torch.from_numpy(disk[h::2])
        rel_err = float((got - exp).norm() / exp.norm())
        assert rel_err < 1e-4

        d128 = io.dense128(st, torch.device("cpu"))
        assert d128.shape == (2, 128, 65)
        assert torch.isfinite(d128).all()
        assert torch.all(d128[:, 0, 0] == 0)


def test_diagnose_micelle_spectrum():
    # Diagnostic radial power ratio should distinguish a boosted 35 A ring from flat white noise.
    rng = torch.Generator().manual_seed(7)
    white = torch.complex(torch.randn(16, 128, 65, generator=rng), torch.randn(16, 128, 65, generator=rng))
    d_white = diagnose_micelle_spectrum(white, fov=267.2)
    assert "micelle_detected" not in d_white
    assert d_white["power_35A_over_8A"] < 2.0

    ky = torch.fft.fftfreq(128) * 128
    yy, xx = torch.meshgrid(ky, torch.arange(65, dtype=ky.dtype), indexing="ij")
    rad = torch.hypot(xx, yy)
    boost = 1.0 + 4.0 * torch.exp(-0.5 * ((rad - 267.2 / 35.0) / 2.0) ** 2)
    mic = white * boost[None, :, :]
    d_mic = diagnose_micelle_spectrum(mic, fov=267.2)
    assert "micelle_detected" not in d_mic
    assert d_mic["power_35A_over_8A"] > d_white["power_35A_over_8A"] * 5.0


def test_per_half_solvent_mask_and_gold_standard_wiener():
    n, apix = 48, 2.5
    rng = np.random.default_rng(10786)
    g = np.arange(n, dtype=np.float32) - n / 2.0
    r = np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    signal = np.exp(-0.5 * (r / 5.5) ** 2).astype(np.float32)
    v1 = signal + 0.05 * rng.normal(size=(n, n, n)).astype(np.float32)
    v2 = signal + 0.05 * rng.normal(size=(n, n, n)).astype(np.float32)

    m1, i1 = build_half_solvent_mask(v1, apix, lp_A=(20.0, 15.0), expand_A=4.0, edge_A=6.0)
    m2, i2 = build_half_solvent_mask(v2, apix, lp_A=(20.0, 15.0), expand_A=4.0, edge_A=6.0)
    assert m1.shape == (n, n, n) and 0.0 <= m1.min() and m1.max() <= 1.0
    assert not i1["sphere_fallback"] and not i2["sphere_fallback"]
    assert 0.01 < i1["mask_fraction"] < 0.5

    w, st = compute_gold_standard_wiener_filter(v1, v2, m1, m2, apix, min_zero_shell=4)
    assert w.shape == (n // 2 + 1,)
    assert np.isfinite(w).all() and w[0] == 1.0 and w.min() >= 0.0 and w.max() <= 1.0
    assert w[-1] == 0.0
    assert st["r_zero"] < n // 2

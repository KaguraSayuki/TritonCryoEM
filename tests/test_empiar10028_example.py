"""Small CPU checks for the Pf80S tutorial. No experimental images or model needed."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.cryoem import empiar10028_blind_io as io
from benchmarks.cryoem import pack_empiar10028_example as example
from triton_cryoem.relion_bridge import parse_star


def test_selection():
    groups = example.selection()
    assert len(groups) == 1076
    for h, n in enumerate((46705, 46691)):
        ids = np.concatenate([rows[h] for _, rows in groups])
        assert len(ids) == n and ids.min() >= 0 and ids.max() < example.STAR_ROWS
    ctf = np.stack([c for c, _ in groups])
    assert ctf.shape == (1076, 9) and np.isfinite(ctf).all()
    assert np.all(ctf[:, 6] == np.float32(1.34))


def test_example_roundtrip(tmp_path, monkeypatch):
    # Four synthetic particles with different STAR, stack, and per-half order.
    monkeypatch.setattr(example, "COUNTS", (2, 2))
    monkeypatch.setattr(example, "ALLOC", 3)
    monkeypatch.setattr(example, "STAR_ROWS", 4)
    monkeypatch.setattr(io, "_TOTAL", 4)
    stack = tmp_path / "Particles" / "test.mrcs"
    stack.parent.mkdir()
    stack.touch()
    text = "data_\nloop_\n_rlnImageName #1\n" + "".join(
        f"{i}@Particles/test.mrcs\n" for i in (2, 4, 3, 1))
    monkeypatch.setattr(example, "read_star", lambda _: parse_star(text))
    images = np.random.default_rng(421).normal(size=(4, 360, 360)).astype(np.float32)
    monkeypatch.setattr(example.mrcfile, "mmap",
                        lambda *args, **kwargs: nullcontext(SimpleNamespace(data=images)))
    ctf = np.array(
        [14000, 14500, 0, .0197, 2e7, .1, 1.34, 0, 0], dtype=np.float32)
    rows = (np.array([3, 1]), np.array([0, 2]))
    cache, out = tmp_path / "compact", tmp_path / "run"
    plan = example.stack_plan(tmp_path, [(ctf, rows)])
    example.pack(plan, cache, device="cpu")
    with pytest.raises(FileExistsError):
        example.pack(plan, cache, device="cpu")
    assert io.prepare(cache, out)["counts"] == [2, 2]
    for h, indices in enumerate(([0, 3], [1, 2])):
        stream = io.Stream(cache, out, h)
        np.testing.assert_array_equal(stream.row_ids.numpy(), rows[h])
        np.testing.assert_array_equal(stream.ctf.numpy(), np.stack([ctf, ctf]))
        x = torch.from_numpy(images[indices])
        expected = torch.fft.rfft2(torch.fft.fftshift(-x, dim=(-2, -1))).flatten(1)
        expected = expected[:, stream.tbl["flat_rfft_idx"].long()]
        actual = stream.read_compact_batch(0, 2, expected.size(1), "cpu")
        assert (actual - expected).norm() / expected.norm() < 1e-4
    with pytest.raises(ValueError, match="duplicate image"):
        example.stack_plan(tmp_path, [(ctf, (rows[0], rows[0]))])

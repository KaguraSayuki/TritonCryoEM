"""CPU-only checks using one train batch and one validation batch."""

import json
import random

import numpy as np
import pytest
import torch
from torch import nn

from triton_cryoem.legacy.cnn_training import fit_cnn


def _batches(epoch):
    assert epoch == 0
    return [(torch.tensor([[1.], [3.]]), torch.ones(2, 1))]


def _step(model, batch):
    assert model.training == torch.is_grad_enabled()
    x, y = batch
    error = model(x) - y
    return error.square().mean(), len(x), {"mae": error.abs().mean()}


def _export(model):
    assert not model.training and not torch.is_grad_enabled()
    return {"weight": model.weight.tolist()}


def _random_values():
    return random.random(), np.random.random(), torch.rand(1).item()


def test_fit_cnn_checkpoint_and_resume(tmp_path):
    options = dict(output_dir=tmp_path, epochs=1, seed=17, lr=.1,
                   run_config={"dataset": "toy"}, export=_export)
    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)
    history = fit_cnn(model, _batches, _batches, _step, **options)
    assert len(history) == 1 and history[0]["epoch"] == 1
    assert history[0]["train"] == {"loss": 1., "mae": 1.}
    assert history[0]["valid"] == pytest.approx({"loss": .65, "mae": .8})
    assert json.loads((tmp_path / "weights.json").read_text()) == {"weight": model.weight.tolist()}
    best = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    assert best["best_loss"] == history[0]["valid"]["loss"]
    assert best["optimizer"]["state"] and best["seed"] == 17
    expected = _random_values()
    restored = nn.Linear(1, 1, bias=False)
    assert fit_cnn(restored, _batches, _batches, _step, resume=True, **options) == history
    assert _random_values() == expected
    torch.testing.assert_close(restored.weight, model.weight)
    assert not restored.training
    with pytest.raises(FileExistsError):
        fit_cnn(model, _batches, _batches, _step, **options)
    with pytest.raises(ValueError, match="mismatch"):
        fit_cnn(nn.Linear(2, 1), _batches, _batches, _step, resume=True, **options)
    options["run_config"] = {"dataset": "other"}
    with pytest.raises(ValueError, match="mismatch"):
        fit_cnn(model, _batches, _batches, _step, resume=True, **options)


def test_fit_cnn_rejects_nonfinite_loss(tmp_path):
    def invalid(model, batch):
        x, _ = batch
        return model(x).mean() * float("nan"), len(x), {}

    with pytest.raises(FloatingPointError, match="loss"):
        fit_cnn(nn.Linear(1, 1), _batches, _batches, invalid, output_dir=tmp_path,
                epochs=1, seed=7, lr=.1, run_config={})
    assert not (tmp_path / "last.pt").exists()
    assert not (tmp_path / "best.pt").exists()

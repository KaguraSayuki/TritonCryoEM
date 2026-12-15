"""Small supervised trainer with epoch-boundary checkpoints."""

import json
import math
import random
import tempfile
from numbers import Integral
from pathlib import Path

import numpy as np
import torch


def _save(path, payload):
    """Write beside the destination so replacement stays on one filesystem."""
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            if path.suffix == ".pt":
                torch.save(payload, stream)
            else:
                stream.write(payload)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _rng_state(device):
    kind, keys, pos, flag, value = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, flag, value),
                cpu=torch.get_rng_state(),
                accelerator=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def _set_rng(device, seed, state=None):
    if state is None:
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
    else:
        random.setstate(state["python"])
        kind, keys, *rest = state["numpy"]
        np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), *rest))
        torch.set_rng_state(state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["accelerator"], device)


def _epoch(model, batches, step, optimizer, max_grad_norm):
    training = optimizer is not None
    model.train(training)
    totals, count = {}, 0
    with torch.set_grad_enabled(training):
        for batch in batches:
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, n, metrics = step(model, batch)
            if not torch.is_tensor(loss) or loss.ndim or not loss.is_floating_point():
                raise ValueError("step must return a scalar floating-point loss")
            if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
                raise ValueError("step must return a positive sample count")
            if "loss" in metrics or not all(isinstance(k, str) for k in metrics):
                raise ValueError("metric names must be strings other than 'loss'")
            values = {"loss": loss, **metrics}
            if count and values.keys() != totals.keys():
                raise ValueError("metric names changed within an epoch")
            count += int(n)
            for key, value in values.items():
                value = value.item() if torch.is_tensor(value) else float(value)
                total = totals.get(key, 0.) + int(n) * value
                if not math.isfinite(total):
                    raise FloatingPointError(f"nonfinite {key}")
                totals[key] = total
            if training:
                loss.backward()
                if not any(p.grad is not None for p in model.parameters()):
                    raise ValueError("training loss is disconnected from the model")
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm,
                                               error_if_nonfinite=True)
                optimizer.step()
    if not count:
        raise ValueError("empty training or validation iterator")
    return {key: value / count for key, value in totals.items()}


def fit_cnn(model, train_batches, valid_batches, step, *, output_dir, epochs, lr,
            seed, run_config, resume=False, device="cpu", export=None, max_grad_norm=5.):
    """Train through total epoch count `epochs`, leaving the last model in eval mode.

    Each factory takes a zero-based epoch index. The step owns batch placement
    and returns a scalar mean loss, sample count and mapping of mean metrics.
    Seed model initialization before calling. For reproducible resumes use
    epoch-indexed batches or the global Python, NumPy and Torch RNGs. Include
    data and step settings in the JSON-compatible run_config.
    """
    if (isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0
            or not math.isfinite(lr) or lr <= 0
            or not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("epochs, lr and max_grad_norm must be positive and finite")
    device = torch.device(device)
    root = Path(output_dir)
    root.mkdir(exist_ok=True, parents=True)
    last, best, weights = (root / name for name in ("last.pt", "best.pt", "weights.json"))
    if not resume and any(p.exists() for p in (last, best, weights)):
        raise FileExistsError(f"training outputs already exist in {root}")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    settings = dict(version=1, seed=seed, lr=lr, max_grad_norm=max_grad_norm,
                    device=str(device), export=export is not None,
                    config=json.loads(json.dumps(run_config, allow_nan=False)),
                    architecture=[(name, type(m).__module__, type(m).__qualname__, m.extra_repr())
                                  for name, m in model.named_modules()],
                    parameters=[(name, tuple(p.shape), str(p.dtype), p.requires_grad)
                                for name, p in model.named_parameters()])
    history = []
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if any(state.get(key) != value for key, value in settings.items()):
            raise ValueError("checkpoint configuration or model mismatch")
        history = state["history"]
        if len(history) != state["epoch"] or epochs < len(history):
            raise ValueError("checkpoint epoch incompatible with requested total")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        _set_rng(device, seed, state["rng"])
        model.eval()
    else:
        _set_rng(device, seed)
    best_loss = min((row["valid"]["loss"] for row in history), default=math.inf)
    for epoch in range(len(history), epochs):
        train = _epoch(model, train_batches(epoch), step, optimizer, max_grad_norm)
        valid = _epoch(model, valid_batches(epoch), step, None, max_grad_norm)
        if not all(torch.isfinite(p).all() for p in model.state_dict().values()
                   if torch.is_tensor(p) and (p.is_floating_point() or p.is_complex())):
            raise FloatingPointError("nonfinite model state")
        history.append(dict(epoch=epoch + 1, train=train, valid=valid))
        improved = valid["loss"] < best_loss
        if improved and export is not None:
            with torch.no_grad():
                payload = json.dumps(export(model), allow_nan=False).encode("utf-8")
        best_loss = min(best_loss, valid["loss"])
        state = dict(**settings, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     epoch=epoch + 1, best_loss=best_loss, history=history, rng=_rng_state(device))
        if improved:
            _save(best, state)
            if export is not None:
                _save(weights, payload)
        _save(last, state)
    return history

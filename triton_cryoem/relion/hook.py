"""Official `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` Fourier Wiener inversion hook."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .star_io import _resolve_input, integer, number, read_mrc, read_star, write_mrc


def external_reconstruct_arrays(
    real,
    imag,
    weight,
    tau2,
    *,
    original_size: int,
    current_size: int,
    padding_factor: float,
    tau2_fudge: float = 1.0,
    device="cpu",
) -> np.ndarray:
    n, current = int(original_size), int(current_size)
    pad, fudge = float(padding_factor), float(tau2_fudge)
    if (
        n < 4
        or n % 2
        or current < 2
        or current % 2
        or current > n
        or not math.isfinite(pad)
        or pad < 1
        or not math.isfinite(fudge)
        or fudge <= 0
    ):
        raise ValueError("Invalid reconstruction sizes, padding, or tau fudge")
    p = int(math.floor(n * pad + 0.5))
    if p % 2:
        raise ValueError("Padded size must be even")
    expected = (p, p, p // 2 + 1)
    arrays = [np.asarray(a) for a in (real, imag, weight)]
    if any(a.shape != expected or not np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Expected finite Fourier dumps of shape {expected}")
    if np.any(arrays[2] < 0):
        raise ValueError("Negative reconstruction weights")
    tau2 = np.asarray(tau2, dtype=np.float64)
    if tau2.shape != (n // 2 + 1,) or not np.isfinite(tau2).all() or np.any(tau2 < 0):
        raise ValueError("Invalid tau^2 spectrum")

    target = torch.device(device)
    re, im, den = [torch.as_tensor(a.copy(), dtype=torch.float32, device=target) for a in arrays]
    numerator = torch.complex(re, im)
    tau = torch.as_tensor(tau2, dtype=torch.float32, device=target)
    q = torch.arange(p, dtype=torch.float32, device=target)
    q = torch.where(q < p // 2, q, q - p)
    x = torch.arange(p // 2 + 1, dtype=torch.float32, device=target)
    radius = torch.sqrt(q[:, None, None].square() + q[None, :, None].square() + x[None, None, :].square())
    shell = torch.floor(radius / pad + 0.5).long()
    tau_grid = tau[shell.clamp(max=n // 2)]
    support_radius = int(math.floor((current // 2) * pad + 0.5))
    valid = (radius <= support_radius) & (shell <= n // 2) & (tau_grid > 0)
    prior = torch.full_like(den, float("inf"))
    prior[valid] = 1.0 / ((pad ** 3) * fudge * tau_grid[valid])
    spectrum = torch.zeros_like(numerator)
    spectrum[valid] = numerator[valid] / (den[valid] + prior[valid])

    volume = torch.fft.irfftn(spectrum, s=(p, p, p), norm="forward")
    volume = torch.fft.fftshift(volume)
    begin = (p - n) // 2
    volume = volume[begin : begin + n, begin : begin + n, begin : begin + n] / ((pad ** 3) * n)

    coordinate = torch.arange(n, device=target) - n // 2
    r = torch.sqrt(
        coordinate[:, None, None].float().square()
        + coordinate[None, :, None].float().square()
        + coordinate[None, None, :].float().square()
    )
    volume = volume / torch.sinc(r / (pad * n)).square()
    if not bool(torch.isfinite(volume).all()):
        raise ValueError("External reconstruction produced nonfinite values")
    return volume.cpu().numpy().astype(np.float32, copy=False)


def run_external_reconstruct(path, device) -> Path:
    blocks = {block.name: block for block in read_star(path)}
    try:
        general = blocks["external_reconstruct_general"].values
        tau_block = blocks["external_reconstruct_tau2"]
    except KeyError as exc:
        raise ValueError("Missing official external reconstruction block") from exc
    if integer(general, "_rlnReferenceDimensionality", 3) != 3:
        raise ValueError("Only 3-D SPA references are supported")
    if integer(general, "_rlnDataDimensionality", 2) != 2:
        raise ValueError("Only reconstruction from 2-D particles is supported")
    n = integer(general, "_rlnOriginalImageSize")
    tau_loops = [loop for loop in tau_block.loops if "_rlnReferenceTau2" in loop.columns]
    if len(tau_loops) != 1:
        raise ValueError("Expected one tau^2 spectrum loop")
    tau = np.full(n // 2 + 1, np.nan)
    for row in tau_loops[0].rows:
        index = integer(row, "_rlnSpectralIndex")
        if not 0 <= index < len(tau) or np.isfinite(tau[index]):
            raise ValueError("Duplicate or invalid tau^2 shell")
        tau[index] = number(row, "_rlnReferenceTau2")
    if not np.isfinite(tau).all():
        raise ValueError("Tau^2 spectrum must cover every original-box shell")

    star_path = Path(path)
    keys = ("_rlnExtReconsDataReal", "_rlnExtReconsDataImag", "_rlnExtReconsWeight")
    try:
        inputs = [_resolve_input(general[key], star_path) for key in keys]
        raw_output = Path(general["_rlnExtReconsResult"])
    except KeyError as exc:
        raise ValueError("Missing official external reconstruction filename") from exc
    if raw_output.is_absolute():
        output = raw_output
    elif raw_output.parent == Path(".") or raw_output.parent.exists():
        output = raw_output
    else:
        output = star_path.resolve().parent / raw_output
    if output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("Hook output would overwrite an input dump")
    arrays = [read_mrc(filename)[0] for filename in inputs]
    result = external_reconstruct_arrays(
        *arrays,
        tau,
        original_size=n,
        current_size=integer(general, "_rlnCurrentImageSize"),
        padding_factor=number(general, "_rlnPaddingFactor"),
        tau2_fudge=number(general, "_rlnTau2FudgeFactor", 1.0),
        device=device,
    )
    pixel = number(general, "_rlnPixelSize")
    if pixel <= 0:
        raise ValueError("Invalid hook pixel size")
    write_mrc(output, result, pixel)
    return output

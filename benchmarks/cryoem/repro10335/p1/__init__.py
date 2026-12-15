"""Figure 2, Phase 1. Estimate the initial C1 map and test for D2 symmetry."""

from pathlib import Path

import numpy as np

from .. import JITTER as JITTER, P1 as RUN

N = 11_402
INPUTS = {
    "spectra.npy": ((N, 128, 65), np.complex64),
    "ctf.npy": ((N, 9), np.float32),
    "math_v3/noise_regression.npy": ((65,), np.float32),
    "math_v3/signal_prior_regression.npy": ((65,), np.float32),
}


def load_inputs(source: Path):
    """Open only the four observations needed by Phase 1, without pose or shift labels."""
    arrays = []
    for name, (shape, dtype) in INPUTS.items():
        path = source / name
        a = np.load(path, mmap_mode="c", allow_pickle=False)
        if a.shape != shape or a.dtype != dtype:
            raise ValueError(f"Expected {shape}, {np.dtype(dtype)} in {path}")
        if name != "spectra.npy" and not np.isfinite(a).all():
            raise ValueError(f"Nonfinite entries in {path}")
        if name.startswith("math_v3/") and (a <= 0).any():
            raise ValueError(f"Expected positive spectral variances in {path}")
        arrays.append(a)
    return arrays

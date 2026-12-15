"""EMPIAR-10335 Phase 2 with four translation peaks through pass four."""
from __future__ import annotations

import json
from pathlib import Path

from .. import paths

# Radius in Fourier shells, directions before D2 reduction, translation step (px).
FOV = 128 * 1.072
SCHEDULE = (
    (FOV / 6, 4096, 1.5),
    (FOV / 6, 4096, 1.0),
    (30.0, 4096, 1.0),
    (36.0, 8192, 0.75),
    (44.0, 8192, 0.5),
    (FOV / 2.7, 8192, 0.5),
)


class Paths:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        folders = paths(self.root)
        self.jitter = folders["prepare"] / "jittered"
        self.halves = self.root / "blind" / "half_ids.npy"
        self.phase1 = folders["p1"]
        self.source = self.phase1 / "phase1_600.pt"
        self.output = folders["p2"]

    def validate(self):
        """Check the input contract without opening particle arrays or GPU checkpoints."""
        for path in (
            self.source, self.phase1 / "screen360.json", self.halves,
            self.jitter / "spectra.npy", self.jitter / "ctf.npy",
            self.jitter / "math_v3" / "noise_regression.npy",
            self.jitter / "math_v3" / "signal_prior_regression.npy",
        ):
            if not path.is_file():
                raise FileNotFoundError(path)
        for step in (420, 480):
            path = self.phase1 / f"verify{step}.json"
            if path.is_file():
                record = json.loads(path.read_text(encoding="utf-8-sig"))
                if record.get("passed") is True and record.get("selected_group") == "D2":
                    if record.get("t") != step or "map_group" not in record:
                        raise ValueError(f"Incomplete Phase 1 symmetry verification in {path}")
                    return record
        raise ValueError("Phase 1 did not verify D2 at step 420 or 480. Cannot inherit D2.")

    def require_fresh_output(self):
        if self.output.exists():
            raise FileExistsError(f"Phase 2 output already exists: {self.output}")

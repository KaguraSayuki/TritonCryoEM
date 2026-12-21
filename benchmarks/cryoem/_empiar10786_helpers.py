"""CLI argument parsing, audit-hook guard, checkpoint IO, progress reporting, and Stage 0 policy for EMPIAR-10786."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

RADII = (9, 9, 12, 15, 18, 21, 24, 24, 24, 24)
GAUGE_EPOCHS = RADII.index(max(RADII))
MAX_UPDATES = len(RADII) - 2
CC_POLICY = dict(median=0.995, p10=0.985, minimum=0.970, consecutive=2, min_updates=5)
MASS_KDA = 185.0  # ~135 kDa GPCR-G-protein complex + ~50 kDa LMNG/GDN/CHS micelle envelope


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    g = p.add_mutually_exclusive_group()
    for name in ("prepare", "resume", "probe", "stage0-only"):
        g.add_argument("--" + name, action="store_true")
    p.add_argument("--subset", type=int, default=None, help="Per-half particle count for Stage 0 pilot")
    p.add_argument("--pilot", action="store_true", help="Allow preparing/running against pilot_summary.json")
    p.add_argument("--only-half", type=int, choices=(1, 2), default=None, help="Optional single half for Stage 0 pilot")
    p.add_argument("--classes", type=int, default=32)
    p.add_argument("--mass-kda", type=float, default=MASS_KDA)
    p.add_argument("--phase1-q", type=int, choices=(9, 49), default=9)
    p.add_argument("--phase1-max-shell", type=int, choices=(16, 20), default=20)
    p.add_argument("--stage0-auto-freeze", nargs="?", const=2, type=int, choices=(1, 2), default=None)
    p.add_argument(
        "--micelle",
        choices=("off", "on"),
        default="off",
        help="16-50 A Rank-5 annular micelle deflation Pi_n (off/on; enable explicitly for detergent-solubilized samples)",
    )
    return p.parse_args()


def guard(cache: Path):
    cache_norm = os.path.normcase(str(cache.resolve()))

    def audit(event, args_ev):
        if event not in ("open", "os.listdir", "os.scandir") or not args_ev:
            return
        if not isinstance(args_ev[0], (str, bytes, os.PathLike)):
            return
        name = os.path.normcase(os.path.abspath(os.fsdecode(args_ev[0])))
        leaf = os.path.basename(name)
        if os.path.dirname(name) == cache_norm and not (
            (leaf.startswith(("half0_band", "half1_band")) and leaf.endswith(".i16"))
            or leaf in ("half0_scales.f32", "half1_scales.f32")
        ):
            raise PermissionError("Non-spectrum compact data denied: " + leaf)
        path = name.replace("\\", "/").lower()
        forbidden = (
            "/empiar10786_gpcr/",
            "/oracle_ground_truth/",
            "/triton_cryoem_data/reference/",
            "emd_24572",
            "emd-24572",
            "7rmi",
            "7p00",
            "gpcr_ablation",
            "gpcr_10786_half",
            "report_gpcr_10786",
        )
        if any(s in path for s in forbidden) or path.endswith(".star"):
            raise PermissionError("Prior/reference GPCR data denied: " + leaf)

    sys.addaudithook(audit)


def atomic(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    for _ in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.04)
    tmp.replace(path)


def save(path: Path, obj):
    import torch
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path: Path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Paused(Exception):
    pass


class Progress:
    def __init__(self, out_dir: Path):
        self.out = out_dir
        self.start = time.time()
        self.last = 0.0
        self.last_fsc = None
        self.peak = 0.0
        self.data = {}

    def send(self, phase, detail, done=0, total=1, *, now=False, status="running", error=None):
        if status == "running" and (self.out / "STOP").exists():
            raise Paused("STOP")
        t = time.time()
        if not now and done < total and self.last > t - 1.0:
            return
        self.last = t
        _torch = sys.modules.get("torch")
        if _torch is not None and _torch.cuda.is_initialized():
            self.peak = max(self.peak, _torch.cuda.max_memory_allocated() / 2 ** 30)
        self.data = dict(
            phase=phase,
            detail=detail,
            done=int(done),
            total=int(total),
            time=t,
            elapsed=round(t - self.start, 2),
            peak_gib=round(self.peak, 3),
            last_fsc=self.last_fsc,
            status=status,
            error=error,
        )
        atomic(self.out / "progress.json", self.data)

    def preview(self, slices, filename: str = "preview.png"):
        from PIL import Image, ImageOps

        x = np.concatenate(slices, axis=1)
        lo, hi = np.percentile(x, [0.25, 99.75])
        img = Image.fromarray(np.clip((x - lo) * (255 / max(hi - lo, 1e-20)), 0, 255).astype("uint8"))
        img = ImageOps.contain(img, (1024, 512))
        tmp = self.out / (filename + ".tmp")
        img.save(tmp, format="PNG")
        try:
            tmp.replace(self.out / filename)
        except PermissionError:
            pass

    def showmap(self, x, filename: str = "preview.png"):
        c = len(x) // 2
        self.preview([x[c], x[:, c], x[:, :, c]], filename=filename)




def template_cc(previous, current):
    if previous.shape != current.shape or current.ndim != 3 or len(current) == 0:
        raise ValueError("Expected matching class stacks")

    def centered(x):
        v = np.array(x, dtype=np.float64, copy=True).reshape(len(x), -1)
        v -= v.mean(axis=1, keepdims=True)
        return v

    a, b = centered(previous), centered(current)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cc = np.divide(np.einsum("ij,ij->i", a, b), denom, out=np.zeros_like(denom), where=denom > 0).clip(-1, 1)
    return dict(
        median=float(np.median(cc)),
        p10=float(np.quantile(cc, 0.1)),
        minimum=float(cc.min()),
        per_class=cc.tolist(),
    )


def stage0_plan(history, auto_freeze):
    if auto_freeze is None:
        return MAX_UPDATES, len(RADII)
    streak = 0
    for i, row in enumerate(history[:MAX_UPDATES], 1):
        cc = row.get("template_cc")
        stable = (
            i > 1
            and not row.get("frozen")
            and cc is not None
            and all(cc[k] >= CC_POLICY[k] for k in ("median", "p10", "minimum"))
        )
        streak = streak + 1 if stable else 0
        if i >= CC_POLICY["min_updates"] and streak >= CC_POLICY["consecutive"]:
            return i, i + auto_freeze
    return MAX_UPDATES, MAX_UPDATES + auto_freeze


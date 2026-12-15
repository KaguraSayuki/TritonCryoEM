"""Scope the benchmark's scoring and dispatch checks to the six global passes."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import os
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch

from benchmarks.cryoem import empiar10335_fused_refine as refine
from benchmarks.cryoem.run_empiar10335_fused_blind import D, Timer, fourier, jsave, real
from triton_cryoem import _mstep, _polar_shift_wmma as wmma, polar_ring_fft as polar


class Monitor(Timer):
    """Track the measured operators and write previews outside the M-step timer."""

    def __init__(self, output):
        super().__init__()
        self.out = output
        self.started = time.monotonic()
        self.status = dict(pid=os.getpid(), stage="loading", symmetry="D2", cycle=0, half=0,
                           n=0, total=0, cutoff=6.0, frame=0, kind="seed", frame_n=0)
        self.counts = dict(shift_wmma=0, fold_energy=0)
        self.dispatch = {}
        self.last = 0.0
        self.group = None

    @property
    def tag(self):
        return self.status["cycle"], self.status["half"]

    def report(self, **changes):
        self.status.update(changes)
        self.status.update(seconds=round(time.monotonic() - self.started),
                           peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        for attempt in range(8):
            try:
                jsave(self.out / "progress.json", self.status)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(.05)

    def render(self, volume, kind, n):
        array = real(volume).detach().cpu().numpy()
        if not np.isfinite(array).all() or not np.any(array):
            raise ArithmeticError("Invalid reconstruction")
        canvas = Image.new("RGB", (3 * 240, 2 * 262), (16, 23, 33))
        draw = ImageDraw.Draw(canvas)
        for j, axis in enumerate("ZYX"):
            for i, image in enumerate((np.take(array, D // 2, axis=j), array.sum(axis=j))):
                lo, hi = np.percentile(image, [.2, 99.9])
                tile = Image.fromarray(np.clip((image - lo) * (255 / max(hi - lo, 1e-20)), 0, 255).astype("uint8"))
                x, y = 240 * j, 262 * i
                canvas.paste(tile.resize((236, 236), Image.Resampling.BICUBIC), (x + 2, y + 24))
                draw.text((x + 120, y + 12), axis + (" / projection" if i else " / central slice"),
                          anchor="mm", fill="#c1dcf6")
        tmp = self.out / "frame.tmp"
        canvas.save(tmp, format="PNG")
        for _ in range(8):
            try:
                tmp.replace(self.out / "preview.png")
                self.status.update(frame=self.status["frame"] + 1, kind=kind, frame_n=n)
                return
            except PermissionError:
                time.sleep(.05)

    def section(self, name):
        if name == "global_soft_mstep_source_whitening":
            # The reference driver exposes timing sections but no preview callback.
            # Read its current batch before the timed step, never modify its state.
            live = sys._getframe(1).f_locals
            return self.monitor(live["acc"], live["other"], live["tau"], live["radius"],
                                live["lo"] + len(live["ix"]), live["summary"])
        return super().section(name)

    @contextmanager
    def monitor(self, acc, other, tau, radius, n, summary):
        with super().section("global_soft_mstep_source_whitening"):
            yield
        if (n == self.status["total"] or time.monotonic() - self.last >= 15
                or self.status["n"] == 0 or n - self.status["frame_n"] >= 512):
            estimate = refine._wiener(acc, tau, radius, group=self.group, second=other)
            self.render(estimate[0] if other is not None else estimate, "partial", n)
            self.last = time.monotonic()
        mass = float(summary.captured_mass.median())
        if not np.isfinite(mass):
            raise ArithmeticError("Nonfinite posterior")
        self.report(n=n, mass=mass)
        if (self.out / "STOP").exists():
            raise RuntimeError("Local stop requested")


@contextmanager
def operators(monitor):
    """Use the recorded E-step mask, Top16 scoring and FP64 scatter, rejecting fallbacks."""
    native_shift = wmma.prepare_shifted_cross
    native_product = polar._cartesian_polar_products
    native_m = _mstep.global_mstep
    backproject = refine._global_backproject
    counts = monitor.counts

    def tiled_shift(*args, **kwargs):
        result = native_shift(*args, tiled=True, **kwargs)
        if not result or args[2].n_rings > 128:
            raise RuntimeError("Shift WMMA v2 fallback")
        counts["shift_wmma"] += 1
        return result

    def energy_product(c, w, fold_energy):
        cross, energy = native_product(c, w, fold_energy)
        if not fold_energy or energy.shape[-1] != 128 or energy.dtype != torch.float64:
            raise RuntimeError("Folded energy fallback")
        counts["fold_energy"] += 1
        return cross, energy

    class RowScorer(refine.PolarRingScorer):
        def __init__(self, volume, *args, **kwargs):
            # Only the E-step reference receives this 32–42 px cosine taper.
            window = refine.box_outer_window(D, ndim=3, inner_fraction=32 / 64,
                                              outer_fraction=42 / 64, device=volume.device)
            super().__init__(fourier(real(volume) * window), *args, **kwargs)
            info = self.view_search
            if not info or info["orbit_size"] != 4 or info["views"] != len(self.base_rotations):
                raise RuntimeError(f"Expected D2 fundamental-domain search, got {info}")
            monitor.report(views=info["views"], full_views=info["full_views"], orbit=info["orbit_size"],
                           view_mode=info["mode"], relative_error=info["relative_error"])

        def prepare_observations(self, *args, **kwargs):
            before = counts.copy()
            result = super().prepare_observations(*args, fold_energy=True, **kwargs)
            if not self.use_fused_builder or any(counts[k] != before[k] + 1 for k in before):
                raise RuntimeError("Expected fused builder, shift WMMA v2 and energy fold")
            return result

        def score_online_lse(self, *args, **kwargs):
            if kwargs["topk"] != 16 or kwargs.get("gumbel_seed") is not None:
                raise RuntimeError("Expected deterministic Top16 scoring")
            kwargs.update(row_topk_group=8, mirror_cosine=True, quadrant_synthesis=False,
                          return_diagnostics=True)
            summary, diag = super().score_online_lse(*args, **kwargs)
            if (not diag["mirror_cosine"] or diag["row_topk_group"] <= 0
                    or not diag["fused_dft_online"] or diag["gumbel_sampling"]):
                raise RuntimeError("Row Top16 dispatch failed")
            if monitor.status["n"] == 0:
                diag.update(views=len(self.base_rotations), view_search=self.view_search,
                            shift_wmma_v2=True, fold_energy=True, fused_builder=self.use_fused_builder,
                            marginals=kwargs.get("return_pose_marginals", False))
                jsave(monitor.out / ("dispatch_%d_half%d.json" % monitor.tag), diag)
            return summary

    def tracked(acc, images, ct, rotations, shifts, posterior, precision, radius, method):
        if method != "scatter64" or acc.mode != "fp64" or posterior.shape[1] != 16:
            raise RuntimeError("Wrong M dispatch")
        result = native_m(acc, images, ct, rotations, shifts, posterior, precision, radius, method)
        rec = monitor.dispatch.setdefault(monitor.tag, dict(
            method=method, mode=acc.mode, batches=0, particles=0, radius=radius))
        rec["batches"] += 1
        rec["particles"] += len(images)
        return result

    def checked(acc, images, ct, rotations, shifts, posterior, precision, radius, *, method):
        before = monitor.dispatch.get(monitor.tag, {}).get("particles", 0)
        result = backproject(acc, images, ct, rotations, shifts, posterior, precision, radius, method=method)
        if monitor.dispatch.get(monitor.tag, {}).get("particles", 0) != before + len(images):
            raise RuntimeError("Fallback to legacy M")
        return result

    with ExitStack() as stack:
        for obj, name, replacement in (
            (wmma, "prepare_shifted_cross", tiled_shift),
            (polar, "_cartesian_polar_products", energy_product),
            (refine, "PolarRingScorer", RowScorer),
            (_mstep, "global_mstep", tracked),
            (refine, "_global_backproject", checked),
            (refine, "OUT", monitor.out),
        ):
            stack.enter_context(patch.object(obj, name, replacement))
        yield

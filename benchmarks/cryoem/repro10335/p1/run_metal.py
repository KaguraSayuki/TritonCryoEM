"""Run the EMPIAR-10335 Q49 Phase 1 on one Apple GPU.

Reuse the ROCm runner's quadrature, launch schedule, prior, regularization and
D2 switch. Keep scalar decisions, shell priors and the 3-D optimizer on CPU.
The Metal path has a different random stream and FP32 contraction order.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch

from .. import guard_evaluation
from . import early_d2 as ed, load_inputs, metal
from triton_cryoem.polar_symmetry import polar_view_bank
from triton_cryoem.polar_template_builder import active_polar_grid


def _mps(x):
    return x.contiguous().to("mps")


def _checkpoint(path, **payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _portable_screen(screen):
    """Save detector arrays as plain numbers for weights_only checkpoint loading."""
    if screen is None:
        return None
    return json.loads(json.dumps(screen, allow_nan=False, default=lambda x: x.tolist()))


def check_step(volume, obs, cp, coords, shell, noise, rot, post, ht, shifts, result):
    """Compare a common pair of particles to the unmodified CPU conditional adjoint."""
    from ...jitter4 import conditional

    small = (volume, obs[:2], cp[:2], coords, shell, noise, rot[:2], post[:2], ht[:2], shifts[:2])
    exact = conditional.accumulate(*small)
    gpu = metal.accumulate(*(_mps(x) for x in small))
    err = [float((a-b.cpu()).norm()/a.norm().clamp_min(1e-12)) for a, b in zip(exact, gpu)]
    if not all(math.isfinite(x) and x < .005 for x in err):
        raise ArithmeticError(f"Conditional adjoint check failed {err}")
    if not all(torch.isfinite(x).all() for x in result):
        raise ArithmeticError("Nonfinite batch statistics")
    return dict(gradient=err[0], diagonal=err[1], noise=err[2])


@torch.no_grad()
def run(source, out, seed, *, stop=600, resume=False):
    # The reconstruction modules install a process-wide blind guard.
    # Load them in the fit worker before opening any input.
    from benchmarks.cryoem import empiar10335_fused_refine as ref
    from . import runner as p1

    if not torch.backends.mps.is_available():
        raise RuntimeError("An accessible Apple GPU is required")
    if not 1 <= stop <= p1.STEPS:
        raise ValueError("Invalid step limit")
    obs, cp, noise, tau = map(torch.from_numpy, load_inputs(source))
    n, d, k = len(obs), p1.D, p1.K
    out.mkdir(parents=True, exist_ok=resume)
    start = time.perf_counter()
    axis = torch.arange(-9.75, 10., .5)
    freq = torch.fft.fftfreq(d)*d
    shell = (freq[:, None, None]**2 + freq[None, :, None]**2 +
             torch.arange(65)**2).sqrt().round().long().clamp_max(64)
    prior = 1/(n*tau[shell])
    window = p1.box_outer_window(d, ndim=3, device="cpu")
    window_e = p1.box_outer_window(d, ndim=3, inner_fraction=.5, outer_fraction=42/64, device="cpu")
    gen = torch.Generator().manual_seed(seed)
    rng = torch.Generator(device="mps").manual_seed(2*seed)
    checkpoint = out/"resume.pt"
    config = dict(seed=seed, source=str(source.resolve()), method="polar-q49-ht15",
                  batch=p1.BATCH, n=n, views=p1.SCHEDULE, steps=p1.STEPS)
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config or not state["step"] < stop:
            raise ValueError("Mismatched or completed run")
        gen.set_state(state["order_rng"])
        rng.set_state(state["pose_rng"])
        (volume, moment, metric, noise, order, cursor, mass, seen, estimate, assigned_r,
         assigned_s, group, switched, history, screen) = state["params"]
        t0 = state["step"]
        start -= history[-1]["seconds"]
        cache = None
        if state["cache"] is not None:
            cache = ed.CachedPoses(n, k, "cpu")
            vars(cache).update(state["cache"])
        del state
    else:
        p1._save(out, "config.json", config)
        mass = p1.initial_proposal(out, obs, cp, noise, axis)
        volume = torch.fft.rfftn(torch.randn((d,)*3, generator=gen)*(.05/math.sqrt(d**3)))
        moment, metric = torch.zeros_like(volume), torch.zeros_like(volume.real)
        order = torch.randperm(n, generator=gen)
        seen = torch.zeros(n, dtype=torch.long)
        estimate = torch.zeros(n, 2)
        assigned_r = torch.eye(3).repeat(n, 1, 1)
        assigned_s = torch.zeros(n, 2)
        group = cache = screen = None
        switched = t0 = cursor = 0
        history = []
    for step in range(t0, stop):
        t = step + 1
        if (out/"STOP").exists():
            raise SystemExit("Stopped at user request")
        if t == ed.POLICY["min_cache_step"]:
            cache = ed.CachedPoses(n, k, "cpu")
        if step == ed.POLICY["screen"]:
            screen = ed.screen(volume)
            p1._save(out, "screen360.json", screen)
        if step in ed.POLICY["verify"] and group is None:
            if ed.accepted(screen):
                checked, bundle = ed.verify(volume, screen, step, 20)
            else:
                checked = dict(t=step, passed=False, reason="D2 failed the automatic screen")
                bundle = None
            if bundle is not None:
                volume, group, frame, center = bundle
                checked["transport"] = cache.transport(frame, center, assigned_r, assigned_s,
                                                       estimate, mass, axis)
                moment.zero_()
                metric.zero_()
                switched = step
            p1._save(out, f"verify{step}.json", checked)
            if group is not None or step == ed.POLICY["verify"][-1]:
                cache = None
        if step == t0 or step % 120 == 0:
            bucket, views = p1.SCHEDULE[step//120]
            radius = min(bucket, d*p1.PIXEL/6)
            grid = p1.PolarRingGrid(d, radius=bucket, n_rings=2*bucket, bandlimit=63, n_phi=256)
            grid = active_polar_grid(grid, radius)
            full = grid.fibonacci_frames(views)
            coords = p1.fourier_coordinates(d, radius)
            csh = coords.float().norm(dim=-1).round().long()
            counts = torch.bincount(csh, minlength=65).float()
            active = counts > 0
            active[0] = False
        if cursor >= n:
            cursor = 0
            order = torch.randperm(n, generator=gen)
        ids = order[cursor:cursor+p1.BATCH]
        b = len(ids)
        cursor += b
        raw, ct = obs[ids], cp[ids]
        shifts, lp = p1.cond.make_grid(mass[ids], axis)
        template = p1.fft(p1.real(volume)*window_e)
        bank = None
        if group is not None:
            bank, _ = polar_view_bank(template, group, views)
        if bank is None:
            bank = full
        y, c, s, var = map(_mps, (raw, ct, shifts, noise))
        rot, post, ht = metal.sample(_mps(template), y, c, s, _mps(lp), var, _mps(bank), grid, rng)
        normal = ht/ht.sum(1, keepdim=True)
        if cache is not None:
            cache.put(ids, rot, shifts, normal, post)
        marginal = (normal[:, :, None]*post).sum(1)
        estimate[ids] = (shifts*marginal[:, :, None]).sum(1)
        density = torch.exp(-.5*((shifts[:, :, :, None]-axis)/1.35)**2)
        mass[ids] = (marginal[:, :, None, None]*density).sum(1)
        seen[ids] += 1
        assigned_r[ids] = rot[:, 0]
        assigned_s[ids] = (post[:, :1] @ shifts).squeeze(1)
        result = metal.accumulate(_mps(volume), y, c, _mps(coords), _mps(csh), var,
                                  _mps(rot), _mps(post), _mps(ht), s)
        gn, gd, power = [x.cpu() for x in result]
        if step % 120 == 0:
            errors = check_step(volume, raw, ct, coords, csh, noise, rot, post, ht, shifts, result)
            p1._save(out, f"validation_{bucket}.json", errors)
        if group is not None:
            gn, gd = ref._symmetrize_statistics(gn, gd, group, radius)
        moment = .9*moment + .1*gn
        metric = .9*metric + .1*gd
        bias = 1 - .9**(t-switched)
        volume = p1.regularized_gradient_step(
            volume, moment/bias, metric/bias, prior, rate=.35*(1+step/120)**(-.6))
        volume = p1.strict_lowpass(p1.fft(p1.real(p1.strict_lowpass(volume, radius))*window), radius)
        sums = torch.zeros(65).scatter_add_(0, csh, power)
        noise[active] = ((1-b/n)*noise[active] + b/n*sums[active]/counts[active]).clamp_min(.01)
        norm = float(volume.norm())
        if not math.isfinite(norm) or norm == 0 or not torch.isfinite(normal).all():
            raise ArithmeticError(f"Invalid density or weights at step {t}")
        elapsed = time.perf_counter()-start
        sym = "C1" if group is None else "D2"
        history.append(dict(step=t, batch=b, seconds=elapsed, radius=radius, views=len(bank),
                            symmetry=sym, ht=float(ht.sum(1).mean()), norm=norm,
                            ess=float(normal.square().sum(1).reciprocal().median())))
        if t == 1 or t%20 == 0 or t == stop:
            p1._save(out, "trajectory.json", history)
            print(f"{seed} step {t} {sym} views {len(bank)} elapsed {elapsed:.2f}s "
                  f"norm {norm:.4g} HT {history[-1]['ht']:.5g}", flush=True)
        if t%120 == 0 or t == stop:
            if t in (360, 480, 600):
                _checkpoint(out/f"phase1_{t:03d}.pt", V=volume, R=assigned_r, S=assigned_s,
                            S_mean=estimate, visits=seen, step=t, symmetry=sym, switched_after=switched)
            if t < p1.STEPS:
                _checkpoint(checkpoint, config=config, step=t, pose_rng=rng.get_state(),
                            order_rng=gen.get_state(), cache=vars(cache) if cache is not None else None,
                            params=(volume, moment, metric, noise, order, cursor, mass, seen, estimate,
                                    assigned_r, assigned_s, group, switched, history, _portable_screen(screen)))
    if stop == p1.STEPS:
        if seen.min() < 1:
            raise ArithmeticError("Incomplete coverage")
        p1._save(out, "summary.json", dict(seed=seed, steps=stop, elapsed_s=elapsed,
                                         switched_after=switched, symmetry=sym, visits_min=int(seen.min())))
        checkpoint.unlink(missing_ok=True)


def main():
    from . import runner as p1

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=p1.SEED)
    parser.add_argument("--stop", type=int, default=p1.STEPS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(guard_evaluation)
    torch.set_num_threads(3)
    run(args.source, args.out, args.seed, stop=args.stop, resume=args.resume)


if __name__ == "__main__":
    main()

"""EMPIAR-10335 Phase 1 with adaptive Q49 shifts, HT gradients and a gated D2 switch."""

from argparse import Namespace
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import json
import math
import os
import time

import mrcfile
import numpy as np
from PIL import Image
import torch

from benchmarks.cryoem.jitter4 import conditional as cond
from benchmarks.cryoem.jitter4.conditional import D, K, Q
from triton_cryoem.ab_initio import _gradient, evaluate_ctf, fourier_coordinates, project_fourier
from triton_cryoem.bayesian import regularized_gradient_step, strict_lowpass
from triton_cryoem.blind_diagnostics import morphology, convergence_gate
from triton_cryoem.class2d import box_outer_window
from triton_cryoem.coarse_center import fit_coarse_filter
from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer

from . import early_d2 as ed

BATCH, STEPS, SEED = 128, 600, 10335061
SCHEDULE = ((8, 512), (12, 1024), (16, 2048), (20, 3072), (24, 4096))
PIXEL = 1.072


def _save(out, name, payload):
    dst = out / name
    tmp = dst.with_suffix(".writing")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                              default=lambda x: x.tolist()), encoding="utf8")
    for attempt in range(12):
        try:
            tmp.replace(dst)
            return
        except PermissionError:
            time.sleep(.06)
    tmp.replace(dst)


def real(v):
    return torch.fft.fftshift(torch.fft.irfftn(v, s=(D,)*3))


def fft(x):
    return torch.fft.rfftn(torch.fft.ifftshift(x))


def preview(out, volume, t):
    x = real(volume).cpu().numpy()

    def tile(y):
        lo, hi = np.percentile(y, [.25, 99.75])
        return ((y-lo)*255/max(1e-12, hi-lo)).clip(0, 255).astype("uint8")

    slices = np.hstack([tile(np.take(x, D//2, axis=j)) for j in range(3)])
    projections = np.hstack([tile(x.sum(j)) for j in range(3)])
    im = Image.fromarray(np.vstack([slices, projections]))
    im.save(out / f"preview_{t:03d}.png")
    im.save(out / "pending.png")
    for attempt in range(10):
        try:
            (out / "pending.png").replace(out / "live.png")
            break
        except PermissionError:
            time.sleep(.05)
    if t % 60 == 0:
        with mrcfile.new(str(out / f"phase1_{t:03d}.mrc"), overwrite=True) as m:
            m.set_data(x)
            m.voxel_size = PIXEL
        metrics = morphology(x, .98*D/2)
        _save(out, f"morphology_{t:03d}.json", dict(metrics=metrics, gate=convergence_gate(metrics)))


@contextmanager
def _count_dispatch():
    """Count the actual kernel launches and restore all hooks when the driver exits."""
    from triton_cryoem import _mstep as ms

    dispatch = Counter()
    coeff, gradient = cond._quadrant_coefficients, ms.ht_gradient
    kernels = {name: getattr(ms, name) for name in ("_ht_tables", "_ht_axes", "_ht_combine")}

    def watchcoef(dynamic, bank, vlo, vhi, storage, *, shift_contiguous=False):
        result = coeff(dynamic, bank, vlo, vhi, storage, shift_contiguous=shift_contiguous)
        dispatch["coef_" + storage + ("_by_shift" if shift_contiguous else "_by_view")] += 1
        return result

    def watchgrad(*a, **kw):
        result = gradient(*a, **kw)
        dispatch["grad_" + kw.get("method", "auto")] += 1
        return result

    class CountKernel:
        def __init__(self, kernel, name):
            self.kernel, self.name = kernel, name

        def __getitem__(self, grid):
            call = self.kernel[grid]

            def counted(*a, **kw):
                result = call(*a, **kw)
                dispatch[self.name] += 1
                return result

            return counted

    try:
        cond._quadrant_coefficients, ms.ht_gradient = watchcoef, watchgrad
        for name, kernel in kernels.items():
            setattr(ms, name, CountKernel(kernel, name))
        yield dispatch
    finally:
        cond._quadrant_coefficients, ms.ht_gradient = coeff, gradient
        for name, kernel in kernels.items():
            setattr(ms, name, kernel)


def initial_proposal(out, obs, cp, noise, axis):
    """Use the coarse CTF-corrected correlation to seed the translation mesh."""
    c = fourier_coordinates(D, 8, device=obs.device)
    c = c[c.square().sum(1) > 0]
    y = obs[:, c[:, 1] % D, c[:, 0]]
    ct = evaluate_ctf(cp, c, D)
    target, precision, diagnostic = fit_coarse_filter(
        y, ct, c, noise, box_size=D, pixel_size=PIXEL, diameter_angstrom=48., sigma_px=3.5,
    )
    pos = torch.arange(-10, 11, device=obs.device)
    blur = torch.exp(-.5*((pos[:, None]-axis)/1.6)**2)
    masses, est = [], []
    for lo in range(0, len(y), 256):
        sl = slice(lo, lo+256)
        buf = y.new_zeros((len(y[sl]), D, D//2+1))
        buf[:, c[:, 1] % D, c[:, 0]] = (
            y[sl]*ct[sl]*target*precision[sl]*(1+(c[:, 0] == 0).float())
        )
        corr = torch.fft.irfft2(buf, norm="forward")[:, pos[:, None] % D, pos[None, :] % D]
        score = corr - (pos[:, None]**2 + pos[None, :]**2)/(2*3.5**2)
        p = score.flatten(1).softmax(1).view(-1, 21, 21)
        m = torch.stack((p.sum(2), p.sum(1)), 1)
        masses.append(m @ blur)
        est.append(m @ pos.float())
    _save(out, "coarse.json", dict(
        amplitude=float(diagnostic["amplitude"]), freq=len(c), diameter_A=48., sigma=3.5,
        proposal_only=True, ctf_corrected=True,
    ))
    np.save(out / "coarse_mean.npy", torch.cat(est).cpu().numpy())
    return torch.cat(masses)


def check_gradient(volume, raw, ct, coords, csh, noise, rot, post, ht, shifts, gn, gd, power):
    """Compare the first batch of each frequency bucket to the conditional HT reference."""
    b = len(raw)
    compact = raw[:, coords[:, 1] % D, coords[:, 0]].contiguous()
    ctf = evaluate_ctf(ct, coords, D)
    args = (2*math.pi/D) * (shifts @ coords[:, [1, 0]].float().T)
    phase = torch.complex(torch.bmm(post, args.cos()), torch.bmm(post, args.sin()))
    aligned = (compact[:, None]*phase).flatten(0, 1)
    rf = rot.flatten(0, 1).contiguous()
    weights = (ht*K).flatten().contiguous()
    which = torch.arange(b*K, device=raw.device)//K
    zero = shifts.new_zeros((b*K, 2))
    gg, dd, _ = _gradient(
        volume, aligned, coords, ctf[which], ct[which].contiguous(), rf, zero, D, True,
        frequency_weights=1/noise[csh], particle_weights=weights,
    )
    pred = ctf[which]*project_fourier(volume, rf, coords)
    res = compact[which].abs().square() + pred.abs().square() - 2*(aligned*pred.conj()).real
    pp = (res*weights[:, None]).sum(0)/(b*K)

    def rel(a, b):
        return float((a-b).norm()/b.norm().clamp_min(1e-12))

    return dict(grad=rel(gn, gg), diag=rel(gd, dd), power=rel(power, pp))


def run(source, output, arrays, *, pilot_seed=None):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Phase 1 requires PyTorch with an available ROCm device")
    ops = cond.operator_options(Namespace())
    if ops != dict(factorized_estep=True, coeff_storage="fp32", legacy_ht=False):
        raise RuntimeError(f"Unexpected Q49 operator configuration: {ops}")
    if (D, Q, K) != (128, 49, 15):
        raise ValueError("Expected the D=128, Q49, K15 conditional sampler")
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=False)
    try:
        with _count_dispatch() as dispatch, ThreadPoolExecutor(max_workers=1) as pool:
            if pilot_seed is None:
                for _ in _fit(source, output, arrays, ops, dispatch, pool):
                    raise RuntimeError("Unexpected pause in the single-start run")
                return

            from .pilots import fit_pair, PAUSE

            def start(folder, seed):
                folder.mkdir()
                return _fit(source, folder, arrays, ops, dispatch, pool,
                            seed=seed, pause=PAUSE)

            winner = fit_pair(output, pilot_seed, start)
            print(f"Selected Phase 1 directory {winner}", flush=True)
            return winner
    except Exception as exc:
        path = output / "status.json"
        state = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        state.update(stage="运行中断 · " + type(exc).__name__, error=True)
        _save(output, "status.json", state)
        raise


@torch.no_grad()
def _fit(source, out, arrays, ops, dispatch, pool, *, seed=SEED, pause=None):
    """Yield at the pilot boundary with this fit's tensors and RNGs still live."""
    # Importing this module installs the process-wide blind guard. Keep
    # the guard in the fit worker and activate it before any input reads.
    from benchmarks.cryoem import empiar10335_fused_refine as ref

    save = partial(_save, out)
    save("status.json", dict(stage="加载扰动频谱 · FFT 盲定位", step=0))
    variables = ("HIP_LAUNCH_BLOCKING", "AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY",
                 "TRITON_CACHE_DIR", "TRITON_DEFAULT_FP_FUSION")
    save("config.json", dict(
        run="non-blind diagnostic preparation, label-free fit", pid=os.getpid(),
        operators=ops, symmetry_policy=ed.POLICY, env={k: os.getenv(k) for k in variables},
        steps=STEPS, batch=BATCH, seed=seed, samples=K, shifts=Q,
        grid_support_px=[-10, 10], sigma_px=3.5, input_path=str(source), E_mask_cosine_px=[32, 42],
        buckets=[r for r, _ in SCHEDULE], radii=[min(r, D*PIXEL/6) for r, _ in SCHEDULE],
        views=[v for _, v in SCHEDULE], stage_length=120, angles=256,
        shift_quadrature="adaptive 7x7, full coverage, area corrected",
        init="same white noise as Q1, fit_coarse_filter 48A, proposal only",
        ht_gradient="conditional K15 as 15 weighted rows, factorized or axes + shift variance",
        positivity=False, recenter=False, window=[.85, .98],
    ))
    obs, cp, noise, tau = [torch.from_numpy(x).cuda() for x in arrays]
    n = len(obs)
    k = torch.fft.fftfreq(D, device="cuda")*D
    shell = (k[:, None, None]**2 + k[None, :, None]**2 +
             torch.arange(65, device="cuda")**2).sqrt().round().long().clamp_max(64)
    prior = 1/(n*tau[shell])
    window = box_outer_window(D, ndim=3, device="cuda")
    window_E = box_outer_window(D, ndim=3, inner_fraction=32/64, outer_fraction=42/64, device="cuda")
    axis = torch.arange(-9.75, 10, .5, device="cuda")
    mass = initial_proposal(out, obs, cp, noise, axis)
    gen = torch.Generator().manual_seed(seed)
    rng = torch.Generator(device="cuda").manual_seed(2*seed)
    volume = torch.fft.rfftn(torch.randn((D,)*3, generator=gen).cuda()*(.05/math.sqrt(D**3)))
    moment, metric = torch.zeros_like(volume), torch.zeros_like(volume.real)
    order = torch.randperm(n, generator=gen)
    seen = torch.zeros(n, dtype=torch.long)
    estimate = torch.zeros((n, 2), device="cuda")
    assigned_r = torch.eye(3).repeat(n, 1, 1)
    assigned_s = torch.zeros(n, 2)
    cursor = 0
    history = []
    group = cache = pending = None
    switched = 0
    exact = False
    torch.cuda.synchronize()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(STEPS):
        t = step+1
        if (out / "STOP").exists():
            save("status.json", dict(stage="已手动停止", step=step))
            raise SystemExit("Stopped at user request")
        if t == ed.POLICY["min_cache_step"]:
            cache = ed.CachedPoses(n, K, volume.device)
        if step == ed.POLICY["screen"]:
            pending = pool.submit(ed.screen, volume.detach().cpu())
        if step in ed.POLICY["verify"] and group is None:
            t0 = time.perf_counter()
            save("status.json", dict(step=step, stage="C1 · 复核新增频段",
                                     detail="360 步原轴验证 · 17–20 壳"))
            screen = pending.result()
            wait_s = time.perf_counter()-t0
            save("screen360.json", screen)
            if ed.accepted(screen):
                checked, bundle = ed.verify(volume.cpu(), screen, step, radius)
            else:
                checked = dict(t=step, passed=False, reason="D2 failed the automatic screen")
                bundle = None
            checked["wait_s"] = wait_s
            if bundle is not None:
                oriented, gg, frame, center = bundle
                group = gg.to(volume.device)
                volume = oriented.to(volume.device)
                checked["transport"] = cache.transport(
                    frame, center, assigned_r, assigned_s, estimate, mass, axis,
                )
                moment.zero_()
                metric.zero_()
                switched = step
                cache = None
                idx_neg = (-torch.arange(D, device=volume.device)) % D
                torch.cuda.synchronize()
                torch.save(dict(
                    V=oriented, S=assigned_s, S_mean=estimate.cpu(), R=assigned_r,
                    visits=seen, step=step, symmetry="D2", U_map=frame, center_old_xyz=center,
                ), out / f"switch_{step}_aligned.pt")
            checked["switch_overhead_s"] = time.perf_counter()-t0
            save(f"verify{step}.json", checked)
            if group is None and step == ed.POLICY["verify"][-1]:
                cache = None

        # Verify with the preceding bucket's cutoff before opening a higher shell.
        if step % 120 == 0:
            bucket, views = SCHEDULE[step//120]
            radius = min(bucket, D*PIXEL/6)
            grid = PolarRingGrid(
                D, radius=bucket, n_rings=2*bucket, bandlimit=63, n_phi=256, device="cuda",
            )
            coords = fourier_coordinates(D, radius, device="cuda")
            csh = coords.float().norm(dim=-1).round().long()
            counts = torch.bincount(csh, minlength=65).float()
            active = counts > 0
            active[0] = False
            save("status.json", dict(stage="加载频段与编译算子", step=step,
                                     detail=f"R {radius}    V {views}    Q {Q}    K {K}"))
        if cursor >= n:
            cursor = 0
            order = torch.randperm(n, generator=gen)
        ids = order[cursor:cursor+BATCH]
        b = len(ids)
        cursor += b
        gid = ids.cuda()
        raw, ct = obs[gid], cp[gid]
        shifts, lp = cond.make_grid(mass[gid], axis)
        scorer = PolarRingScorer(
            fft(real(volume)*window_E), grid=grid, n_views=views, oversample=2,
            matrix_dtype=torch.float16, active_radius=radius, view_group=group,
        )
        nv = len(scorer.base_rotations)
        info = scorer.view_search
        sym = "C1" if group is None else "D2"
        if group is not None:
            dispatch["views_" + info["mode"]] += 1
        prev = dispatch.copy()
        rot, post, ht = cond.marginal_draw(
            scorer, raw, ct, shifts, lp, noise, rng, check=step % 120 == 0,
            factorized=ops["factorized_estep"], coeff_storage=ops["coeff_storage"],
        )
        assert dispatch["coef_fp32_by_shift"] == prev["coef_fp32_by_shift"] + nv//128
        dispatch["fused_builder" if scorer.use_fused_builder else "other_builder"] += 1
        del scorer
        normal = ht/ht.sum(1, keepdim=True)
        if cache is not None:
            cache.put(gid, rot, shifts, normal, post)
        marginal = (normal[:, :, None]*post).sum(1)
        mean = (shifts*marginal[:, :, None]).sum(1)
        estimate[gid] = mean
        spread = (((shifts-mean[:, None]).square().sum(2)*marginal).sum(1)*.5).sqrt()

        # The smoothed posterior changes only the next integration mesh.
        density = torch.exp(-.5*((shifts[:, :, :, None]-axis)/1.35)**2)
        mass[gid] = (marginal[:, :, None, None]*density).sum(1)
        seen[ids] += 1
        assigned_r[ids] = rot[:, 0].cpu()
        assigned_s[ids] = torch.bmm(post[:, :1], shifts).squeeze(1).cpu()
        gn, gd, power = cond.accumulate(
            volume, raw, ct, coords, csh, noise, rot, post, ht, shifts,
            legacy_ht=ops["legacy_ht"],
        )
        method = "factorized" if len(coords) <= 384 else "axes"
        assert dispatch["grad_" + method] == prev["grad_" + method] + 1
        assert dispatch["_ht_combine"] == prev["_ht_combine"] + 1
        if step % 120 == 0:
            err = check_gradient(
                volume, raw, ct, coords, csh, noise, rot, post, ht, shifts, gn, gd, power,
            )
            save(f"validation_{bucket}.json", dict(method=method, k=len(coords), error=err))
            if not all(math.isfinite(z) and z < .005 for z in err.values()):
                raise ArithmeticError(f"HT gradient check failed: {err}")

        if group is not None:
            pg = ed.project_d2(gn, idx_neg)
            pd = ed.project_d2(gd, idx_neg)
            if step == switched or step % 120 == 0:
                rg, rd = ref._symmetrize_statistics(gn, gd, group, radius)
                diff = [float((a-b).norm()/b.norm().clamp_min(1e-12))
                        for a, b in ((pg, rg), (pd, rd))]
                save(f"projection_{t}.json", dict(grad=diff[0], diag=diff[1], view_check=info))
                if not all(math.isfinite(x) and x < ed.POLICY["view_check"] for x in diff):
                    exact = True
                del rg, rd
            if exact:
                gn, gd = ref._symmetrize_statistics(gn, gd, group, radius)
                dispatch["D2_reference"] += 1
            else:
                gn, gd = pg, pd
                dispatch["D2_fast"] += 1
            del pg, pd

        if t == 1 or t % 10 == 0:
            save("dispatch.json", dict(counts=dict(dispatch), step=t, method=method,
                                       coords=len(coords), switched=switched))
        moment = .9*moment + .1*gn
        metric = .9*metric + .1*gd
        bias = 1 - .9**(t-switched)
        volume = regularized_gradient_step(
            volume, moment/bias, metric/bias, prior, rate=.35*(1+step/120)**(-.6),
        )
        volume = strict_lowpass(fft(real(strict_lowpass(volume, radius))*window), radius)
        sums = torch.zeros(65, device="cuda").scatter_add_(0, csh, power)
        noise[active] = ((1-b/n)*noise[active] + b/n*sums[active]/counts[active]).clamp_min(.01)
        norm = float(volume.norm())
        if not math.isfinite(norm) or norm == 0:
            raise ArithmeticError("Invalid density")
        if t == 1 or t % 10 == 0:
            preview(out, volume, t)
        if t % 60 == 0:
            torch.save(dict(
                V=volume.cpu(), R=assigned_r, S=assigned_s, S_mean=estimate.cpu(), visits=seen,
                step=t, symmetry=sym, switched_after=switched,
            ), out / f"phase1_{t:03d}.pt")
            np.save(out / f"shift_mean_{t:03d}.npy", estimate.cpu().numpy())
        elapsed = time.perf_counter()-start
        hist = dict(
            step=t, batch=b, seconds=elapsed, radius=radius, views=nv, requested_views=views,
            symmetry=sym, view_check=info, ht=float(ht.sum(1).mean()), sigma=float(spread.median()),
            ess=float(normal.square().sum(1).reciprocal().median()), norm=norm,
            peak_gib=torch.cuda.max_memory_allocated()/2**30,
        )
        history.append(hist)
        if t % 10 == 0 or t == 1:
            save("trajectory.json", history)
        lo = max(0, t-21)
        eta = (STEPS-t)*(elapsed-history[lo]["seconds"])/max(t-1-lo, 1)
        stage = "D2 · 梯度投影" if group is not None else "C1 · Q49"
        if ed.POLICY["screen"] <= t <= ed.POLICY["verify"][0]:
            stage = "C1 · 后台识别"
        save("status.json", dict(
            stage=stage if t < STEPS else sym + " · 重构完成", step=t,
            eta=f"约 {int(eta//60)} 分 {int(eta%60):02} 秒" if 3 < t < STEPS else "",
            detail=f"R {radius:.2f}   V {nv}   Q {Q}   K {K}    σ {hist['sigma']:.2f} px",
            footer=f"上排中心切片 · 下排投影     {elapsed:.0f} s   /   {hist['peak_gib']:.1f} GiB",
        ))
        if t == 1 or t % 60 == 0:
            print(f"Step {t} {sym} elapsed {elapsed:.2f} s, sigma {hist['sigma']:.3f} px", flush=True)
        if t == pause:
            # One dispatch hook serves both fits. Isolate their diagnostics
            # and exclude the suspended interval from per-fit elapsed time.
            retained = dispatch.copy()
            dispatch.clear()
            suspended = time.perf_counter()
            yield t
            start += time.perf_counter() - suspended
            dispatch.clear()
            dispatch.update(retained)

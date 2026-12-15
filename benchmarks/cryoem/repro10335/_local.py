"""Phase 3 from the six-pass D2 run. Loaded only by the isolated p3 CLI."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from collections import Counter
from benchmarks.cryoem import empiar10335_fused_refine as r
from benchmarks.cryoem.run_empiar10335_fused_blind import INPUT, D, PIXEL, jsave, real, save_map
from triton_cryoem import refinement_v2 as v2, _mstep as ms
import numpy as np
import torch
from PIL import Image, ImageDraw

from . import paths

folders = paths(INPUT.parent)
out = folders["p3"]
base = folders["p2"]
src = base / "state.pt"
jitter = folders["prepare"] / "jittered"


schedule = [(1.0, 2.8, 0.75), (0.7, 1.4, 0.5), (0.5, 1.0, 0.5), (0.32, 0.64, 0.25)]
radius, batch = 60, 32
counts = Counter()
started = time.monotonic()
status = dict(
    pid=os.getpid(),
    stage="loading",
    cycle=0,
    half=0,
    n=0,
    total=5701,
    cutoff=D * PIXEL / radius,
    frame=0,
    kind="seed",
    frame_n=0,
    symmetry="D2",
    step=1.0,
    shift_step=0.75,
)


def report(**kw):
    status.update(kw)
    status.update(
        seconds=round(time.monotonic() - started, 1),
        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        dispatch=dict(counts),
    )
    for i in range(10):
        try:
            jsave(out / "progress.json", status)
            return
        except PermissionError:
            time.sleep(0.05)
    raise OSError("progress locked")


def load_source():
    m = json.loads((base / "metrics.json").read_text("utf-8-sig"))
    assert D == 128 and abs(PIXEL - 1.072) < 1e-6 and sys._fused_blind_guard
    assert m["complete"] and not m["blind"] and m["symmetry"] == "D2" and m["peak_rounds"] == [1, 2, 3, 4]
    assert m["inherit_phase1_symmetry"] and m["fundamental_domain"] and m["noise_control"]
    prov = json.loads((base / "provenance.json").read_text("utf-8-sig"))
    assert Path(prov["particle_input"]) == jitter and Path(prov["half_ids"]) == INPUT / "half_ids.npy"
    assert not prov["phase1_used_oracle_shifts"]
    # Checkpoints are private to the experiment. Only use your own output directory.
    st = torch.load(src, map_location="cpu", weights_only=False)
    assert (
        st["symmetry"] == "D2"
        and st["centering_version"] == r._CENTERING_VERSION
        and st["completed_passes"] == 6
    )
    assert st["peak_round"] == 4 and len(st["history"]) == 6
    assert st["R"].shape == (11402, 3, 3) and st["S"].shape == (11402, 2)
    assert len(st["V"]) == 2 and all(x.shape == (128, 128, 65) for x in st["V"])
    assert all(torch.isfinite(x).all() for x in [st["S"], st["R"], *st["V"]])
    half = np.load(INPUT / "half_ids.npy")
    assert np.bincount(half).tolist() == [5701, 5701]
    for h in (0, 1):
        item = st["history"][-1]["halves"][h]
        assert item["centering"]["method"] == "symmetry_origin" and item["applied_group"] == "D2"
        assert abs(item["cutoff_A"] - 2.7) < 1.0e-6
        last = torch.load(base / f"global_5_half{h + 1}.pt", map_location="cpu", weights_only=False)
        assert torch.equal(last["V"], st["V"][h])
        # The last global pass may shuffle its within-half particle order.
        ix = torch.from_numpy(np.flatnonzero(half == h))
        if not (torch.equal(last["S"], st["S"][ix]) and torch.equal(last["R"], st["R"][ix])):
            ix = r._split_order(ix, batch)
        assert torch.equal(last["R"], st["R"][ix]) and torch.equal(last["S"], st["S"][ix])
    return st, half, m


def observe_dispatch():
    # Count the actual inner launches. A silent legacy fallback fails a coverage check.
    native_cone = v2._paired_cone_phases

    class PairedLaunch:
        def __getitem__(self, grid):
            call = native_cone[grid]

            def counted(*a, **kw):
                res = call(*a, **kw)
                counts["paired_cone_calls"] += 1
                return res

            return counted

    v2._paired_cone_phases = PairedLaunch()
    reducer = v2._paired_defocus_reduce

    def df(features, basis, order, shell):
        assert shell is None and order.numel() == 17
        res = reducer(features, basis, order, shell)
        counts["paired_defocus"] += len(features)
        return res

    v2._paired_defocus_reduce = df
    native_m = ms.local_mstep

    def m(*a, **kwargs):
        assert a[0].mode == "fp64" and a[13] == "factorized" and a[-1] is None
        res = native_m(*a, **kwargs)
        counts["factorized_" + str(a[0].D)] += len(a[1])
        return res

    ms.local_mstep = m


def check_grid():
    for step, cone, shift in schedule:
        off = v2.build_shift_stencil(1, shift, device="cpu")
        assert v2._cone_shift_pairs(off).shape == (9,)
    for d, rad in ((128, 60), (192, 93)):
        flat, x, y = r.compact_disk(d, rad, torch.device("cpu"))
        assert (flat[1:] > flat[:-1]).all() and ((x > 0) | (y >= 0)).all() and rad < d / 2 - 1


def fsc_for(a, b, name):
    result = r.gold_standard_fsc(a, b)
    result["independence"] = (
        "4 px jitter, shared 6 A Phase 1 D2 seed and S_mean prior in Phase 2. Disjoint halves during Phase 2 and 3. No evaluation data used."
    )
    jsave(out / name, result)
    return result


def local(templ, ixall, obs, ctf, R, S, noise, tau, group, timer, cycle, h):
    step, cone, shift = schedule[cycle - 1]
    polish = cycle == len(schedule)
    report(stage="running", cycle=cycle, half=h, n=0, step=step, shift_step=shift)
    start = time.monotonic()
    q, prior = v2.build_bcc_so3_cone_grid(step, cone, device=obs.device)
    offsets = v2.build_shift_stencil(1, shift, device=obs.device)
    flat, x, y = r.compact_disk(D, radius, obs.device)
    precision = 1 / noise[(x.float().square() + y.float().square()).sqrt().round().long()]
    precision[(x == 0) & (y == 0)] = 0
    w = 2 * precision
    acc = v2.InVRAMAccumulator(D)
    if polish:
        acc_os = v2.InVRAMAccumulator(192)
        flat_os, x_os, y_os = r.compact_disk(192, 93, obs.device)
        precision_os = r._source_precision(noise, 93.0, size=192)[flat_os]
        delta = torch.linspace(-400, 400, 17, device=obs.device)
        assert torch.equal(delta, -delta.flip(0))
    align = r.window_and_lowpass(templ, radius)
    mass, kept, changes, gains, ties = [], [], [], [], []
    for lo in range(0, len(ixall), batch):
        if (out / "STOP").exists():
            raise RuntimeError("Stop requested")
        ix = ixall[lo : lo + batch]
        full = obs[ix]
        compact = full.flatten(1)[:, flat].contiguous()
        rb, sb = R[ix], S[ix]
        rescore = None

        def estep(name):
            nonlocal rescore
            before = counts["paired_cone_calls"]
            with timer.section(name):
                args = (align, compact, rb, sb, ctf[ix].contiguous(), q, offsets, x, y, w)
                if name == "local_paired_after_ctf":
                    scores = rescore(args[4])
                    rescore = None
                elif polish:
                    scores, rescore = v2.triton_estep_local_cone_rescorable(*args, d0=D, paired_shifts=True)
                else:
                    scores = v2.triton_estep_local_cone(*args, d0=D, paired_shifts=True)
                post = v2.select_posterior_topk(scores, prior, mass_target=0.999, max_rot_keep=8)
                R[ix], S[ix] = rb @ q[post["best_j"]], sb + offsets[post["best_q"]]
            if name == "local_paired_after_ctf" and counts["paired_cone_calls"] == before:
                counts["reused_projection"] += len(ix)
            else:
                assert counts["paired_cone_calls"] == before + 1
            counts[name] += len(ix)
            return post

        post = estep("local_paired")
        if polish:
            before = counts["paired_defocus"]
            with timer.section("ctf_paired"):
                scores = v2.triton_refine_defocus_1d(
                    align,
                    compact,
                    R[ix].contiguous(),
                    S[ix].contiguous(),
                    ctf[ix].contiguous(),
                    delta,
                    x,
                    y,
                    w,
                    d0=D,
                    method="paired",
                )
                best = scores.argmin(1)
                gain = scores[:, 8] - scores.gather(1, best[:, None]).flatten()
                tied = (scores == scores.min(1).values[:, None]).sum(1) > 1
                update = delta[best]
                ctf[ix, :2] += update[:, None]
                changes.append(update)
                gains.append(gain)
                ties.append(tied)
            assert counts["paired_defocus"] == before + len(ix)
            post = estep("local_paired_after_ctf")
        mass.append(post["retained_mass"])
        kept.append(post["active_rot"].sum(1))

        def deposit(accum, images, kx, ky, weight, cut):
            key = "factorized_" + str(accum.D)
            before = counts[key]
            v2.accumulate_whitened_soft_mstep_batch(
                accum,
                images,
                rb,
                sb,
                ctf[ix].contiguous(),
                q,
                offsets,
                post,
                kx,
                ky,
                weight,
                d0=accum.D,
                fourier_radius_cutoff=cut,
                symmetry_group=None,
                method="auto",
            )
            assert counts[key] == before + len(ix)

        with timer.section("local_factorized"):
            deposit(acc, compact, x, y, precision, radius)
        if polish:
            with timer.section("padded_factorized"):
                padded = r._oversampled_observations(full, flat_os, fp64=True)
                deposit(acc_os, padded, x_os, y_os, precision_os, 93)
        if lo == 0 or (lo // batch) % 6 == 5 or lo + len(ix) == len(ixall):
            report(n=lo + len(ix))
    with timer.section("D2_linear_wiener"):
        result = r._wiener(acc, tau, radius, group=group)
        rel = float(
            torch.linalg.vector_norm(r._symmetrize(result, group, radius) - result)
            / torch.linalg.vector_norm(result)
        )
        assert rel < 1.0e-5 and torch.isfinite(result).all()
    final = None
    stats = dict(
        cycle=cycle,
        half=h,
        step=step,
        cone=cone,
        shift_step=shift,
        particles=len(ixall),
        orientations=len(q),
        symmetry_error=rel,
        retained_mass_min=float(torch.cat(mass).min()),
        active_rot_mean=float(torch.cat(kept).float().mean()),
    )
    assert stats["retained_mass_min"] > 0.995
    if polish:
        with timer.section("D2_unfiltered_final"):
            num, den = r._symmetrize_statistics(*acc_os.finalize_fp64(), group, 93.0)
            spectrum = torch.where(den > 1.0e-8, num / den.clamp_min(1.0e-8), 0).to(torch.complex64)
            final = r.unfiltered_real_map(spectrum, D)
        change, gain, tie = [torch.cat(z).cpu().numpy() for z in (changes, gains, ties)]
        assert np.isfinite(gain).all() and gain.min() >= 0
        stats.update(
            delta_median_A=np.median(change),
            defocus_boundary_fraction=np.mean(abs(change) == 400),
            gain_median=np.median(gain),
            ties=int(tie.sum()),
        )
        np.savez(out / f"defocus_half{h}.npz", ids=ixall.cpu().numpy(), delta=change, gain=gain, tie=tie)
    stats.update(wall_seconds=time.monotonic() - start)
    return result, final, stats


def render(v, kind, n):
    a = (v if kind == "final" else real(v)).detach().cpu().numpy()
    if not np.isfinite(a).all() or not np.any(a):
        raise ArithmeticError("Invalid reconstruction")
    canvas = Image.new("RGB", (3 * 240, 2 * 262), (16, 23, 33))
    draw = ImageDraw.Draw(canvas)
    for j, axis in enumerate("ZYX"):
        for i, img in enumerate((np.take(a, D // 2, axis=j), a.sum(axis=j))):
            lo, hi = np.percentile(img, [0.2, 99.9])
            tile = Image.fromarray(
                np.clip((img - lo) * (255 / max(hi - lo, 1e-20)), 0, 255).astype("uint8")
            )
            x, y = 240 * j, 262 * i
            canvas.paste(tile.resize((236, 236), Image.Resampling.BICUBIC), (x + 2, y + 24))
            draw.text(
                (x + 120, y + 12),
                axis + ("  /  central slice" if not i else "  /  projection"),
                anchor="mm",
                fill="#c1dcf6",
            )
    new = out / "frame.tmp"
    canvas.save(new, format="PNG")
    for retry in range(8):
        try:
            new.replace(out / "preview.png")
            status.update(frame=status["frame"] + 1, kind=kind, frame_n=n)
            return
        except PermissionError:
            time.sleep(0.05)


@torch.no_grad()
def run():
    report()
    check_grid()
    st, half, m = load_source()
    device = torch.device("cuda")
    timer = r.Timer()
    from benchmarks.cryoem import run_empiar10335_fused_blind as reader

    assert r.load_inputs is reader.load_inputs and reader.INPUT == INPUT
    reader.INPUT = jitter
    try:
        obs, ctf, noise, tau = r.load_inputs(timer)
    finally:
        reader.INPUT = INPUT
    assert torch.allclose(ctf[:, 6], torch.full_like(ctf[:, 6], PIXEL), atol=1.0e-5)
    original = ctf.clone()
    group = r.build_point_group("D2", device=device, dtype=torch.float32)
    assert (
        len(group) == 4
        and torch.cdist(group.flatten(1), st["map_group"].to(group).flatten(1)).amin(1).max().item() < 1e-5
    )
    ixall = [torch.as_tensor(np.flatnonzero(half == h), device=device) for h in (0, 1)]
    maps = [v.to(device) for v in st["V"]]
    R, S = st["R"].to(device), st["S"].to(device)
    observe_dispatch()
    jsave(
        out / "provenance.json",
        dict(
            source=src,
            source_gate=m["diagnostic"]["gate"],
            blind=False,
            symmetry="D2",
            frame="canonical D2 from pass 6, unchanged",
            particle_input=jitter,
            half_ids=INPUT / "half_ids.npy",
            inputs="4px jittered spectra, matched effective CTF and noise, raw V/R/S by half. No new shift priors.",
            source_peak_round=4,
            guard_evaluation=True,
            schedule=schedule,
            batch=batch,
            cutoff_A=D * PIXEL / radius,
            posterior_mass=0.999,
            methods=[
                "paired_shifts",
                "rescorable cone",
                "paired defocus last iteration +/-400 A in 50 A steps",
                "factorized 128 and final 192 before D2 on both statistics",
            ],
            sha256={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in map(Path, [__file__, r.__file__, v2.__file__, ms.__file__])
            },
        ),
    )
    render((maps[0] + maps[1]) / 2, "seed", 0)
    final = [None, None]
    history = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    for cycle in range(1, len(schedule) + 1):
        for h in (0, 1):
            ids = ixall[h]
            maps[h], final[h], stats = local(
                maps[h], ids, obs, ctf, R, S, noise, tau, group, timer, cycle, h + 1
            )
            history.append(stats)
            jsave(out / "trajectory.json", history)
            save_map(out / f"iter{cycle}_half{h + 1}.mrc", real(maps[h]))
            r._snapshot(
                out / f"local_{cycle}_half{h + 1}.pt",
                dict(
                    done=True,
                    V=maps[h],
                    R=R[ids],
                    S=S[ids],
                    ctf=ctf[ids],
                    ids=ids,
                    info=stats,
                    final=final[h],
                ),
            )
            render(maps[h], "half", len(ids))
            report(n=len(ids))
        save_map(out / f"iter{cycle}_average.mrc", real((maps[0] + maps[1]) / 2))
        r._snapshot(
            out / "state.pt",
            dict(
                V=maps,
                R=R,
                S=S,
                ctf=ctf,
                history=history,
                half=half,
                symmetry="D2",
                completed_iterations=cycle,
                final=final,
                operators=timer.records,
                compute_seconds=time.monotonic() - t0,
            ),
        )
    compute = time.monotonic() - t0
    n = len(obs)
    assert counts["local_paired"] == counts["factorized_128"] == 4 * n
    assert counts["paired_defocus"] == counts["local_paired_after_ctf"] == counts["factorized_192"] == n
    assert (
        8 * ((5701 + batch - 1) // batch)
        <= counts["paired_cone_calls"]
        <= 10 * ((5701 + batch - 1) // batch)
    )
    assert torch.equal(original[:, 2:], ctf[:, 2:]) and torch.isfinite(R).all() and torch.isfinite(S).all()
    shift = ctf[:, :2] - original[:, :2]
    assert (shift[:, 0] - shift[:, 1]).abs().max() < 0.01
    for h, v in enumerate(final):
        save_map(out / f"half{h + 1}_unfiltered.mrc", torch.as_tensor(v))
    avg = torch.as_tensor((final[0] + final[1]) * 0.5)
    save_map(out / "final.mrc", avg)
    np.savez(
        out / "assignments.npz", R=R.cpu().numpy(), S=S.cpu().numpy(), ctf=ctf.cpu().numpy(), half=half
    )
    render(avg, "final", n)
    report(stage="fsc")
    z = fsc_for(*final, "internal_fsc.json")
    native = fsc_for(*[real(v).cpu().numpy() for v in maps], "native_fsc.json")
    m3 = dict(
        complete=True,
        blind=False,
        selected_group="D2",
        compute_seconds=compute,
        seconds=time.monotonic() - started,
        operators=timer.records,
        dispatch=dict(counts),
        peak_vram_bytes=torch.cuda.max_memory_allocated(),
        history=history,
        oversampling=1.5,
        resolutions_A=z["resolutions_A"],
        native_128_A=native["resolutions_A"],
        final_reconstruction="unfiltered independent num/den, exact D2 average of statistics, cropped 192 to 128 sinc^2",
        ctf="effective defocus at fixed astigmatism, best paired score and recomputed local posterior",
    )
    jsave(out / "metrics.json", m3)
    report(stage="done", fsc=z["resolutions_A"]["FSC_true"]["0.143"])

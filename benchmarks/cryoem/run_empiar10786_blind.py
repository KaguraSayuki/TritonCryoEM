"""Blind, zero-prior EMPIAR-10786 GPCR reconstruction from the unaligned compact stack.

Strictly zero prior poses, zero prior translations, zero external reference maps.
Supports:
  --prepare                  Isolate acquisition fields (N, CTF, row_ids) only.
  --probe                    Fast 32-particle end-to-end GPU verification across all stages.
  --stage0-only [--subset N] Run Stage 0 2D classification/centering pilot (optionally on N/half).
  (default)                  Full Stage 0 -> Phase 1 -> Phase 2 -> Phase 3 -> PostProcess run.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
# Enable fast asynchronous submission on Windows ROCm unless explicitly overridden.
os.environ.setdefault("HIP_LAUNCH_BLOCKING", "0")
os.environ.setdefault("AMD_SERIALIZE_KERNEL", "0")
os.environ.setdefault("AMD_SERIALIZE_COPY", "0")
os.environ.setdefault("HSA_ENABLE_SDMA", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

D, D0, APIX = 128, 320, 0.835
R_MAX = D0 // 2 - 1
FOV = D0 * APIX  # 267.2 A
PX = FOV / D     # 2.0875 A/px
SEED = 10786
TOTAL_N = 59926
DEV = "cuda"     # PyTorch device spelling for AMD ROCm

# Stage 0 (2D Class + centering): 29.7 A -> 11.1 A (resolves TM bundle vs G-protein lobes past micelle).
RADII = (9, 9, 12, 15, 18, 21, 24, 24, 24, 24)
GAUGE_EPOCHS = RADII.index(max(RADII))
MAX_UPDATES = len(RADII) - 2
CC_POLICY = dict(median=0.995, p10=0.985, minimum=0.970, consecutive=2, min_updates=5)
SHIFT_SIGMA = 3.6
MASS_KDA = 185.0  # ~135 kDa GPCR-G-protein complex + ~50 kDa LMNG/GDN/CHS micelle envelope

# Phase 2: independent gold-standard Polar-Ring global search at D=128
# (r_align, r_recon, views, sh_hw, sh_step_128px): reconstruct beyond r_align so the next round has real signal!
GLOBALS = [
    (16, 24, 1024, 4, 1.50),   # align 16.7 A -> recon 11.1 A
    (24, 36, 2048, 2, 0.75),   # align 11.1 A -> recon  7.42 A
    (36, 48, 4096, 2, 0.40),   # align  7.42 A -> recon  5.57 A
    (44, 54, 8192, 2, 0.30),   # align  6.07 A -> recon  4.95 A
]

# Phase 3: multi-scale local cone pyramid
# (D_next, r_align_cap, r_recon, step_deg, cone_deg, sh_hw, sh_step_320px, batch, max_rot_keep).
PYRAMID = [
    (128, 48, 58, 2.20, 12.0, 3, 1.00, 128, 16),   # 5.57 -> 4.61 A (wide rescue cone)
    (192, 62, 84, 1.40,  7.0, 3, 0.65, 128, 16),   # 4.31 -> 3.18 A (medium cone)
    (192, 84, 94, 0.90,  4.0, 2, 0.45, 128, 16),   # 3.18 -> 2.84 A (fine cone)
    (320, 94, 136, 0.60, 2.4, 2, 0.30, 128, 12),   # 2.84 -> 1.96 A (320^3 fine)
    (320, 124, 159, 0.40, 1.4, 2, 0.20, 96, 12),   # 2.15 -> 1.68 A (320^3 ultra-fine)
]
POLISH = (320, 124, 159, 0.30, 0.80, 2, 0.14, 96, 8)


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
        choices=("off", "on", "auto"),
        default="off",
        help="16-50 A Rank-5 annular micelle deflation Pi_n (off/on/auto)",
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
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path: Path):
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
        if "torch" in globals() and torch.cuda.is_initialized():
            self.peak = max(self.peak, torch.cuda.max_memory_allocated() / 2 ** 30)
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


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def ct128(st):
    c = st.ctf.clone().float().contiguous()
    if not torch.allclose(c[:, 6], torch.full_like(c[:, 6], APIX), atol=1e-4):
        raise ValueError("Unexpected native GPCR pixel size")
    c[:, 6] *= D0 / D
    return c


def dense(st):
    return io.dense128(
        st,
        device=torch.device(DEV),
        progress=lambda i, n: prog.send("数据加载", f"半集 {st.half_id + 1} · 未对齐频谱", i, n),
    )


def prior(obs, ct):
    """Fit E|Y|^2 = sigma^2 + CTF^2 tau^2 independently per half and shell."""
    k = ab.fourier_coordinates(D, 56, device=DEV)
    k = k[k.square().sum(1) > 0]
    sh = k.float().norm(dim=1).round().long()
    ids = torch.linspace(0, len(obs) - 1, min(4096, len(obs)), device=DEV).round().long()
    x = ab.evaluate_ctf(ct[ids], k, D).square().double()
    y = obs[ids[:, None], k[:, 1] % D, k[:, 0]].abs().square().double()

    def avg(a):
        count = torch.bincount(sh, minlength=57).double().clamp_min(1)
        return torch.zeros_like(count).scatter_add_(0, sh, a.mean(0)) / count

    mx, my = avg(x), avg(y)
    slope = (avg(x * y) - mx * my) / (avg(x * x) - mx.square()).clamp_min(1.0e-12)
    noise = (my - mx * slope).clamp(0.12 * my, my).clamp_min(1.0e-20)
    signal = ((my - noise) / mx.clamp_min(0.001)).clamp(0.01 * my, 200 * my).clamp_min(1.0e-20)
    idx = torch.arange(65, device=DEV).clamp(1, 56)
    return noise[idx].float(), signal[idx].float()


def class_batch(model, grid, raw, ct, noise, centers, expanded, epoch, seed, update):
    from triton_cryoem.harmonic_reuse import reuse_statistics
    from triton_cryoem.pose_consistency import pose_moments

    shifts, lp, edge = c2.adaptive_shift_grid(
        centers, expanded, refine=True, sigma=SHIFT_SIGMA, extent=8.0, expanded_extent=12.0
    )
    ctf = ab.evaluate_ctf(ct, grid.coords.reshape(-1, 2), D).view(len(ct), grid.n_rings, grid.n_phi)
    precision = 1.0 / noise[grid.coords.norm(dim=-1).round().long()]
    prep = model.prepare_observations(
        raw, ctf=ctf, shifts=shifts, weights=precision, shift_chunk_size=64, fold_energy=True, real_fft=True
    )
    summary, rows = model.score_online_lse(
        None,
        prepared_observations=prep,
        topk=15,
        return_pose_marginals=True,
        shift_log_prior=lp,
        gumbel_seed=seed,
        view_chunk_size=32,
    )
    if update is not None:
        reuse_statistics(prep, summary, update)
    moments = samples = None
    if update is not None and epoch < GAUGE_EPOCHS:
        moments = pose_moments(model.scorer, prep, rows, shifts)
        cls, alpha, _ = model.decode_poses(summary, shifts)
        samples = torch.stack((cls, alpha, summary.normalized_weights.float()), -1)
    del prep
    w = rows.logsumexp(2).softmax(1)
    p = rows.logsumexp(1).softmax(1)
    center = (shifts * w[..., None]).sum(1)
    sigma = (0.5 * (w * (shifts - center[:, None]).square().sum(-1)).sum(1)).sqrt()
    return center, sigma, (edge * w).sum(1), p, moments, samples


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


def stage0(st, *, probe=False, auto_freeze=None, n_classes=32, mass_kda=MASS_KDA):
    from triton_cryoem.cnn_center import ShiftProposalCNN
    from triton_cryoem.harmonic_reuse import tapered_model
    from triton_cryoem.pose_gauge import gauge_center_shift
    from triton_cryoem.protein_size import protein_diameter_angstrom, size_search_weight

    h = st.half_id
    folder = out / f"stage0_half{h + 1}"
    folder.mkdir(exist_ok=True)
    spec = folder / "centering.pt"
    if not probe and spec.exists():
        return
    n = st.N
    obs = dense(st)
    ct = ct128(st).to(DEV)
    noise, tau = prior(obs, ct)
    mic_diag = gops.diagnose_micelle_spectrum(obs, FOV)
    if not probe:
        atomic(folder / "micelle_diag.json", mic_diag)
        print(
            f"[Micelle-Diag H{h + 1}] P(35A)/P(8A)={mic_diag['power_35A_over_8A']:.3f}, "
            f"P(4.5A)/P(8A)={mic_diag['power_4p5A_over_8A']:.3f}, detected={mic_diag['micelle_detected']}",
            flush=True,
        )
    if not (torch.isfinite(noise).all() and torch.isfinite(tau).all() and (noise > 0).all()):
        raise ValueError("Invalid per-half spectra")
    radial, shell = f.shell_grid(2)
    ky = torch.fft.fftfreq(D, device=DEV) * D
    yy, xx = torch.meshgrid(ky, torch.arange(D // 2 + 1, device=DEV, dtype=ky.dtype), indexing="ij")
    cart = torch.stack((xx.flatten(), yy.flatten()), -1)
    window = c2.box_outer_window(D, ndim=2, inner_fraction=0.56, outer_fraction=0.75, device=DEV)
    diam = protein_diameter_angstrom(mass_kda)
    cfg = dict(
        classes=n_classes,
        initial_particles_per_class=min(32, max(1, n // n_classes)),
        initial_radius=9.0,
        recenter_max_px=1.0,
        stop_recenter_px=0.4,
        positive_centroid=True,
        stage0_search="cnn",
        cnn_weights=ShiftProposalCNN().export_weights(),
        cnn_initialization="analytic",
        coarse_grid=[12, 2],
        coarse_fit_radius=9.0,
        coarse_score_shell=5,
        search_diameter_angstrom=diam,
        mass_kda=mass_kda,
        sigma_px=SHIFT_SIGMA,
        grid_extent=[8, 12],
        pixel_A=PX,
        pixel_angstrom=PX,
        harmonic_reuse=True,
        pose_gauge_epochs=GAUGE_EPOCHS,
        real_fft=True,
        half_angle=True,
        fold_energy=True,
        refine_epoch=0,
        shift_transport=True,
        auto_freeze=auto_freeze,
        template_cc_policy=CC_POLICY,
    )
    atomic(folder / "config.json", cfg)
    gen = torch.Generator().manual_seed(SEED + 101 + h)
    cp = folder / "epoch.pt"
    if not probe and cp.exists():
        state = load(cp)
        start = state["epoch"]
        gen.set_state(state["rng"])
        templates, mu, wide = [state[k].to(DEV) for k in ("templates", "mu", "wide")]
        centers = state["centers"].to(DEV)
        history = state["history"]
    else:
        start = 0
        prog.send("Stage 0", f"半集 {h + 1} · 解析初始化 CNN 粗定心", now=True)
        centers = f.stage0_proposals(obs, ct, noise, cart, radial, cfg, folder, f.Timer()).to(DEV)
        templates = f.initialize_stage0_templates(obs, ct, noise, tau, cart, radial, shell, window, cfg, gen)
        mu = torch.zeros((n, 2), device=DEV)
        wide = torch.zeros(n, dtype=torch.bool, device=DEV)
        history = []

    sigma = torch.zeros(n, device=DEV)
    edge = torch.zeros_like(sigma)
    pcls = torch.zeros((n, n_classes), device=DEV)

    def images():
        return torch.fft.fftshift(torch.fft.irfft2(templates, s=(D, D)), dim=(-1, -2)).cpu().numpy()

    previous = images() if start else None
    updates, total = stage0_plan(history, auto_freeze)
    for e in range(start, len(RADII)):
        t = time.perf_counter()
        frozen = e >= updates
        radius = RADII[min(e, updates - 1)]
        action = "冻结分类" if frozen else ("谐波复用 + 定心" if e < GAUGE_EPOCHS else "谐波复用")
        detail = f"半集 {h + 1} · 第 {e + 1}/{total} 轮 · R={radius} ({FOV / radius:.1f} Å) · {action}"
        prog.send("Stage 0", detail, 0, n, now=True)
        grid = f.polar_grid(radius)
        model = c2.PolarClass2D(templates, grid=grid, matrix_dtype=torch.float16)
        taper = size_search_weight(grid.radii, diameter_angstrom=diam, box_angstrom=FOV)
        model = tapered_model(model, taper)
        update = (
            c2.PolarClass2DNormal(
                grid, n_classes, oversample=model.scorer.oversample,
                interpolation=model.scorer.interpolation, half_angle=True,
            )
            if not frozen
            else None
        )
        order = torch.randperm(n, generator=gen).to(DEV)
        prev = mu.clone()
        moments, poses = [], []
        for lo in range(0, n, 64):
            ix = order[lo : lo + 64]
            m_b, s_b, b_b, p_b, stat, pose = class_batch(
                model, grid, obs[ix], ct[ix], noise, centers[ix], wide[ix],
                e, SEED + h * 1000000 + e * 10000 + lo // 64, update,
            )
            if stat is not None:
                moments.append(stat)
                poses.append(pose)
            mu[ix], sigma[ix], edge[ix], pcls[ix] = m_b, s_b, b_b, p_b
            wide[ix] |= b_b >= 0.05
            prog.send("Stage 0", detail, lo + len(ix), n)
        centers = mu.clone()
        applied = 0
        if update is not None:
            new, _ = update.solve(templates, 1.0 / tau[shell], iterations=20, rtol=1e-4)
            gauge = None
            if moments:
                gauge = gauge_center_shift(
                    torch.cat(moments), pcls[order], edge[order],
                    sigma=SHIFT_SIGMA, max_shift_px=1.0, deadband_px=0.4,
                )
            templates, delta, diagnostics = f.stable_stage0_update(
                templates.lerp(new, 0.6), window, radial, radius, cfg, None, gauge=gauge
            )
            if gauge is not None:
                centers[order] = c2.transport_class_centers(mu[order], delta, torch.cat(poses), 256)
                applied = int(diagnostics["applied"].sum())
        del model, update
        if not all(bool(torch.isfinite(x).all()) for x in (templates, mu, sigma, pcls, edge)):
            raise ValueError("Non-finite 2D update")
        if probe:
            return dict(S=mu.cpu(), raw_mean=mu.cpu(), sigma=sigma.cpu(), reliable=(sigma < 2).cpu(),
                        noise=noise.cpu(), tau=tau.cpu())
        rho = images()
        cc = template_cc(previous, rho) if previous is not None and not frozen else None
        previous = rho
        rel = (sigma < 2.0) & (edge < 0.05) & ((mu - prev).norm(dim=1) < 1.5)
        cls_counts = torch.bincount(pcls.argmax(dim=1), minlength=n_classes)
        nonempty = int((cls_counts >= max(8, int(0.005 * n))).sum().item())
        max_cls_frac = float(cls_counts.max().item() / max(1, n))
        sec = time.perf_counter() - t
        row = dict(
            epoch=e + 1,
            radius=radius,
            res_A=round(FOV / radius, 2),
            frozen=frozen,
            template_cc=cc,
            median_shift=float(mu.norm(dim=1).median()),
            p90_shift=float(torch.quantile(mu.norm(dim=1), 0.9)),
            median_sigma=float(sigma.median()),
            edge_fraction=float((edge >= 0.05).float().mean()),
            reliable_fraction=float(rel.float().mean()),
            active_classes=nonempty,
            max_class_fraction=round(max_cls_frac, 4),
            centered_classes=applied,
            seconds=round(sec, 2),
        )
        history.append(row)
        print(
            f"[Stage0 H{h + 1}] ep {e + 1:02d}/{total} R={radius} ({FOV / radius:.1f}A) "
            f"{'FRZ' if frozen else 'UPD'} | rel={row['reliable_fraction']:.3f} "
            f"med_sh={row['median_shift']:.2f}px med_sig={row['median_sigma']:.2f}px "
            f"cls={nonempty}/{n_classes} max_cls={max_cls_frac:.3f} "
            f"cc={cc['median']:.4f}" if cc else
            f"[Stage0 H{h + 1}] ep {e + 1:02d}/{total} R={radius} ({FOV / radius:.1f}A) "
            f"{'FRZ' if frozen else 'UPD'} | rel={row['reliable_fraction']:.3f} "
            f"med_sh={row['median_shift']:.2f}px med_sig={row['median_sigma']:.2f}px "
            f"cls={nonempty}/{n_classes} max_cls={max_cls_frac:.3f}",
            f"| {sec:.1f}s",
            flush=True,
        )
        cl.save_mrc(folder / f"classes_{e + 1:02d}.mrc", rho, PX)
        n_cols = min(8, n_classes)
        n_rows = max(1, n_classes // n_cols)
        grid_imgs = [np.concatenate(rho[j::n_cols][:n_rows], axis=0) for j in range(n_cols)]
        prog.preview(grid_imgs, filename=f"stage0_half{h + 1}_preview.png")
        atomic(folder / "trajectory.json", history)
        updates, total = stage0_plan(history, auto_freeze)
        if e + 1 == total:
            break
        save(
            cp,
            dict(
                epoch=e + 1,
                rng=gen.get_state(),
                templates=templates.cpu(),
                mu=mu.cpu(),
                wide=wide.cpu(),
                centers=centers.cpu(),
                history=history,
                auto_freeze=auto_freeze,
            ),
        )
    save(
        spec,
        dict(
            S=torch.where(rel[:, None], mu, 0.0).cpu(),
            raw_mean=mu.cpu(),
            sigma=sigma.cpu(),
            reliable=rel.cpu(),
            class_prob=pcls.cpu(),
            noise=noise.cpu(),
            tau=tau.cpu(),
            history=history,
            micelle_diag=mic_diag,
            units="px@128",
            auto_freeze=auto_freeze,
        ),
    )


def global_round(
    st, obs, ct, noise, tau, seed_vol, center, j, probe=False, use_micelle=False, wiener_shells=None
):
    radius, r_recon, views, hw, step = GLOBALS[j]
    detail = f"半集 {st.half_id + 1} · 全局 {j + 1}/{len(GLOBALS)} · {views} 视角 ({FOV / radius:.1f} -> {FOV / r_recon:.1f} Å)"
    prog.send("Phase 2", detail, 0, st.N, now=True)
    timer = f.Timer()
    mask_info = None
    with timer.section("template"):
        grid = f.polar_grid(radius)
        v = r.window_and_lowpass(seed_vol, radius)
        if j >= 1 and not probe:
            v_real_np = f.real(v).cpu().numpy()
            mask_h, mask_info = gops.build_half_solvent_mask(
                v_real_np, PX, lp_A=(20.0, 15.0), threshold_frac=0.15, expand_A=10.0, edge_A=12.0
            )
            v = r.strict_lowpass(gops.apply_mask_and_wiener_gpu(v, mask_h, wiener_shells), radius).contiguous()
        else:
            ewin = c2.box_outer_window(D, ndim=3, inner_fraction=36 / 64, outer_fraction=48 / 64, device=DEV)
            v = r.strict_lowpass(f.fourier(f.real(v) * ewin), radius).contiguous()
        scorer = r.PolarRingScorer(v, grid=grid, n_views=views, oversample=2, matrix_dtype=torch.float16)
        ring_rad = grid.coords.norm(dim=-1)
        ring_sh = ring_rad.round().long()
        ring = 1.0 / noise[ring_sh]
        if use_micelle and j >= 1:
            # Gentle 50 A high-pass removes ultra-low-frequency micelle dome without losing 16-50 A global protein envelope.
            r_lo_mic = max(2, int(round(FOV / 50.0)))
            ring = torch.where(ring_sh < r_lo_mic, torch.zeros_like(ring), ring)
        precision = r._source_precision(noise, r_recon)
        offsets = r.build_shift_stencil(hw, step, device=DEV)
    acc = r.InVRAMAccumulator(D)
    rotations = torch.empty((st.N, 3, 3), device=DEV)
    shifts = torch.empty((st.N, 2), device=DEV)
    capture = torch.empty(st.N, device=DEV)
    b = 32 if j == 0 else 64
    for lo in range(0, st.N, b):
        sl = slice(lo, min(st.N, lo + b))
        raw = obs[sl]
        cp = ct[sl]
        choices = (center[sl, None] + offsets[None]).contiguous()
        lp = f.shift_prior(choices, torch.zeros_like(center[sl]), torch.full((len(raw),), 4.0, device=DEV))
        with timer.section("prepare"):
            prep = scorer.prepare_observations(
                raw, cp, shifts=choices, weights=ring, shift_chunk_size=25, fold_energy=True, real_fft=True
            )
        with timer.section("polar_top16"):
            summary = scorer.score_online_lse(
                None,
                prepared_observations=prep,
                topk=16,
                shift_log_prior=lp.contiguous(),
                temperature=1.0,
                view_chunk_size=256,
                row_topk_group=8,
                quadrant_synthesis=True,
            )
            rr, ss, _ = f.decode(summary, scorer, choices)
            del prep
        with timer.section("soft_mstep"):
            r._global_backproject(acc, raw, cp, rr, ss, summary.topk_weights, precision, r_recon, method="auto")
        capture[sl] = summary.captured_mass
        rotations[sl] = rr[:, 0]
        shifts[sl] = ss[:, 0]
        prog.send("Phase 2", detail, sl.stop, st.N)
    volume = r._wiener(acc, tau, r_recon).resolve_conj().resolve_neg().contiguous()
    if not all(bool(torch.isfinite(x).all()) for x in (volume, rotations, shifts, capture)):
        raise ValueError("Nonfinite global assignment")
    return dict(
        V=volume.cpu(),
        R=rotations.cpu(),
        S=(shifts * (D0 / D)).cpu(),
        C=st.ctf.clone(),
        info=dict(
            views=views,
            radius=radius,
            recon_shell=r_recon,
            shift_units="native pixel",
            captured_mass=float(capture.mean()),
            half_mask=mask_info,
            wiener_filtered=wiener_shells is not None,
            timers=timer.records,
        ),
    )


def global_step_half(st, streams, plan, j, *, use_micelle=False, wiener_shells=None):
    h = st.half_id
    path = out / f"global_{j + 1}_half{h + 1}.pt"
    if path.exists():
        return
    s = load(out / f"stage0_half{h + 1}" / "centering.pt")
    first = load(out / "phase1_seed.pt")
    start = 0 if h == 0 else streams[0].N
    rows = slice(start, start + st.N)
    if (
        first["radius"] != plan["shared_seed_shell"]
        or first["shift_units"] != "px@128"
        or not first["row_ids"][rows].equal(st.row_ids)
    ):
        raise ValueError("Phase 1 seed mismatch")
    scale = first["scale"]
    noise, tau = s["noise"].to(DEV) / (scale * scale), s["tau"].to(DEV) / (scale * scale)
    if j == 0:
        seed_vol = first["V"].to(DEV) / scale
        center = first["S_mean"][rows].to(DEV)
    else:
        prev = load(out / f"global_{j}_half{h + 1}.pt")
        seed_vol = prev["V"].to(DEV) / scale
        center = prev["S"].to(DEV) * (D / D0)
        del prev
    obs = dense(st)
    obs.div_(scale)
    ct = ct128(st).to(DEV)
    t_g = time.perf_counter()
    a = global_round(
        st, obs, ct, noise, tau, seed_vol, center, j, use_micelle=use_micelle, wiener_shells=wiener_shells
    )
    a["V"] *= scale
    a["info"]["wall_sec"] = round(time.perf_counter() - t_g, 2)
    a["info"]["grid_center"] = "phase1_S_mean" if j == 0 else "previous_round"
    save(path, a)
    atomic(path.with_suffix(".json"), a["info"])
    print(
        f"[Phase2 H{h + 1}] round {j + 1}/{len(GLOBALS)} ra={GLOBALS[j][0]} rc={GLOBALS[j][1]} "
        f"V={GLOBALS[j][2]} cap={a['info']['captured_mass']:.3f} | {a['info']['wall_sec']}s",
        flush=True,
    )
    vol = f.real(a["V"].to(DEV) / scale).cpu().numpy()
    prog.showmap(vol)
    cl.save_mrc(path.with_suffix(".mrc"), vol, PX)
    del obs, ct, seed_vol, a, vol
    clear()


def real_map(v):
    return fft.fftshift(fft.irfftn(v.cpu().numpy(), workers=3))


def pair(label, *, compute_wiener: bool = False):
    prefix = out / label

    def volume(h):
        return real_map(load(out / f"{label}_half{h}.pt")["V"])

    a, b = volume(1), volume(2)
    apix = APIX * D0 / len(a)
    values = post.raw_fsc(a, b, apix)
    if compute_wiener:
        m1, mi1 = gops.build_half_solvent_mask(a, apix)
        m2, mi2 = gops.build_half_solvent_mask(b, apix)
        wiener_shells, w_stats = gops.compute_gold_standard_wiener_filter(a, b, m1, m2, apix)
        values.update(
            masked_fsc0143_A=w_stats["masked_fsc0143_A"],
            fsc_true_0143_A=w_stats["fsc_true_0143_A"],
            fsc_true_05_A=w_stats["fsc_true_05_A"],
            r_fsc0143=w_stats["r_fsc0143"],
            r_zero=w_stats["r_zero"],
            mask_frac_h1=mi1["mask_fraction"],
            mask_frac_h2=mi2["mask_fraction"],
        )
        atomic(
            out / f"{label}_wiener.json",
            dict(w_stats, wiener_shells=[float(x) for x in wiener_shells], mask_h1=mi1, mask_h2=mi2),
        )
        del m1, m2
    prog.last_fsc = values.get("fsc_true_0143_A") or values["unmasked_fsc0143_A"]
    atomic(prefix.with_suffix(".json"), values)
    avg = (a + b) * 0.5
    cl.save_mrc(prefix.with_suffix(".mrc"), avg, apix)
    prog.showmap(avg)
    ft = values.get("fsc_true_0143_A")
    rz = values.get("r_zero")
    extra = f", FSC_true_0.143 = {ft:.3f} A (r_zero={rz})" if ft is not None else (f", r_zero={rz}" if rz else "")
    print(
        f"[FSC] {label}: unmasked FSC_0.143 = {values['unmasked_fsc0143_A']} A, "
        f"FSC_0.5 = {values['unmasked_fsc05_A']} A{extra}",
        flush=True,
    )
    return values


class Watch:
    def __init__(self, st, phase, detail):
        self.st = st
        self.phase = phase
        self.detail = detail

    def __getattr__(self, k):
        return getattr(self.st, k)

    def read_compact_batch(self, i0, i1, k_needed, device):
        prog.send(self.phase, self.detail, i0, self.st.N)
        return self.st.read_compact_batch(i0, i1, k_needed, device)


def local(st, source, label, spec, polish=False, probe_input=None, *, use_micelle=False):
    h = st.half_id + 1
    phase = "Phase 3"
    target = out / f"{label}_half{h}.pt"
    if probe_input is None and target.exists():
        return
    state = probe_input if probe_input is not None else load(out / f"{source}_half{h}.pt")
    R, S, C = state["R"], state["S"], state["C"]
    V_raw = state["V"].to(DEV).resolve_conj().resolve_neg().contiguous()
    d, ra_spec, rc, step, cone, hw, dx, bs, max_rk = spec
    dev = torch.device(DEV)
    d_src = int(V_raw.shape[0])
    apix_src = APIX * D0 / d_src
    prev_rc = int(state.get("info", {}).get("recon_shell", state.get("info", {}).get("radius", d_src // 2 - 1)))

    # Strictly per-half independent soft solvent mask + 1D gold-standard radial Wiener filter (zero cross-half 3D leakage).
    wiener_shells = None
    r_zero = None
    mask_info = None
    if probe_input is None:
        w_path = out / f"{source}_wiener.json"
        if w_path.exists():
            w_doc = json.loads(w_path.read_text(encoding="utf8"))
            wiener_shells = np.asarray(w_doc["wiener_shells"], dtype=np.float32)
            r_zero = w_doc.get("r_zero")
        v_src_real = real_map(state["V"])
        mask_h, mask_info = gops.build_half_solvent_mask(v_src_real, apix_src)
        V = gops.apply_mask_and_wiener_gpu(V_raw, mask_h, wiener_shells)
        del v_src_real, mask_h, V_raw
    else:
        V = V_raw

    # Dynamically cap r_align to previous reconstruction shell and gold-standard FSC signal ceiling.
    ra_cap = min(int(ra_spec), prev_rc, d_src // 2 - 1)
    ra_floor = min(ra_cap, max(12, int(round(FOV / 8.0))))
    if r_zero is not None and probe_input is None:
        ra = min(ra_cap, max(ra_floor, int(r_zero) + 2))
    else:
        ra = ra_cap
    ra = max(8, min(ra, rc, d_src // 2 - 1))

    detail = f"半集 {h} · " + ("末轮精修" if polish else f"局部 {label[-1]}/{len(PYRAMID)}") + f" · {d}³ (ra={ra})"
    prog.send(phase, detail + " · 估计噪声", 0, st.N, now=True)
    inv = gops.estimate_half_shell_noise_variance_d0(
        st, V, R, S, C, ra, dev, d0=D0, batch_size=min(96, st.N)
    ).reciprocal().contiguous()
    opts = {}
    if polish:
        r_df_min = max(8, int(round(FOV / 8.0)))
        r_df_max = min(R_MAX - 1, max(int(round(FOV / 4.2)), ra))
        C, df = gops.run_defocus_polish_half_d0(
            Watch(st, phase, f"半集 {h} · 逐颗粒欠焦修正"), V, R, S, C, inv, dev,
            d0=D0, r_min=r_df_min, r_max=r_df_max, batch_size=96,
        )
        opts = dict(sigma_rot_deg=0.35, sigma_shift_px=0.25)
        V_ctf, vr_ctf, recon = gops.reconstruct_half_compact_d0(
            Watch(st, phase, f"半集 {h} · 更新 CTF 后回投"), R, S, C, inv, D0, R_MAX, dev,
            d0=D0, batch_size=96, max_shell_r=R_MAX, tau_reg_scale=0.005,
        )
        mask_ctf, mask_info = gops.build_half_solvent_mask(vr_ctf.cpu().numpy(), APIX)
        V = gops.apply_mask_and_wiener_gpu(V_ctf, mask_ctf, wiener_shells)
        del V_ctf, vr_ctf, mask_ctf
        clear()
    prog.send(phase, detail, 0, st.N, now=True)
    R, S, vf, vr, info = gops.run_local_cone_em_stage_half_d0(
        Watch(st, phase, detail), V, R, S, C, inv, d, ra, rc, step, cone, hw, dx, dev,
        d0=D0, batch_size=bs, tau_reg_scale=0.005 if rc == R_MAX else 0.015,
        micelle_fov=(FOV if use_micelle else None),
        max_rot_keep=max_rk,
        **opts,
    )
    if not all(bool(torch.isfinite(x).all()) for x in (R, S, C, vf)):
        raise ValueError("Nonfinite local result")
    if probe_input is not None:
        atomic(out / "local_check.json", info)
        return
    if polish:
        info.update(defocus=df, reconstruction=recon)
    info.update(
        align_shell=ra,
        align_shell_spec=ra_spec,
        source_r_zero=r_zero,
        recon_shell=rc,
        apix=APIX * D0 / d,
        half_mask=mask_info,
        wiener_filtered=wiener_shells is not None,
    )
    cl.save_mrc(target.with_suffix(".mrc"), vr.cpu().numpy(), APIX * D0 / d)
    atomic(target.with_suffix(".json"), info)
    save(target, dict(R=R, S=S, C=C, V=vf.cpu(), info=info, ids=st.row_ids))
    print(
        f"[Phase3 H{h}] {label} D={d} ra={ra}/{ra_spec} rc={rc} estep={info['estep']} "
        f"rot={info['mean_retained_rotations']} | wall={info['wall_sec']}s "
        f"(E={info['gpu_estep_sec']}s, M={info['gpu_mstep_sec']}s, method={info['mstep_check']['method']})",
        flush=True,
    )
    prog.send(phase, detail, st.N, st.N)


def run(a):
    global io, torch, np, ab, c2, cl, f, r, fft, post, gops, out, prog
    out = a.out.resolve()
    cache = a.cache.resolve()
    if a.prepare:
        from benchmarks.cryoem.empiar10786_blind_io import prepare

        if (out / "blind_gpcr_inputs.pt").exists():
            raise FileExistsError("Refusing to replace sanitized GPCR inputs")
        rec = prepare(cache, out, pilot=a.pilot)
        print(f"[GPCR-Prepare] Sanitized {rec['particles']} particles ({rec['counts']}) -> {out}", flush=True)
        return

    guard(cache)
    if not a.probe and not a.stage0_only and (out / "run.json").exists() != a.resume:
        raise ValueError("Use a fresh prepared folder, or --resume only for this run")
    if a.probe:
        out = out / "probe"
        out.mkdir(exist_ok=True)
    elif a.stage0_only:
        out.mkdir(parents=True, exist_ok=True)

    prog = Progress(out)
    prog.send("启动", "正在加载 GPCR 盲重构算子", now=True)
    try:
        import numpy as np
        from scipy import fft
        import torch
        from benchmarks.cryoem import empiar10028_blind_post as post
        from benchmarks.cryoem import empiar10335_fused_refine as r
        from benchmarks.cryoem import empiar10786_blind_io as io
        from benchmarks.cryoem import gpcr_local_ops as gops
        from benchmarks.cryoem import run_empiar10028_closed_loop_v2 as cl
        from benchmarks.cryoem import run_empiar10335_fused_blind as f
        from triton_cryoem import ab_initio as ab, class2d as c2

        f.PIXEL = r.PIXEL = PX
        torch.set_num_threads(3)
        torch.set_grad_enabled(False)
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("ROCm device unavailable")

        # Note: a.out holds blind_gpcr_inputs.pt (even when --probe writes under a.out/probe).
        streams = [io.Stream(cache, a.out, h, subset_n=a.subset) for h in (0, 1)]
        if not a.pilot and a.subset is None and sum(st.N for st in streams) != TOTAL_N:
            raise ValueError(f"Expected {TOTAL_N} particles, found {sum(st.N for st in streams)}")
        plan = gops.phase1_settings(
            sum(st.N for st in streams), fov=FOV, q=a.phase1_q, limit=a.phase1_max_shell, seed=SEED
        )

        if a.probe:
            st = streams[0]
            st.N = 32
            st.ctf = st.ctf[:32].clone()
            st.row_ids = st.row_ids[:32].clone()
            st.scales = st.scales[:32].copy()
            ss = stage0(st, probe=True, auto_freeze=a.stage0_auto_freeze, n_classes=a.classes, mass_kda=a.mass_kda)
            clear()
            v, center = gops.train_phase1_gpcr(
                [st], [ss], out, prog, save, load, atomic, cl.save_mrc, ct128, plan, probe=True
            )
            obs = dense(st)
            ct = ct128(st).to(DEV)
            noise, tau = prior(obs, ct)
            tmp = global_round(st, obs, ct, noise, tau, v, center, 0, True, use_micelle=(a.micelle != "off"))
            local(st, "", "local_1", PYRAMID[0], probe_input=tmp, use_micelle=(a.micelle != "off"))
            prog.send("预检", "GPCR 32 颗粒全链路单批校验完成", 1, 1, status="complete")
            print("[GPCR-Probe] PASS (Stage0 -> Phase1 -> Phase2 -> Local1, 32 particles)", flush=True)
            return

        if a.stage0_only:
            stamps = {}
            target_streams = [streams[a.only_half - 1]] if a.only_half else streams
            t_s0 = time.perf_counter()
            for st in target_streams:
                th = time.perf_counter()
                stage0(st, auto_freeze=a.stage0_auto_freeze, n_classes=a.classes, mass_kda=a.mass_kda)
                clear()
                stamps[f"stage0_half{st.half_id + 1}"] = round(time.perf_counter() - th, 2)
            stamps["stage0_total"] = round(time.perf_counter() - t_s0, 2)
            atomic(out / "stage0_pilot_summary.json", dict(
                subset_per_half=a.subset,
                halves=[st.N for st in target_streams],
                classes=a.classes,
                mass_kda=a.mass_kda,
                radii=RADII,
                elapsed=stamps,
                peak_gib=round(prog.peak, 3),
            ))
            prog.send("Stage 0 试跑完成", "请检查收敛曲线与二维类平均预览", 1, 1, status="complete")
            print(f"[GPCR-Stage0-Pilot] DONE in {stamps['stage0_total']}s (peak={prog.peak:.2f} GiB)", flush=True)
            return

        cfg = dict(
            dataset="EMPIAR-10786",
            n=sum(st.N for st in streams),
            halves=[st.N for st in streams],
            seed=SEED,
            white_noise=True,
            source="unaligned compact spectra",
            prior_pose=False,
            prior_translation=False,
            external_reference=False,
            symmetry="C1",
            box=D0,
            apix=APIX,
            mass_kda=a.mass_kda,
            stage0=RADII,
            stage0_auto_freeze=a.stage0_auto_freeze,
            micelle_mode=a.micelle,
            phase1=plan,
            phase2=GLOBALS,
            pyramid=PYRAMID,
            final=POLISH,
            device=torch.cuda.get_device_name(),
            framework=str(torch.__version__),
            rocm=str(torch.version.hip),
            sanitized_sha256=digest(out / "blind_gpcr_inputs.pt"),
            driver_sha256=digest(Path(__file__)),
        )
        runfile = out / "run.json"
        if a.resume:
            prev = json.loads(runfile.read_text(encoding="utf8"))
            if prev["sanitized_sha256"] != cfg["sanitized_sha256"]:
                raise ValueError("Sanitized inputs changed on resume")
            prog.start = prev["start"]
        else:
            atomic(runfile, dict(cfg, start=prog.start))

        timepath = out / "timing.json"
        stamps = json.loads(timepath.read_text(encoding="utf8")) if a.resume and timepath.exists() else {}

        def mark(name):
            stamps[name] = round(time.time() - prog.start, 3)
            atomic(timepath, stamps)

        for st in streams:
            stage0(st, auto_freeze=a.stage0_auto_freeze, n_classes=a.classes, mass_kda=a.mass_kda)
            clear()
            mark("stage0_half" + str(st.half_id + 1))

        states = [load(out / f"stage0_half{h + 1}" / "centering.pt") for h in range(len(streams))]
        diags = [s.get("micelle_diag", {}) for s in states]
        avg_p35 = sum(float(d.get("power_35A_over_8A", 0.0)) for d in diags) / max(1, len(diags))
        detected = any(bool(d.get("micelle_detected", False)) for d in diags)
        use_micelle = True if a.micelle == "on" else (detected if a.micelle == "auto" else False)
        if a.micelle == "off" and detected:
            print(
                f"[Micelle-Hint] Strong 35A/8A ratio ({avg_p35:.2f}x) detected; consider --micelle on.",
                flush=True,
            )
        print(
            f"[Micelle] mode={a.micelle}, active={use_micelle}, mean_P35/P8={avg_p35:.3f}",
            flush=True,
        )
        run_meta = json.loads(runfile.read_text(encoding="utf8"))
        run_meta.update(micelle_active=use_micelle, micelle_diagnostic=diags)
        atomic(runfile, run_meta)

        gops.train_phase1_gpcr(streams, states, out, prog, save, load, atomic, cl.save_mrc, ct128, plan, probe=False)
        clear()
        mark("phase1")

        metrics = {}
        source = ""
        for j in range(len(GLOBALS)):
            w_prev = None
            if j >= 1 and (out / f"global_{j}_wiener.json").exists():
                w_prev = np.asarray(
                    json.loads((out / f"global_{j}_wiener.json").read_text(encoding="utf8"))["wiener_shells"],
                    dtype=np.float32,
                )
            for st in streams:
                global_step_half(st, streams, plan, j, use_micelle=use_micelle, wiener_shells=w_prev)
            source = f"global_{j + 1}"
            metrics[source] = pair(source, compute_wiener=True)
            mark(source)

        for j, spec in enumerate([*PYRAMID, POLISH]):
            polish = j == len(PYRAMID)
            label = "polished" if polish else f"local_{j + 1}"
            for st in streams:
                local(st, source, label, spec, polish, use_micelle=use_micelle)
                clear()
            metrics[label] = pair(label, compute_wiener=not polish)
            mark(label)
            source = label

        prog.send("后处理", "锁定最终半图，计算掩膜与 Chen 2013 相位随机化 FSC", now=True)
        halves = []
        hashes = {}
        for h in (1, 2):
            name = f"polished_half{h}"
            hashes[name] = digest(out / (name + ".pt"))
            halves.append(real_map(load(out / (name + ".pt"))["V"]))
        atomic(out / "frozen.json", hashes)
        final = post.postprocess(*halves, APIX, out / "postprocess")
        mark("postprocess")
        atomic(out / "results.json", dict(final=final, rounds=metrics, elapsed=stamps, peak_gib=round(prog.peak, 3)))
        prog.last_fsc = final.get("chen2013_fsc_true_0143_A")
        prog.send("已完成", "GPCR 零先验端到端重构与 FSC 已保存", 1, 1, status="complete")
        print(
            f"[GPCR-Blind] COMPLETE | total={stamps['postprocess']}s | "
            f"FSC_true_0.143={final.get('chen2013_fsc_true_0143_A')} A | "
            f"unmasked={final.get('unmasked_fsc0143_A')} A | peak={prog.peak:.2f} GiB",
            flush=True,
        )
    except Paused:
        prog.send("已暂停", "保留已完成检查点", status="paused", now=True)
    except BaseException as exc:
        (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        prog.send("异常", str(exc)[:120], status="error", error=f"{type(exc).__name__} {exc}"[:160], now=True)
        raise


if __name__ == "__main__":
    run(parse_args())

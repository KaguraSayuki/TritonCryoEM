"""Phase 2/3 gold-standard FSC, local refinement, and frozen blind manifest for EMPIAR-10335."""
from __future__ import annotations

import gc
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]

from benchmarks.cryoem.run_empiar10335_fused_blind import (
    D,
    Timer,
    jsave,
    load_inputs,
    real,
    save_map,
)
from triton_cryoem.ab_initio import _translation_phase
from triton_cryoem.blind_diagnostics import (
    convergence_gate,
    first_fsc_crossing,
    morphology,
    shell_fsc,
)
from triton_cryoem.refinement_v2 import (
    InVRAMAccumulator,
    _backproject_source_whitened_v2,
    accumulate_whitened_soft_mstep_batch,
    build_bcc_so3_cone_grid,
    build_shift_stencil,
    select_posterior_topk,
    triton_estep_local_cone,
    triton_estep_local_cone_rescorable,
    triton_refine_defocus_1d,
)
from triton_cryoem.relion_bridge import compact_disk, unfiltered_real_map
from triton_cryoem.symmetry import build_point_group, symmetrize_volume_fourier


def _ref():
    return sys.modules["benchmarks.cryoem.empiar10335_fused_refine"]


def radial_grid(*args, **kwargs):
    return _ref().radial_grid(*args, **kwargs)


def _read_json(path):
    return _ref()._read_json(path)


def _snapshot(path, payload):
    return _ref()._snapshot(path, payload)


def _source_precision(*args, **kwargs):
    return _ref()._source_precision(*args, **kwargs)


def _wiener(*args, **kwargs):
    return _ref()._wiener(*args, **kwargs)


def _phase_modes(*args, **kwargs):
    return _ref()._phase_modes(*args, **kwargs)


def _operator_modes(*args, **kwargs):
    return _ref()._operator_modes(*args, **kwargs)


def window_and_lowpass(*args, **kwargs):
    return _ref().window_and_lowpass(*args, **kwargs)


def _soft_fsc_mask(a, b, pixel):
    from scipy.ndimage import binary_dilation, distance_transform_edt
    size = len(a)
    r = radial_grid(size).numpy()
    low = np.fft.irfftn(np.fft.rfftn((a+b)/2)*(r <= size*pixel/15.), s=a.shape, axes=(0, 1, 2)).real
    binary = np.abs(low) > .12*np.max(np.abs(low))
    binary = binary_dilation(binary, iterations=3)
    distance = distance_transform_edt(~binary)
    return .5+.5*np.cos(np.pi*np.clip(distance/6, 0, 1))


def gold_standard_fsc(a, b, *, pixel=None, seed=10335091, replicates=8, mask=None):
    """Phase-randomization correction, optionally holding a supplied mask fixed."""
    if pixel is None:
        pixel = _ref().PIXEL
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 3 or len(set(a.shape)) != 1:
        raise ValueError("Gold-standard FSC requires matching cubic maps")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or replicates < 2:
        raise ValueError("Finite maps and at least two null replicates required")
    unmasked = shell_fsc(a, b)
    if mask is None:
        mask = _soft_fsc_mask(a, b, pixel)
    else:
        mask = np.asarray(mask)
        if (mask.shape != a.shape or not np.isfinite(mask).all()
                or mask.min() < 0 or mask.max() > 1 or not mask.any()):
            raise ValueError("Expected a finite, nonempty FSC mask in [0, 1] matching the maps")
    masked = shell_fsc(a*mask, b*mask)
    crossings = np.flatnonzero((unmasked < .8)&(np.arange(len(unmasked)) >= 8))
    size = len(a)
    random_start = int(crossings[0]) if len(crossings) else max(2, size//6)
    random_start = min(random_start, max(2, size//2-5))
    high = radial_grid(size).numpy() > random_start
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(replicates):
        maps = []
        for v in (a, b):
            fv = np.fft.rfftn(v)
            noise = np.fft.rfftn(rng.standard_normal(v.shape))
            phase = noise/np.maximum(abs(noise), 1e-30)
            maps.append(np.fft.irfftn(np.where(high, abs(fv)*phase, fv), s=v.shape, axes=(0, 1, 2)).real)
        nulls.append(shell_fsc(maps[0]*mask, maps[1]*mask))
    nulls = np.asarray(nulls)
    average = nulls.mean(0)
    true = masked.copy()
    correction_start = min(random_start+3, len(true))
    true[correction_start:] = (masked[correction_start:]-average[correction_start:])/np.maximum(1-average[correction_start:], 1e-12)
    resolutions = {name: {str(t): first_fsc_crossing(curve, t, pixel) for t in (.5, .143)}
                   for name, curve in (("unmasked", unmasked), ("FSC_true", true))}
    return dict(unmasked=unmasked, masked=masked, FSC_true=true,
        phase_randomized_masked_mean=average, phase_randomized_masked_sd=nulls.std(0, ddof=1),
        randomization_start_shell=random_start, correction_start_shell=correction_start,
        null_replicates=replicates, resolutions_A=resolutions, mask_fraction=float(mask.mean()),
        common_seed_cutoff_A=6., shared_seed_exclusion_A=6.,
        independence="Halves have disjoint particles and independent updates; only <=6 A Fourier seed was shared",
        interpretation="A common low-frequency seed and alignment may induce bias; internal FSC alone does not establish the correct fold")


def _phase2_gate(maps, fsc):
    average = (real(maps[0])+real(maps[1]))/2
    shape = morphology(average.cpu().numpy(), .98*D/2)
    gate = convergence_gate(shape, unmasked=fsc["unmasked"], true_fsc=fsc["FSC_true"],
                            pixel=_ref().PIXEL, independent_halves=True)
    return dict(morphology=shape, gate=gate)




def require_phase2():
    _ref().require_phase1()
    path = _ref().OUT/"phase2"
    if not (path/"metrics.json").is_file() or not _read_json(path/"metrics.json").get("complete"):
        raise RuntimeError("Phase 2 must complete before local refinement")
    if not _read_json(path/"blind_gate.json").get("gate", {}).get("phase3_allowed"):
        raise RuntimeError("Phase 2 independent-half FSC/morphology gate failed")


def _symmetry_branch():
    result = _read_json(_ref().OUT/"phase2/symmetry_detection.json")
    proposals = result.get("proposed_groups", [])
    if not proposals:
        return None, None, None
    chosen = proposals[0]
    record = next(row for row in result["candidates"] if row["name"] == chosen)
    frame = torch.as_tensor(record["U_align"], device="cuda", dtype=torch.float32)
    canonical = build_point_group(chosen, device="cuda")
    center = torch.as_tensor(record.get("center_xyz_px", (0., 0., 0.)),
                             device=frame.device, dtype=frame.dtype)
    return chosen, frame.T[None]@canonical@frame[None], center


def _oversampled_observations(full, flat_os, *, fp64, d_os=None):
    """Preserve shifts in pixels and the original FFT normalization on the 1.5x padded grid."""
    d_in = int(full.shape[-2])
    d_pad = d_in + d_in // 2 if d_os is None else int(d_os)
    pad = (d_pad - d_in) // 2
    if fp64:
        full = full.to(torch.complex128)
    image = torch.fft.fftshift(torch.fft.irfft2(full, s=(d_in, d_in)), dim=(-2, -1))
    image = F.pad(image, (pad, pad, pad, pad))
    padded = torch.fft.rfft2(torch.fft.ifftshift(image, dim=(-2, -1)))
    return padded.flatten(1)[:, flat_os].contiguous()


def local_pass(volume, ids, observations, ctf, rotations, shifts, noise, tau, *,
               step, cone, shift_step, radius, polish, group, batch, timer, path,
               mstep_method="auto", factorized_estep=None):
    state = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None
    factorized_estep, _, mstep_method = _operator_modes(state, factorized_estep, None, mstep_method)
    if state is not None:
        if "operators" in state:
            timer.records = state["operators"]
        rotations[ids], shifts[ids], ctf[ids] = state["R"].cuda(), state["S"].cuda(), state["ctf"].cuda()
        if state.get("done"):
            return state["V"].cuda(), state["info"], state.get("final")
    q, rot_prior = build_bcc_so3_cone_grid(step, cone, device="cuda")
    offsets = build_shift_stencil(1, shift_step, device="cuda")
    flat, kx, ky = compact_disk(D, math.ceil(radius), torch.device("cuda"))
    active = kx.float().square()+ky.float().square() <= radius**2
    flat, kx, ky = flat[active], kx[active].contiguous(), ky[active].contiguous()
    shell = (kx.float().square()+ky.float().square()).sqrt().round().long()
    precision = 1/noise[shell]
    precision[(kx == 0)&(ky == 0)] = 0
    # Compact grid contains independent Hermitian modes, each with multiplicity 2.
    likelihood_weight = 2*precision
    d_os = D + D // 2
    r_os = d_os // 2 - 3
    acc, acc_os = InVRAMAccumulator(D), InVRAMAccumulator(d_os) if polish else None
    if polish:
        flat_os, kx_os, ky_os = compact_disk(d_os, r_os, torch.device("cuda"))
        precision_os = _source_precision(noise, float(r_os), size=d_os)[flat_os]
    first, changes, edges, mass = 0, [], [], []
    if state is not None:
        first, changes, edges, mass = state["next"], state["changes"], state["edges"], state["mass"]
        acc.num, acc.den = state["num"].cuda(), state["den"].cuda()
        if polish:
            acc_os.num, acc_os.den = state["num_os"].cuda(), state["den_os"].cuda()
    started = time.perf_counter()
    alignment = window_and_lowpass(volume, radius)
    if polish:
        delta = torch.linspace(-400, 400, 17, device=volume.device)
    elapsed_prior = float(state.get("wall_seconds", 0.)) if state is not None else 0.
    if state is not None and "operators" in state:
        timer.records = state["operators"]
    for lo in range(first, len(ids), batch):
        if (_ref().OUT/"STOP").exists():
            raise RuntimeError("Stop requested; current durable checkpoint retained")
        ix = ids[lo:lo+batch]
        full = observations[ix]
        compact = full.flatten(1)[:, flat].contiguous()
        rb, sb = rotations[ix].clone(), shifts[ix].clone()
        with timer.section("local_cone_estep"):
            cone_args = (alignment, compact, rb, sb, ctf[ix].contiguous(),
                         q, offsets, kx, ky, likelihood_weight)
            if factorized_estep and polish:
                score, rescore = triton_estep_local_cone_rescorable(*cone_args, d0=D)
            else:
                score = triton_estep_local_cone(*cone_args, d0=D, paired_shifts=factorized_estep)
            post = select_posterior_topk(score, rot_prior, mass_target=.999, max_rot_keep=8)
        rotations[ix], shifts[ix] = rb@q[post["best_j"]], sb+offsets[post["best_q"]]
        mass.extend(post["retained_mass"].cpu().tolist())
        if polish:
            with timer.section("defocus_refinement_1d"):
                score_df = triton_refine_defocus_1d(alignment, compact, rotations[ix].contiguous(),
                    shifts[ix].contiguous(), ctf[ix].contiguous(), delta, kx, ky, likelihood_weight,
                    d0=D, method="paired" if factorized_estep else "baseline")
                update = delta[score_df.argmin(1)]
                ctf[ix, :2] += update[:, None]
                # Recompute pose posterior using the updated CTF before the M-step.
                if factorized_estep:
                    score = rescore(ctf[ix].contiguous())
                    del rescore
                else:
                    score = triton_estep_local_cone(alignment, compact, rb, sb, ctf[ix].contiguous(),
                        q, offsets, kx, ky, likelihood_weight, d0=D, paired_shifts=False)
                post = select_posterior_topk(score, rot_prior, mass_target=.999, max_rot_keep=8)
                rotations[ix], shifts[ix] = rb@q[post["best_j"]], sb+offsets[post["best_q"]]
            changes.extend(update.cpu().tolist())
            edges.extend((update.abs() >= 400).cpu().tolist())
        with timer.section("local_soft_mstep"):
            accumulate_whitened_soft_mstep_batch(acc, compact, rb, sb, ctf[ix].contiguous(),
                q, offsets, post, kx, ky, precision, d0=D, fourier_radius_cutoff=radius,
                symmetry_group=group, method=mstep_method)
        if polish:
            with timer.section("oversampled_soft_mstep_1p5x"):
                padded = _oversampled_observations(full, flat_os, fp64=group is None, d_os=d_os)
                accumulate_whitened_soft_mstep_batch(acc_os, padded, rb, sb, ctf[ix].contiguous(),
                    q, offsets, post, kx_os, ky_os, precision_os, d0=d_os, fourier_radius_cutoff=float(r_os),
                    symmetry_group=group, method=mstep_method)
        print("Local", path.stem, lo+len(ix), "/", len(ids), "step", step, flush=True)
        if ((lo//batch+1) % 16 == 0) and lo+len(ix) < len(ids):
            payload = dict(done=False, next=lo+len(ix), num=acc.num, den=acc.den,
                factorized_estep=factorized_estep, mstep_method=mstep_method,
                R=rotations[ids], S=shifts[ids], ctf=ctf[ids], changes=changes, edges=edges, mass=mass,
                wall_seconds=elapsed_prior+time.perf_counter()-started, operators=timer.records)
            if polish:
                payload.update(num_os=acc_os.num, den_os=acc_os.den)
            _snapshot(path, payload)
    with timer.section("local_linear_wiener"):
        result = _wiener(acc, tau, radius)
    final = None
    if polish:
        numerator, normal = acc_os.finalize_fp64()
        spectrum = torch.where(normal > 1e-8, numerator/normal.clamp_min(1e-8), 0).to(torch.complex64)
        final = unfiltered_real_map(spectrum, D)
    info = dict(step_degrees=step, cone_radius_degrees=cone, shift_step_px=shift_step,
        requested_mstep=mstep_method, factorized_estep=factorized_estep,
        retained_mass_min=float(min(mass)), defocus_change_median_A=float(np.median(changes)) if changes else None,
        defocus_boundary_fraction=float(np.mean(edges)) if edges else None,
        wall_seconds=elapsed_prior+time.perf_counter()-started, peak_vram_bytes=torch.cuda.max_memory_allocated())
    _snapshot(path, dict(done=True, V=result, final=final, R=rotations[ids], S=shifts[ids], ctf=ctf[ids], info=info,
                         factorized_estep=factorized_estep, mstep_method=mstep_method,
                         operators=timer.records))
    return result, info, final


def phase3(args, branch="c1"):
    _ref().require_phase2()
    path = _ref().OUT/"phase3"/branch
    path.mkdir(parents=True, exist_ok=True)
    group, selected = None, "C1"
    if branch == "auto":
        selected, group, center = _symmetry_branch()
        if selected is None:
            jsave(path/"status.json", dict(state="no_detection", selected_group=None,
                reason="No nontrivial blind detector proposal; no known symmetry was imposed"))
            return 0
    timer = Timer()
    observations, original_ctf, noise, tau = load_inputs(timer)
    ctf = original_ctf.clone()
    half = np.load(_ref().INPUT/"half_ids.npy")
    half_ids = [torch.as_tensor(np.flatnonzero(half == h), device="cuda") for h in (0, 1)]
    state = torch.load(_ref().OUT/"phase2/state.pt", map_location="cpu", weights_only=False)
    maps, rotations, shifts = [v.cuda() for v in state["V"]], state["R"].cuda(), state["S"].cuda()
    if group is not None:
        shifts += torch.einsum("nji,j->ni", rotations, center)[:, [1, 0]]
        maps = [symmetrize_volume_fourier(v * _translation_phase(v, -center), group,
                                          r_cut=D*_ref().PIXEL/2.7) for v in maps]
    statepath = path/"state.pt"
    history, begin, accumulated, final = [], 0, 0., [None, None]
    saved = torch.load(statepath, map_location="cpu", weights_only=False) if statepath.exists() else None
    factorized_estep, _, mstep_method = _phase_modes(args, saved, path/"local_0_half1.pt", local=True)
    if saved is not None:
        maps, rotations, shifts = [v.cuda() for v in saved["V"]], saved["R"].cuda(), saved["S"].cuda()
        ctf, history, begin = saved["ctf"].cuda(), saved["history"], saved["completed_iterations"]
        timer.records, accumulated = saved["operators"], saved["compute_seconds"]
        final = saved["final"]
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    schedule = [(1., 2.8, .75), (.7, 1.4, .5), (.5, 1., .5), (.32, .64, .25)]
    for index, (step, cone, ss) in enumerate(schedule):
        if index < begin:
            continue
        for h in (0, 1):
            maps[h], info, unfiltered = local_pass(maps[h], half_ids[h], observations, ctf,
                rotations, shifts, noise, tau, step=step, cone=cone, shift_step=ss,
                radius=60., polish=index == len(schedule)-1, group=group, batch=args.batch,
                timer=timer, path=path/f"local_{index}_half{h+1}.pt",
                mstep_method=mstep_method, factorized_estep=factorized_estep)
            if unfiltered is not None:
                final[h] = unfiltered
            history.append(dict(iteration=index, half=h, **info))
        _snapshot(statepath, dict(V=maps, R=rotations, S=shifts, ctf=ctf, history=history,
            factorized_estep=factorized_estep, mstep_method=mstep_method,
            completed_iterations=index+1, operators=timer.records, final=final,
            compute_seconds=accumulated+time.perf_counter()-started))
    if any(v is None for v in final):
        raise RuntimeError("Missing final independent unfiltered half-map")
    for h in (0, 1):
        save_map(path/f"half{h+1}_unfiltered.mrc", torch.as_tensor(final[h]))
    save_map(path/"final.mrc", torch.as_tensor((final[0]+final[1])/2))
    np.savez(path/"assignments.npz", R=rotations.cpu().numpy(), S=shifts.cpu().numpy(),
             ctf=ctf.cpu().numpy(), half=half)
    fsc = gold_standard_fsc(*final)
    jsave(path/"internal_fsc.json", fsc)
    jsave(path/"metrics.json", dict(complete=True, selected_group=selected,
        compute_seconds=accumulated+time.perf_counter()-started, operators=timer.records,
        peak_vram_bytes=torch.cuda.max_memory_allocated(), history=history, oversampling=1.5,
        gridding_correction="Exact Cartesian trilinear sinc^2 deapodization after crop to128",
        symmetry_matrices_in_map_xyz=None if group is None else group,
        final_reconstruction="Source-noise-whitened posterior num/den; no final ridge; independent unfiltered maps",
        intermediate_reconstruction="Explicit spectral tau^{-1} ridge on summed sufficient statistics",
        symmetry_selection="Blind candidate proposal; detector does not certify symmetry equivalence",
        ctf_coordinates="Effective coordinates of blind ctf.npy; no deposited defocus used"))
    jsave(path/"status.json", dict(state="completed", selected_group=selected))
    return 0


def freeze_blind_manifest():
    _ref().require_phase2()
    stage0 = _ref().OUT/"stage0/metrics.json"
    if not stage0.is_file() or not _read_json(stage0).get("complete"):
        raise RuntimeError("Stage 0 is incomplete")
    branches = []
    for name in ("c1", "auto"):
        path = _ref().OUT/"phase3"/name
        if not (path/"status.json").exists():
            raise RuntimeError("Both local branches must reach a terminal state before freeze")
        status = _read_json(path/"status.json")
        terminal = status.get("state")
        if terminal not in ("completed", "no_detection") or (name == "c1" and terminal != "completed"):
            raise RuntimeError("Invalid final branch status")
        entry = dict(name=name, selected_group=status.get("selected_group"), state=terminal)
        if terminal == "completed":
            expected = [path/"final.mrc", path/"half1_unfiltered.mrc", path/"half2_unfiltered.mrc", path/"assignments.npz"]
            if not all(x.is_file() for x in expected):
                raise RuntimeError("Final branch artifacts are missing")
            entry.update(final_map=str(expected[0].relative_to(_ref().OUT)),
                half_maps=[str(p.relative_to(_ref().OUT)) for p in expected[1:3]],
                assignments=str(expected[3].relative_to(_ref().OUT)))
        branches.append(entry)

    def digest(p):
        sha = hashlib.sha256()
        with p.open("rb") as handle:
            for block in iter(lambda: handle.read(8*1024*1024), b""):
                sha.update(block)
        return dict(sha256=sha.hexdigest(), size_bytes=p.stat().st_size)

    files = {}
    # The manifest binds every experiment output already present, excluding
    # its own previous value and transient files. Protected data are never read.
    for p in sorted(_ref().OUT.rglob("*")):
        if p.is_file() and p.name not in ("blind_manifest.json", "blind_manifest.sha256") and p.suffix != ".tmp":
            files[str(p.relative_to(_ref().OUT)).replace("\\", "/")] = digest(p)
    sources = [REPO / "benchmarks/cryoem/empiar10335_fused_refine.py", REPO/"benchmarks/cryoem/run_empiar10335_fused_blind.py",
               REPO/"triton_cryoem/polar_ring_fft.py", REPO/"triton_cryoem/class2d.py",
               REPO/"triton_cryoem/bayesian.py", REPO/"triton_cryoem/refinement_v2.py",
               REPO/"triton_cryoem/blind_diagnostics.py", REPO/"triton_cryoem/symmetry.py",
               REPO/"triton_cryoem/ab_initio.py", REPO/"triton_cryoem/polar_template_builder.py"]
    manifest = dict(schema_version=1, completed=True, frozen_unix=time.time(),
        reference_or_oracle_accessed=False, guard_active=bool(sys._fused_blind_guard),
        files=files, sources={str(p.relative_to(REPO)).replace("\\", "/"): digest(p) for p in sources},
        inputs={name: digest(_ref().INPUT/name) for name in ("spectra.npy", "ctf.npy", "half_ids.npy",
            "blind_no_poses_no_shifts.star", "math_v3/noise_regression.npy", "math_v3/signal_prior_regression.npy")},
        particle_order=dict(input="blind_no_poses_no_shifts.star", identity_field="_rlnImageName", count=11402),
        branches=branches, phase1=dict(map="phase1/phase1_c1.mrc", assignments="phase1/phase1.pt"))
    jsave(_ref().OUT/"blind_manifest.json", manifest)
    (_ref().OUT/"blind_manifest.sha256").write_text(digest(_ref().OUT/"blind_manifest.json")["sha256"]+"\n")
    return manifest



"""Prepare the v0.2.3 EMPIAR-10335 4 px translation experiment.

Run separately from the fit. Only this step needs the original STAR origins.
It makes both a calibrated control and a translated copy of the same images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import mrcfile
import numpy as np
import torch
from scipy.ndimage import median_filter

from triton_cryoem.ab_initio import evaluate_ctf
from triton_cryoem.relion_bridge import read_star, relion_origins_to_shifts, wavelength_A
from benchmarks.cryoem.repro10335 import JITTER as EXPERIMENT

N, D = 11402, 128
PIXEL, STAR_PIXEL = 1.072, 1.08
JITTER_SEED, HALF_SEED = 103350404, 1033502
ARCHIVES = (
    "https://ftp.ebi.ac.uk/empiar/world_availability/10335/data/",
    "https://ftp.empiar.pdbj.org/archive/10335/data/",
)
MANIFEST = Path(__file__).with_name("pf10335_sha256.txt")


def hashes():
    """Paths relative to the EMPIAR data/ directory, taken from the benchmark download."""
    files = {}
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        digest, path = line.split()
        if not re.fullmatch(r"run_data\.star|Polish/job043/Micrographs/stack_\d+_shiny\.mrcs", path):
            raise ValueError(f"Unexpected path in {MANIFEST}")
        if path in files or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid checksum entry for {path}")
        files[path] = digest
    if len(files) != 406 or "run_data.star" not in files:
        raise ValueError(f"Incomplete EMPIAR-10335 manifest: {MANIFEST}")
    return files


def check_file(path: Path, expected: str):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def acquire(source: Path, files, download: bool):
    """Verify local files, optionally fetching missing ones without replacing originals."""
    def ensure(name):
        path = source / name
        if path.exists() or not download:
            check_file(path, files[name])
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        for base in ARCHIVES:
            try:
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    part = Path(tmp) / path.name
                    with urlopen(base + name, timeout=60) as response, part.open("xb") as out:
                        shutil.copyfileobj(response, out)
                    check_file(part, files[name])
                    part.rename(path)
                return
            except (OSError, ValueError) as err:
                errors.append(f"{base}: {err}")
        raise RuntimeError(f"Could not fetch {name}. Retry to reuse verified files. {errors}")

    # Fail early on an incorrect source path or an unavailable archive.
    ensure("run_data.star")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(ensure, (p for p in files if p != "run_data.star")):
            pass


def particle_table(source: Path, files):
    loops = [loop for block in read_star(source / "run_data.star") for loop in block.loops
             if "_rlnImageName" in loop.columns]
    if len(loops) != 1 or len(loops[0].rows) != N:
        raise ValueError(f"Expected a single {N}-particle loop in run_data.star")
    rows = loops[0].rows
    groups = {}
    for i, row in enumerate(rows):
        number, path = row["_rlnImageName"].split("@", 1)
        if path not in files or not path.endswith(".mrcs") or int(number) < 1:
            raise ValueError(f"Invalid stack reference at row {i}")
        groups.setdefault(path, []).append((i, int(number) - 1))
    if set(groups) != files.keys() - {"run_data.star"}:
        raise ValueError("Stack list does not match EMPIAR-10335")

    def field(name):
        return np.array([float(r["_rln" + name]) for r in rows], dtype=np.float64)

    if not np.allclose(field("DetectorPixelSize") * 1e4 / field("Magnification"), STAR_PIXEL):
        raise ValueError("Unexpected STAR pixel size")
    shifts = relion_origins_to_shifts(field("OriginX"), field("OriginY")).astype(np.float32)
    # Preserve the CTF phase when changing from the STAR pixel calibration to 1.072 A.
    scale = PIXEL / STAR_PIXEL
    wavelength = wavelength_A(field("Voltage"))
    cs = field("SphericalAberration")
    ctf = np.column_stack((
        field("DefocusU") * scale**2, field("DefocusV") * scale**2,
        np.deg2rad(field("DefocusAngle")), wavelength, cs * 1e7 * scale**4,
        field("AmplitudeContrast"), np.full(N, PIXEL), np.zeros(N), np.deg2rad(field("PhaseShift")),
    )).astype(np.float32)
    beam = np.column_stack((field("BeamTiltX"), field("BeamTiltY"), cs, wavelength)).astype(np.float32)
    if not all(np.isfinite(a).all() for a in (ctf, beam, shifts)):
        raise ValueError("Nonfinite acquisition parameters")
    return groups, ctf, beam, shifts


def frequencies(device):
    ky = torch.fft.fftfreq(D, device=device) * D
    kx = torch.arange(D // 2 + 1, device=device, dtype=ky.dtype)
    return torch.meshgrid(ky, kx, indexing="ij")


def spectra(source: Path, groups, beam, device):
    """Preserve STAR order even when rows referring to a stack are interleaved."""
    output = np.empty((len(beam), D, D // 2 + 1), np.complex64)
    y, x = np.mgrid[-64:64, -64:64]
    outside = x*x + y*y > 52**2
    ky, kx = frequencies(device)
    for name, entries in groups.items():
        ids, slices = map(list, zip(*entries))
        with mrcfile.open(source / name, permissive=True) as handle:
            images = handle.data
            if images.ndim == 2:
                images = images[None]
            if images.shape != (len(ids), D, D) or sorted(slices) != list(range(len(ids))):
                raise ValueError(f"Stack and STAR slice counts disagree in {name}")
            raw = np.array(images[slices], dtype=np.float32, copy=True)
        mean = raw[:, outside].mean(1)
        std = raw[:, outside].std(1)
        if not np.isfinite(raw).all() or not (std > 0).all():
            raise ValueError(f"Invalid image in {name}")
        raw = -(raw - mean[:, None, None]) / std[:, None, None]
        images = torch.from_numpy(raw).to(device)
        obs = torch.fft.rfft2(torch.fft.ifftshift(images, dim=(-2, -1))) / D
        bp = torch.from_numpy(beam[ids]).to(device)
        # Beam tilt in mrad, Cs in mm, wavelength in A. Use the original STAR calibration.
        phase = ((2 * torch.pi * 1e-3 * 1e7 / (D * STAR_PIXEL)**3)
                 * bp[:, 2, None, None] * bp[:, 3, None, None]**2 * (kx**2 + ky**2)
                 * (kx * bp[:, 0, None, None] + ky * bp[:, 1, None, None]))
        obs *= torch.polar(torch.ones_like(phase), phase)
        obs[:, 0, 0] = 0
        output[ids] = obs.cpu().numpy()
    return output


def shell_priors(obs, ctf):
    """Regress shell power on mean CTF squared before either translation is applied."""
    ky, kx = frequencies("cpu")
    radius = (kx*kx + ky*ky).sqrt()
    valid = (radius <= 62) & ((kx > 0) | (ky >= 0))
    coords = torch.stack((kx[valid], ky[valid]), -1)
    shell = radius[valid].round().long()
    counts = torch.bincount(shell, minlength=65).double().clamp_min(1)
    moments = torch.zeros((5, 65), dtype=torch.float64)

    def shell_mean(x):
        sums = torch.zeros((len(x), 65), dtype=torch.float64)
        return sums.scatter_add_(1, shell[None].expand(len(x), -1), x.double()) / counts

    for lo in range(0, len(obs), 128):
        batch = slice(lo, lo + 128)
        p = shell_mean(torch.from_numpy(obs[batch])[:, valid].abs().square())
        x = shell_mean(evaluate_ctf(torch.from_numpy(ctf[batch]), coords, D).square())
        moments += torch.stack((x.sum(0), p.sum(0), x.square().sum(0), (x*p).sum(0), p.square().sum(0)))
    mx, my, xx, xy, yy = moments / len(obs)
    vx = (xx - mx.square()).clamp_min(1e-12)
    slope = (xy - mx*my) / vx
    se = ((yy - my.square() - slope.square()*vx).clamp_min(0) / ((len(obs)-2)*vx)).sqrt()
    noise = (my - slope.clamp_min(0)*mx).clamp_min(my * .1)
    signal = (slope.clamp_min(0) + 1.96*se).clamp_min(1e-5)
    curves = {}
    for name, estimate in (("noise_regression", noise), ("signal_prior_regression", signal)):
        curve = median_filter(estimate.numpy(), size=3).astype(np.float32)
        curve[0], curve[63:] = curve[1], curve[62]
        if not np.isfinite(curve).all() or not (curve > 0).all():
            raise ValueError(f"Invalid {name}")
        curves[name] = curve
    return curves


def jitter(n):
    rng = np.random.default_rng(JITTER_SEED)
    radius = rng.uniform(3.5, 4.5, n)
    theta = rng.uniform(-np.pi, np.pi, n)
    delta = radius[:, None] * np.stack((np.sin(theta), np.cos(theta)), axis=1)
    return delta.astype(np.float32), radius


def half_ids(n):
    permutation = np.random.default_rng(HALF_SEED).permutation(n)
    half = np.zeros(n, np.int8)
    half[permutation[n // 2:]] = 1
    return half


def translate(obs, shifts, device):
    """Apply a positive Fourier phase ramp in place. A physical +delta uses -delta here."""
    ky, kx = frequencies(device)
    error = norm = 0.
    for lo in range(0, len(obs), 512):
        t = torch.from_numpy(shifts[lo:lo+512]).to(device)
        phase = (2 * torch.pi / D) * (t[:, 0, None, None] * ky + t[:, 1, None, None] * kx)
        ramp = torch.polar(torch.ones_like(phase), phase)
        y = torch.from_numpy(obs[lo:lo+512]).to(device)
        z = y * ramp
        error += float((z * ramp.conj() - y).abs().square().sum())
        norm += float(y.abs().square().sum())
        obs[lo:lo+512] = z.cpu().numpy()
    relative = math.sqrt(error / norm)
    if not relative < 1e-5:
        raise ValueError("Phase ramp failed round-trip check")
    return relative


def save_inputs(work: Path, obs, ctf, shifts, device):
    blind = work / "blind"
    blind.mkdir()
    np.save(blind / "half_ids.npy", half_ids(len(obs)))
    root = work / EXPERIMENT
    labels = root / "evaluation"
    labels.mkdir(parents=True)
    curves = shell_priors(obs, ctf)
    delta, radius = jitter(len(obs))
    np.save(labels / "jitter_yx_px.npy", delta)
    np.save(labels / "stack_shifts_yx_px.npy", shifts)
    # Remove the ambiguous Nyquist axes for fractional translations.
    obs[:, 0, 0] = 0
    obs[:, D // 2, :] = 0
    obs[:, :, -1] = 0
    # The second phase ramp operates on the calibrated images.
    for name, offset in (("calibrated", shifts), ("jittered", -delta)):
        path = root / name
        (path / "math_v3").mkdir(parents=True)
        error = translate(obs, offset, device)
        np.save(path / "spectra.npy", obs)
        np.save(path / "ctf.npy", ctf)
        for key, value in curves.items():
            np.save(path / "math_v3" / f"{key}.npy", value)
        info = dict(count=len(obs), box=D, pixel_A=PIXEL, order="input STAR",
                    removed="DC and Nyquist axes", inverse_relative_error=error)
        (path / "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    info = dict(count=len(obs), seed=JITTER_SEED, halfsplit_seed=HALF_SEED,
                radial_px=[3.5, 4.5], mean_px=radius.mean(), median_px=np.median(radius),
                rms_px=np.sqrt(np.mean(radius**2)), angles="uniform", order="dy,dx",
                source="EMPIAR-10335", diagnostic_only=True)
    (labels / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Experiment workspace")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="Fetch missing files into DATA/source")
    mode.add_argument("--source", type=Path, help="Local EMPIAR-10335 data/ directory")
    parser.add_argument("--check-only", action="store_true", help="Verify sources and STAR without packing")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="PyTorch device for preparation")
    args = parser.parse_args()
    work = args.data.resolve()
    source = work / "source" if args.download else args.source.resolve()
    dest = work / EXPERIMENT
    if not args.check_only and ((work / "blind").exists() or dest.exists()):
        parser.error("Choose a new --data directory. Prepared inputs already exist.")
    files = hashes()
    acquire(source, files, args.download)
    groups, ctf, beam, shifts = particle_table(source, files)
    print(f"Verified {N:,} particles in {len(groups)} stacks", flush=True)
    if args.check_only:
        return
    torch.set_num_threads(4)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    obs = spectra(source, groups, beam, device)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        save_inputs(Path(tmp), obs, ctf, shifts, device)
        (Path(tmp) / "blind").rename(work / "blind")
        (Path(tmp) / EXPERIMENT).rename(dest)
    print(f"Prepared {dest / 'jittered'} on {device}, half-sets {N//2} + {N//2}")


if __name__ == "__main__":
    main()

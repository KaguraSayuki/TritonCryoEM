"""Translation training for heterogeneous particle stacks.

Use python -m triton_cryoem.legacy.train_center_cnn --help. Nothing is loaded at import.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math

import numpy as np
import torch

from ..cnn_center import ShiftProposalCNN
from .cnn_manifest import read_manifest
from .cnn_training import fit_cnn
from ..coarse_center import decode_proposals, fit_coarse_filter
from ..protein_size import protein_diameter_angstrom


def _positive(value, name, *, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0 or (integer and int(value) != value)):
        raise ValueError(f"invalid {name}")
    return int(value) if integer else float(value)


@dataclass(frozen=True)
class CenterGeometry:
    box_size: int
    pixel_size: float
    diameter_angstrom: float
    sigma_px: float
    step_px: int
    extent_px: int
    score_shell: int
    fit_radius: float
    global_extent_px: float

    @classmethod
    def from_source(cls, d, source):
        pixel = _positive(source["pixel_size"], "pixel_size")
        diameter = (protein_diameter_angstrom(source["mass_kda"]) if "mass_kda" in source
                    else _positive(source["diameter_angstrom"], "diameter_angstrom"))
        sigma = _positive(source["sigma_px"], "sigma_px")
        size = diameter / pixel
        if not 0 < size < d:
            raise ValueError("particle diameter must be smaller than the image box")
        # Aim for ~12 lattice sites per diameter. The native FFT frequencies
        # remain in cycles/box, with a separate physical scale for each stack.
        shell = _positive(source.get("score_shell", round(2 * d / size)), "score_shell", integer=True)
        fit = _positive(source.get("fit_radius", max(3 * d / size, shell + .5)), "fit_radius")
        if not shell <= fit < d / 2:
            raise ValueError("require score_shell <= fit_radius < box_size/2")
        divisors = [s for s in range(1, d) if d % s == 0 and d // s > 2 * shell + 1]
        if not divisors:
            raise ValueError("scoring band too large for this box")
        step = _positive(source.get("step_px", min(divisors, key=lambda s: abs(s-size/12))),
                         "step_px", integer=True)
        extent = _positive(source.get("extent_px", (d // (4 * step)) * step),
                           "extent_px", integer=True)
        global_extent = _positive(source.get("global_extent_px", size / 2), "global_extent_px")
        if step not in divisors or extent % step or max(extent, global_extent) >= d / 2:
            raise ValueError("grid must fit the box, respect Nyquist and use integral steps")
        return cls(d, pixel, diameter, sigma, step, extent, shell, fit, global_extent)

    def grid(self, device="cpu"):
        a = torch.arange(-self.extent_px, self.extent_px + 1, self.step_px,
                         device=device, dtype=torch.float32)
        return torch.cartesian_prod(a, a)


def _array(source, name, *, complex_input=False):
    data = np.load(source[name], mmap_mode="r", allow_pickle=False)
    if data.dtype.kind not in ("c" if complex_input else "fiu"):
        raise ValueError(f"wrong numeric type for {name}")
    return data


def _tensor(data):
    return torch.from_numpy(np.array(data, dtype=np.float32, copy=True))


def prepare_source(source):
    """Fit the blind radial filter independently per source, before reading labels."""
    spectral = "spectra" in source
    stack = _array(source, "spectra" if spectral else "images", complex_input=spectral)
    if stack.ndim != 3 or not len(stack):
        raise ValueError("expected a nonempty stack [N,D,W]")
    n, d, width = stack.shape
    if width != (d//2+1 if spectral else d):
        raise ValueError("wrong spectrum width or nonsquare real images")
    geo = CenterGeometry.from_source(d, source)
    y, x = torch.meshgrid((torch.fft.fftfreq(d) * d).round(),
                          torch.arange(d//2+1).float(), indexing="ij")
    radius = torch.hypot(x, y)
    band = (radius > 0) & (radius <= geo.fit_radius)
    coord = torch.stack((x[band], y[band]), 1)
    shell = coord.norm(dim=1).round().long()
    if spectral:
        obs = torch.from_numpy(np.asarray(stack[:, band.numpy()], dtype=np.complex64))
    else:
        blocks = []
        for start in range(0, n, 128):
            images = torch.fft.ifftshift(_tensor(stack[start:start+128]), dim=(-2, -1))
            blocks.append(torch.fft.rfft2(images)[:, band])
        obs = torch.cat(blocks)
    raw_ctf = _array(source, "ctf")
    if raw_ctf.shape == (n, 9):
        from ..ab_initio import evaluate_ctf
        cp = _tensor(raw_ctf)
        if not torch.allclose(cp[:, 6], torch.full_like(cp[:, 6], geo.pixel_size)):
            raise ValueError("CTF pixel size disagrees with source geometry")
        ctf = evaluate_ctf(cp, coord, d)
    elif raw_ctf.shape == (n, d, d//2+1):
        ctf = _tensor(raw_ctf[:, band.numpy()])
    else:
        raise ValueError("expected signed rFFT CTFs [N,D,D//2+1] or CTF parameters [N,9]")
    noise = _tensor(_array(source, "noise"))
    if (noise.ndim != 1 or len(noise) <= shell.max() or not (noise[shell] > 0).all()
            or not all(torch.isfinite(v).all() for v in (obs, ctf, noise))):
        raise ValueError("invalid spectra, CTF or shell noise variance")
    target, precision, _ = fit_coarse_filter(
        obs, ctf, coord, noise, box_size=d, pixel_size=geo.pixel_size,
        diameter_angstrom=geo.diameter_angstrom, sigma_px=geo.sigma_px)
    keep = shell <= geo.score_shell
    if not target[keep].any():
        raise ValueError(f"{source['group']}: no coherent signal in the scoring band")
    truth = _tensor(_array(source, "shifts_yx"))
    if source["shift_unit"] == "angstrom":
        truth /= geo.pixel_size
    if (truth.shape != (n, 2) or not torch.isfinite(truth).all()
            or (truth.abs() > geo.extent_px).any()):
        raise ValueError("expected finite [N,2] detector offsets within extent_px")
    return geo, coord[keep], target[keep], obs[:, keep], ctf[:, keep], precision[:, keep], truth


def center_batches(sources, batch_size, *, shuffle=False, seed=0):
    """Shuffle batches across sources without mixing incompatible geometries."""
    def batches(epoch):
        rng = torch.Generator().manual_seed(seed + epoch)
        plan = []
        for i, data in enumerate(sources):
            n = len(data[-1])
            ids = torch.randperm(n, generator=rng) if shuffle else torch.arange(n)
            plan.extend((i, idx) for idx in ids.split(batch_size))
        order = torch.randperm(len(plan), generator=rng).tolist() if shuffle else range(len(plan))
        for i in order:
            source, idx = plan[i]
            geo, coord, target, *arrays = sources[source]
            yield (geo, coord, target, *(v[idx] for v in arrays))
    return batches


def blind_center_step(model, batch):
    """Predict the observed crop origin, marginalizing unknown particle shifts.

    A translation-equivariant detector supplies the center distribution under
    a uniform location prior on the entire periodic image. Convolving with the
    picking-error distribution predicts the original crop origin. Equivariance
    lets us score origin zero without drawing random circular translations.
    This weak supervision assumes roughly unbiased picks with known scatter.
    The likelihood supplied to the search must still exclude the picking prior.
    """
    geo, *inputs = batch
    device = next(model.parameters()).device
    coord, target, obs, ctf, precision = (v.to(device) for v in inputs)
    side = geo.box_size // geo.step_px
    scores = model(obs, ctf, coord, target, precision, side=side,
                   diameter_fraction=geo.diameter_angstrom / (geo.pixel_size * geo.box_size))
    axis = torch.fft.fftfreq(side, device=device, dtype=scores.dtype) * geo.box_size
    log_pick = -axis.square() / (2 * geo.sigma_px**2)
    log_pick = log_pick.log_softmax(0)
    log_centers = scores.flatten(1).log_softmax(1).view_as(scores)
    joint = log_centers + log_pick[:, None] + log_pick[None, :]
    loss = -joint.flatten(1).logsumexp(1).mean()
    return loss, len(obs), {"gain_nats": 2 * math.log(side) - loss.detach()}


def center_step(model, batch):
    """Bilinear subpixel supervision and the actual global fine-grid coverage."""
    from ..class2d import adaptive_shift_grid
    geo, *inputs = batch
    device = next(model.parameters()).device
    coord, target, obs, ctf, precision, truth = (v.to(device) for v in inputs)
    grid = geo.grid(device)
    scores = model.score_grid(obs, ctf, coord, target, precision, box_size=geo.box_size,
                              grid=grid, diameter_fraction=geo.diameter_angstrom /
                              (geo.pixel_size * geo.box_size))
    logits = scores - grid.square().sum(1) / (2 * geo.sigma_px**2)
    labels = (1 - (truth[:, None] - grid).abs() / geo.step_px).clamp_min(0).prod(-1)
    loss = -(labels * logits.log_softmax(1)).sum(1).mean()
    with torch.no_grad():
        result = decode_proposals(scores, grid, geo.sigma_px, geo.step_px, geo.extent_px,
                                  sigma_limit=geo.step_px)
        shifts, _, _ = adaptive_shift_grid(
            result["anchor"], torch.zeros(len(obs), dtype=torch.bool, device=device),
            refine=True, sigma=geo.sigma_px, extent=geo.global_extent_px,
            expanded_extent=geo.global_extent_px)
        fine = shifts[:, -81:]
        hits = ((truth >= fine.amin(1)) & (truth <= fine.amax(1))).all(1)
        zero = (truth.abs() <= geo.global_extent_px/6).all(1)
        err = (result["anchor"] - truth).norm(dim=1).mean() * geo.pixel_size
        metrics = dict(error_angstrom=err, error_diameters=err / geo.diameter_angstrom,
                       proposed=result["proposed"].float().mean(), coverage=hits.float().mean(),
                       coverage_gain=hits.float().mean() - zero.float().mean())
    return loss, len(obs), metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", required=True, type=int, help="total epochs, including resumed ones")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    manifest = read_manifest(args.manifest)
    sources = {"train": [], "valid": []}
    for source in manifest:
        sources[source["split"]].append(prepare_source(source))
    model = ShiftProposalCNN()
    history = fit_cnn(
        model, center_batches(sources["train"], args.batch_size, shuffle=True, seed=args.seed),
        center_batches(sources["valid"], args.batch_size), center_step,
        output_dir=args.output, epochs=args.epochs, lr=args.lr, seed=args.seed,
        run_config=dict(sources=manifest, batch_size=args.batch_size, version=model.version),
        device=args.device, resume=args.resume, export=lambda net: net.export_weights())
    print(json.dumps(history[-1], allow_nan=False))


if __name__ == "__main__":
    main()

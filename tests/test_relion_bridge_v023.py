"""Comprehensive verification suite for v0.2.3 RELION bridge upgrades & new modes:
- RELION 4/5 zero-Zernike metadata compatibility & hook relative path resolution
- `triton_cryoem.micelle` (`diagnose_micelle_spectrum`, `AnnularMicelleDeflator` vs CPU FP64 `AnnularProjector`)
- `triton_cryoem.postprocess` (per-half soft solvent mask, 1D gold-standard Wiener, Chen 2013 FSC)
- Upgraded `--mode reconstruct`, `--mode refine` (soft posterior, whitening, paired cone/defocus rescore,
  micelle deflation, solvent mask, 1D Wiener, `--in_mask`, `--detect_sym`), `--mode abinitio` (Op-3 flags)
- New `--mode class2d` (Stage 0), `--mode global` (Phase 2), and `--mode blind` (full zero-prior pipeline)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import torch

from triton_cryoem import (
    AnnularMicelleDeflator,
    __version__,
    apply_mask_and_wiener,
    build_annular_nuisance_projector,
    build_half_solvent_mask,
    compute_gold_standard_wiener_filter,
    diagnose_micelle_spectrum,
    postprocess_half_maps,
    relion_bridge as bridge,
)
from triton_cryoem.ab_initio import evaluate_ctf, project_fourier
from triton_cryoem.refinement_v2 import build_bcc_so3_cone_grid, build_shift_stencil


def _make_synthetic_stack(tmp_path: Path, *, box: int = 16, pixel: float = 1.5, n_particles: int = 16, modern: bool = True):
    rng = np.random.default_rng(202603)
    stack = tmp_path / f"particles_{box}.mrcs"
    ky = np.fft.fftfreq(box) * box
    kx = np.arange(box // 2 + 1)
    yy, xx = np.meshgrid(ky, kx, indexing="ij")
    s2 = (xx ** 2 + yy ** 2) / ((box * pixel) ** 2)
    lam = float(bridge.wavelength_A(300.0))
    chi = np.pi * lam * 12000.0 * s2 - 0.5 * np.pi * 2.7e7 * (lam ** 3) * (s2 ** 2)
    ctf = -(np.sqrt(0.99) * np.sin(chi) + 0.1 * np.cos(chi))
    support = xx ** 2 + yy ** 2 <= (box // 2 - 1) ** 2
    # Slightly asymmetric 2D density so orientations/centers are non-degenerate.
    gaussian = (
        np.exp(-2.0 * (np.pi ** 2) * (2.2 ** 2) * s2)
        + 0.35 * np.exp(-2.0 * (np.pi ** 2) * (1.5 ** 2) * s2) * np.exp(-2j * np.pi * (0.12 * xx - 0.08 * yy))
    ) / (pixel ** 2)

    images = []
    rows = []
    for j in range(n_particles):
        origin = rng.uniform(-0.75, 0.75, 2)
        sr, sc = -origin[1], -origin[0]
        phase = np.exp(-2j * np.pi * (yy * sr + xx * sc) / box)
        spectrum = ctf * gaussian * phase * support
        img = np.fft.fftshift(np.fft.irfft2(spectrum, s=(box, box)))
        img += rng.normal(0.0, 0.005, img.shape)
        images.append((-img).astype(np.float32))
        a, b, p = rng.uniform([-180, 10, -180], [180, 170, 180])
        row = {
            "_rlnImageName": f"{j + 1}@{stack.as_posix()}",
            "_rlnAngleRot": str(a),
            "_rlnAngleTilt": str(b),
            "_rlnAnglePsi": str(p),
            "_rlnDefocusU": "12000",
            "_rlnDefocusV": "12000",
            "_rlnDefocusAngle": "0",
            "_rlnRandomSubset": str(1 + j % 2),
        }
        if modern:
            row.update(
                {
                    "_rlnOpticsGroup": "1",
                    "_rlnOriginXAngst": str(origin[0] * pixel),
                    "_rlnOriginYAngst": str(origin[1] * pixel),
                }
            )
        else:
            row.update(
                {
                    "_rlnOriginX": str(origin[0]),
                    "_rlnOriginY": str(origin[1]),
                    "_rlnVoltage": "300",
                    "_rlnSphericalAberration": "2.7",
                    "_rlnAmplitudeContrast": "0.1",
                    "_rlnDetectorPixelSize": str(pixel * 10.0),
                    "_rlnMagnification": "100000",
                }
            )
        rows.append(row)

    with mrcfile.new(stack, overwrite=True) as handle:
        handle.set_data(np.stack(images))
        handle.set_image_stack()
        handle.voxel_size = pixel

    blocks = []
    if modern:
        optics_row = {
            "_rlnOpticsGroup": "1",
            "_rlnImagePixelSize": str(pixel),
            "_rlnImageSize": str(box),
            "_rlnVoltage": "300",
            "_rlnSphericalAberration": "2.7",
            "_rlnAmplitudeContrast": "0.1",
        }
        blocks.append(bridge.Block("optics", loops=[bridge.Loop(list(optics_row), [optics_row])]))
    blocks.append(bridge.Block("particles" if modern else "images", loops=[bridge.Loop(list(rows[0]), rows)]))
    star_path = tmp_path / "particles.star"
    bridge.write_star(star_path, blocks)
    return star_path, blocks


def _make_sphere_volume(size: int, pixel: float) -> np.ndarray:
    c = np.arange(size, dtype=np.float32) - size // 2
    zz, yy, xx = np.meshgrid(c, c, c, indexing="ij")
    r2 = xx * xx + yy * yy + zz * zz
    sigma2 = (0.18 * size) ** 2
    vol = np.exp(-0.5 * r2 / sigma2) + 0.35 * np.exp(-0.5 * ((xx - 1.5) ** 2 + (yy + 1.0) ** 2 + zz ** 2) / (0.10 * size) ** 2)
    return vol.astype(np.float32)


def test_relion5_zero_zernike_metadata_and_version_flag(tmp_path, capsys):
    star_path, blocks = _make_synthetic_stack(tmp_path, box=16, pixel=1.5, n_particles=6)
    optics_loop = blocks[0].loops[0]
    optics_loop.columns.extend(["_rlnOddZernike", "_rlnEvenZernike"])
    optics_loop.rows[0]["_rlnOddZernike"] = "[0, 0, 0, 0, 0, 0]"
    optics_loop.rows[0]["_rlnEvenZernike"] = "[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]"
    bridge.write_star(star_path, blocks)
    particles = bridge.Particles(star_path)
    assert len(particles.rows) == 6

    # Nonzero Zernike aberrations must still be rejected explicitly.
    optics_loop.rows[0]["_rlnOddZernike"] = "[0, 0.05, 0, 0, 0, 0]"
    bridge.write_star(star_path, blocks)
    with pytest.raises(ValueError, match="Unsupported aberration metadata"):
        bridge.Particles(star_path)

    assert bridge.main(["--version"]) == 0
    captured = capsys.readouterr()
    assert f"triton-cryoem-relion {__version__}" in captured.out


def test_external_reconstruct_hook_resolves_relative_to_star_dir(tmp_path, monkeypatch):
    hook_dir = tmp_path / "Refine3D" / "job010"
    hook_dir.mkdir(parents=True)
    n = 8
    shape = (n, n, n // 2 + 1)
    real = np.zeros(shape, dtype=np.float32)
    imag = np.zeros(shape, dtype=np.float32)
    weight = np.ones(shape, dtype=np.float32)
    real[0, 0, 0] = 2.0
    for name, arr in (("real.mrc", real), ("imag.mrc", imag), ("weight.mrc", weight)):
        bridge.write_mrc(hook_dir / name, arr, 1.5)

    general = {
        "_rlnExtReconsDataReal": "real.mrc",
        "_rlnExtReconsDataImag": "imag.mrc",
        "_rlnExtReconsWeight": "weight.mrc",
        "_rlnExtReconsResult": "sub/out.mrc",
        "_rlnReferenceDimensionality": "3",
        "_rlnOriginalImageSize": str(n),
        "_rlnCurrentImageSize": str(n),
        "_rlnPaddingFactor": "1",
        "_rlnTau2FudgeFactor": "1",
        "_rlnPixelSize": "1.5",
    }
    tau_cols = ["_rlnSpectralIndex", "_rlnReferenceTau2"]
    tau_rows = [dict(zip(tau_cols, (str(i), "2.0"))) for i in range(n // 2 + 1)]
    hook_star = hook_dir / "run_it001_half1_class001_external_reconstruct.star"
    bridge.write_star(
        hook_star,
        [
            bridge.Block("external_reconstruct_general", values=general),
            bridge.Block("external_reconstruct_tau2", loops=[bridge.Loop(tau_cols, tau_rows)]),
        ],
    )
    # Run from an unrelated working directory: relative paths must resolve against hook_star's parent.
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    assert bridge.main([str(hook_star), "--device", "cpu"]) == 0
    out_vol, px = bridge.read_mrc(hook_dir / "sub" / "out.mrc")
    assert out_vol.shape == (n, n, n) and np.isfinite(out_vol).all() and px[0] == pytest.approx(1.5)


def test_micelle_diagnostic_and_deflator_match_fp64_reference():
    d = 64
    apix = 2.0
    fov = d * apix  # 128 A -> r35 ~ 4, r8 ~ 16
    ky = torch.fft.fftfreq(d) * d
    kx = torch.arange(d // 2 + 1, dtype=ky.dtype)
    yy, xx = torch.meshgrid(ky, kx, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)

    rng = torch.Generator().manual_seed(77)
    flat = torch.complex(torch.randn((16, d, d // 2 + 1), generator=rng), torch.randn((16, d, d // 2 + 1), generator=rng))
    diag_flat = diagnose_micelle_spectrum(flat, fov)
    assert "micelle_detected" not in diag_flat
    assert diag_flat["power_35A_over_8A"] < 2.0

    mic_obs = flat.clone()
    shell_boost = torch.exp(-0.5 * ((rr - fov / 35.0) / 1.5) ** 2) * 4.0 + 1.0
    mic_obs = mic_obs * shell_boost[None]
    diag_mic = diagnose_micelle_spectrum(mic_obs, fov)
    assert "micelle_detected" not in diag_mic
    assert diag_mic["power_35A_over_8A"] > diag_flat["power_35A_over_8A"] * 5.0

    # Verify AnnularMicelleDeflator matches CPU FP64 AnnularProjector exactly!
    v_ref = torch.fft.rfftn(torch.fft.ifftshift(torch.from_numpy(_make_sphere_volume(d, apix)))).to(torch.complex64)
    flat_idx, kx_al, ky_al = bridge.compact_disk(d, 14, torch.device("cpu"))
    w_al = torch.full((len(flat_idx),), 2.0, dtype=torch.float32)
    w_al[(kx_al == 0) & (ky_al == 0)] = 0.0
    deflator = AnnularMicelleDeflator(v_ref, kx_al, ky_al, w_al, d0=d, fov=fov, band_A=(16.0, 50.0))
    assert deflator.active and deflator.k_mic > 0

    nb = 3
    r_base = torch.eye(3).repeat(nb, 1, 1)
    s_base = torch.zeros((nb, 2))
    ctf = torch.tensor([[12000.0, 11500.0, 0.3, float(bridge.wavelength_A(300.0)), 2.7e7, 0.1, apix, 0.0, 0.0]] * nb)
    cone, _ = build_bcc_so3_cone_grid(3.0, 6.0, device="cpu")
    shifts = build_shift_stencil(1, 0.5, device="cpu")
    y_comp = mic_obs[:nb].flatten(1)[:, flat_idx].contiguous()

    # Exact base residuals computed directly in FP64.
    coords_al = torch.stack((kx_al, ky_al), dim=-1).long()
    ctf_al = evaluate_ctf(ctf, coords_al, d)
    base_scores = torch.zeros((nb, len(cone), len(shifts)), dtype=torch.float32)
    for n_i in range(nb):
        s_proj = project_fourier(v_ref, r_base[n_i][None] @ cone, coords_al) * ctf_al[n_i : n_i + 1]
        for q_i in range(len(shifts)):
            phi = (2.0 * math.pi / d) * (shifts[q_i, 0] * ky_al.float() + shifts[q_i, 1] * kx_al.float())
            y_sh = y_comp[n_i] * torch.polar(torch.ones_like(phi), phi)
            res = y_sh[None, :] - s_proj
            base_scores[n_i, :, q_i] = ((res.real.square() + res.imag.square()) * w_al[None, :]).sum(dim=-1)

    deflated = deflator.deflate_scores(base_scores, y_comp, r_base, s_base, ctf, cone, shifts)
    assert torch.all(deflated <= base_scores + 1e-4)

    # Compare particle 0 against independent CPU FP64 AnnularProjector!
    kxy_np = coords_al.numpy().astype(np.float64)
    ann_np = np.rint(np.hypot(kxy_np[:, 0], kxy_np[:, 1])).astype(np.int64)
    active_ann = set(range(deflator.r_lo, deflator.r_hi + 1))
    prec_np = np.where(w_al.numpy() > 0, w_al.numpy(), 1.0).astype(np.float64)
    proj = build_annular_nuisance_projector(
        kxy_np, ann_np, prec_np, ctf=ctf_al[0].numpy().astype(np.float64), active_annuli=active_ann
    )
    s_proj0 = (project_fourier(v_ref, r_base[0][None] @ cone, coords_al) * ctf_al[0:1]).numpy()
    expected0 = np.zeros((len(cone), len(shifts)), dtype=np.float64)
    for q_i in range(len(shifts)):
        phi = (2.0 * math.pi / d) * (shifts[q_i, 0].item() * ky_al.numpy() + shifts[q_i, 1].item() * kx_al.numpy())
        y_sh = y_comp[0].numpy() * np.exp(1j * phi)
        res = y_sh[None, :] - s_proj0
        res[:, (kx_al.numpy() == 0) & (ky_al.numpy() == 0)] = 0.0
        expected0[:, q_i] = base_scores[0, :, q_i].numpy() - proj.removed_energy(res)
    np.testing.assert_allclose(deflated[0].numpy(), np.maximum(expected0, 0.0), rtol=2e-4, atol=2e-3)


def test_postprocess_auto_mask_and_gold_standard_wiener():
    rng = np.random.default_rng(1234)
    n, apix = 32, 1.5
    signal = _make_sphere_volume(n, apix)
    h1 = signal + rng.normal(0.0, 0.05, signal.shape).astype(np.float32)
    h2 = signal + rng.normal(0.0, 0.05, signal.shape).astype(np.float32)

    m1, info1 = build_half_solvent_mask(h1, apix)
    m2, info2 = build_half_solvent_mask(h2, apix)
    assert m1.shape == (n, n, n) and 0.0 <= m1.min() and m1.max() <= 1.0
    assert info1["mask_fraction"] > 0.0 and info2["mask_fraction"] > 0.0

    wiener, w_stats = compute_gold_standard_wiener_filter(h1, h2, m1, m2, apix)
    assert wiener.shape == (n // 2 + 1,) and np.isfinite(wiener).all()
    assert 0.0 <= wiener.min() and wiener.max() <= 1.0
    assert "r_zero" in w_stats and w_stats["r_zero"] >= 1

    f1 = torch.fft.rfftn(torch.fft.ifftshift(torch.from_numpy(h1))).to(torch.complex64)
    conditioned = apply_mask_and_wiener(f1, m1, wiener)
    assert conditioned.shape == f1.shape and torch.isfinite(conditioned.real).all()

    merged, summary, used_mask = postprocess_half_maps(h1, h2, apix, auto_mask=True, return_mask=True)
    assert merged.shape == (n, n, n) and np.isfinite(merged).all()
    assert used_mask is not None and used_mask.shape == (n, n, n)
    assert summary["fsc_mask"] == "auto"
    assert summary["half_maps_filtered"] is False
    assert "fsc_true" in summary and "fsc_masked" in summary
    assert len(summary["fsc_true"]) == n // 2 + 1


def test_refine_with_v023_features_cpu(tmp_path):
    star_path, _ = _make_synthetic_stack(tmp_path, box=24, pixel=1.5, n_particles=12)
    mask = np.ones((24, 24, 24), dtype=np.float32)
    mask_path = tmp_path / "user_mask.mrc"
    bridge.write_mrc(mask_path, mask, 1.5)
    out_dir = tmp_path / "External" / "refine_v023"

    code = bridge.main(
        [
            "--o", str(out_dir),
            "--in_parts", str(star_path),
            "--in_mask", str(mask_path),
            "--mode", "refine",
            "--sym", "D2",
            "--batch_size", "4",
            "--iterations", "1",
            "--resolutions", "0",
            "--angle_step", "2",
            "--shift_step", "0.75",
            "--defocus_polish", "1",
            "--defocus_range", "200",
            "--defocus_step", "100",
            "--posterior_mode", "soft",
            "--whitening", "1",
            "--micelle", "on",
            "--solvent_mask", "auto",
            "--wiener_filter", "1",
            "--detect_sym", "1",
            "--device", "cpu",
        ]
    )
    assert code == 0
    assert (out_dir / "RELION_JOB_EXIT_SUCCESS").is_file()
    assert (out_dir / "mask.mrc").is_file()
    summary = json.loads((out_dir / "fsc_summary.json").read_text())
    assert summary["posterior_mode"] == "soft"
    assert summary["whitening"] is True
    assert summary["micelle_mode"] == "on"
    assert summary["micelle_active_halves"] == [True, True]
    assert summary["gold_standard_wiener_active"] is True
    assert summary["fsc_mask"] == "user"
    assert "detected_symmetry" in summary and "candidates" in summary["detected_symmetry"]
    nodes = bridge.read_star(out_dir / "RELION_OUTPUT_NODES.star")[0].loops[0].rows
    labels = [r["_rlnPipeLineNodeTypeLabel"] for r in nodes]
    assert "Mask3D.mrc" in labels
    assert labels.count("DensityMap.mrc.halfmap") == 2


def test_abinitio_v023_flags_and_validation(tmp_path):
    star_path, _ = _make_synthetic_stack(tmp_path, box=16, pixel=1.5, n_particles=8)
    bad_dir = tmp_path / "bad_abinitio"
    assert (
        bridge.main(
            [
                "--o", str(bad_dir),
                "--in_parts", str(star_path),
                "--mode", "abinitio",
                "--abinitio_global_rotations", "4",
                "--abinitio_top_b", "8",
                "--device", "cpu",
            ]
        )
        != 0
    )
    assert (bad_dir / "RELION_JOB_EXIT_FAILURE").is_file()

    ok_dir = tmp_path / "ok_abinitio"
    code = bridge.main(
        [
            "--o", str(ok_dir),
            "--in_parts", str(star_path),
            "--mode", "abinitio",
            "--iterations", "2",
            "--batch_size", "4",
            "--abinitio_box_size", "8",
            "--abinitio_global_rotations", "8",
            "--abinitio_rotation_chunk_size", "4",
            "--abinitio_top_b", "2",
            "--abinitio_coarse_method", "exhaustive",
            "--abinitio_recenter_interval", "1",
            "--device", "cpu",
        ]
    )
    assert code == 0
    summary = json.loads((ok_dir / "abinitio_summary.json").read_text())
    assert summary["coarse_search_method"] == "exhaustive"


@pytest.mark.parametrize("per_half", [0, 1])
def test_mode_class2d_cpu_ignores_priors_and_writes_classes(tmp_path, per_half):
    star_path, blocks = _make_synthetic_stack(tmp_path, box=32, pixel=1.5, n_particles=12)
    # Corrupt pose columns to verify Stage 0 ignores all pose priors.
    for row in blocks[-1].loops[0].rows:
        row["_rlnAngleRot"] = "broken"
        row["_rlnOriginXAngst"] = "nan"
    bridge.write_star(star_path, blocks)

    out_dir = tmp_path / f"class2d_h{per_half}"
    code = bridge.main(
        [
            "--o", str(out_dir),
            "--in_parts", str(star_path),
            "--mode", "class2d",
            "--class2d_box_size", "32",
            "--class2d_classes", "3",
            "--class2d_per_half", str(per_half),
            "--iterations", "2",
            "--batch_size", "6",
            "--mass_kda", "150",
            "--device", "cpu",
        ]
    )
    assert code == 0
    assert (out_dir / "RELION_JOB_EXIT_SUCCESS").is_file()
    stack, px = bridge.read_mrc(out_dir / "run_classes.mrcs")
    assert stack.ndim == 3 and stack.shape[1:] == (32, 32)
    assert stack.shape[0] == (6 if per_half else 3)
    assert np.isfinite(stack).all() and px[0] == pytest.approx(1.5)
    summary = json.loads((out_dir / "class2d_summary.json").read_text())
    assert summary["mode"] == "class2d"
    assert summary["input_pose_priors_ignored"] is True
    out_star = bridge.read_star(out_dir / "run_data.star")[-1].loops[0]
    assert "_rlnClassNumber" in out_star.columns
    assert "_rlnAnglePsi" in out_star.columns
    assert "_rlnAngleRot" not in out_star.columns
    nodes = bridge.read_star(out_dir / "RELION_OUTPUT_NODES.star")[0].loops[0].rows
    labels = [r["_rlnPipeLineNodeTypeLabel"] for r in nodes]
    assert "Image2DGroupMetadata.mrcs.classaverages" in labels


def test_mode_global_cpu_with_reference_and_symmetry(tmp_path):
    star_path, _ = _make_synthetic_stack(tmp_path, box=16, pixel=1.5, n_particles=10)
    ref_path = tmp_path / "init_ref.mrc"
    bridge.write_mrc(ref_path, _make_sphere_volume(16, 1.5), 1.5)

    out_dir = tmp_path / "global_cpu"
    code = bridge.main(
        [
            "--o", str(out_dir),
            "--in_parts", str(star_path),
            "--in_3dref", str(ref_path),
            "--mode", "global",
            "--sym", "D2",
            "--global_box_size", "16",
            "--global_views", "16,16",
            "--global_shift_range", "1",
            "--global_shift_step", "0.5",
            "--global_topk", "4",
            "--batch_size", "4",
            "--solvent_mask", "auto",
            "--wiener_filter", "1",
            "--device", "cpu",
        ]
    )
    assert code == 0
    assert (out_dir / "RELION_JOB_EXIT_SUCCESS").is_file()
    for fname in ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc", "run_class001.mrc", "mask.mrc", "run_data.star"):
        assert (out_dir / fname).is_file()
    summary = json.loads((out_dir / "fsc_summary.json").read_text())
    assert summary["mode"] == "global"
    assert len(summary["global_rounds"]) == 2
    assert summary["fsc_mask"] == "auto"


def test_mode_blind_cpu_end_to_end_and_forbids_reference(tmp_path):
    star_path, blocks = _make_synthetic_stack(tmp_path, box=16, pixel=1.5, n_particles=10)
    ref_path = tmp_path / "ref.mrc"
    bridge.write_mrc(ref_path, _make_sphere_volume(16, 1.5), 1.5)

    # Blind mode must reject --in_3dref.
    bad_dir = tmp_path / "blind_with_ref"
    assert bridge.main(["--o", str(bad_dir), "--in_parts", str(star_path), "--in_3dref", str(ref_path), "--mode", "blind", "--device", "cpu"]) != 0
    assert (bad_dir / "RELION_JOB_EXIT_FAILURE").is_file()

    # Strip all pose columns to verify strictly zero-prior execution.
    loop = blocks[-1].loops[0]
    pose_cols = [c for c in loop.columns if c.startswith(("_rlnAngle", "_rlnOrigin"))]
    loop.columns[:] = [c for c in loop.columns if c not in pose_cols]
    for row in loop.rows:
        for c in pose_cols:
            row.pop(c, None)
    bridge.write_star(star_path, blocks)

    out_dir = tmp_path / "blind_cpu"
    code = bridge.main(
        [
            "--o", str(out_dir),
            "--in_parts", str(star_path),
            "--mode", "blind",
            "--class2d_box_size", "16",
            "--class2d_classes", "2",
            "--blind_class2d_epochs", "1",
            "--abinitio_box_size", "8",
            "--blind_abinitio_iterations", "2",
            "--abinitio_global_rotations", "8",
            "--abinitio_rotation_chunk_size", "4",
            "--abinitio_top_b", "2",
            "--global_box_size", "16",
            "--global_views", "16",
            "--global_shift_range", "1",
            "--global_topk", "4",
            "--resolutions", "0",
            "--iterations", "1",
            "--batch_size", "4",
            "--micelle", "off",
            "--defocus_polish", "1",
            "--device", "cpu",
        ]
    )
    assert code == 0
    assert (out_dir / "RELION_JOB_EXIT_SUCCESS").is_file()
    for fname in (
        "run_half1_class001_unfil.mrc",
        "run_half2_class001_unfil.mrc",
        "run_class001.mrc",
        "mask.mrc",
        "run_data.star",
        "fsc_summary.json",
        "blind_summary.json",
    ):
        assert (out_dir / fname).is_file()
    blind_meta = json.loads((out_dir / "blind_summary.json").read_text())
    assert blind_meta["input_pose_priors_ignored"] is True
    assert blind_meta["reference_map_used"] is False
    saved = bridge.Particles(out_dir / "run_data.star")
    assert np.isfinite(saved.R).all() and np.isfinite(saved.S).all()


@pytest.mark.parametrize("device", [
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GPU required")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")),
])
def test_gpu_v023_modes_refine_micelle_class2d_global_blind(tmp_path, device):
    star_path, _ = _make_synthetic_stack(tmp_path, box=32, pixel=1.5, n_particles=12)

    # 1. GPU Refine with Rank-5 micelle deflation, paired cone/defocus rescore, soft M-step, auto mask, 1D Wiener!
    ref_out = tmp_path / "gpu_refine_micelle"
    assert (
        bridge.main(
            [
                "--o", str(ref_out),
                "--in_parts", str(star_path),
                "--mode", "refine",
                "--batch_size", "4",
                "--iterations", "1",
                "--resolutions", "0",
                "--angle_step", "2.5",
                "--shift_step", "0.75",
                "--defocus_polish", "1",
                "--defocus_method", "paired",
                "--cone_rescore", "1",
                "--posterior_mode", "soft",
                "--whitening", "1",
                "--micelle", "on",
                "--micelle_band", "12,30",
                "--solvent_mask", "auto",
                "--wiener_filter", "1",
                "--device", device,
            ]
        )
        == 0
    )
    assert (ref_out / "RELION_JOB_EXIT_SUCCESS").is_file()
    assert (ref_out / "mask.mrc").is_file()
    fsc_ref = json.loads((ref_out / "fsc_summary.json").read_text())
    assert fsc_ref["micelle_active_halves"] == [True, True]
    assert fsc_ref["gold_standard_wiener_active"] is True

    # 2. GPU Stage 0 Class2D (with analytic ShiftProposalCNN + PolarClass2DNormal half_angle + harmonic_reuse)
    c2_out = tmp_path / "gpu_class2d"
    assert (
        bridge.main(
            [
                "--o", str(c2_out),
                "--in_parts", str(star_path),
                "--mode", "class2d",
                "--class2d_box_size", "32",
                "--class2d_classes", "4",
                "--iterations", "2",
                "--batch_size", "6",
                "--device", device,
            ]
        )
        == 0
    )
    assert (c2_out / "RELION_JOB_EXIT_SUCCESS").is_file()
    assert (c2_out / "run_classes.mrcs").is_file()

    # 3. GPU Full Blind Pipeline (Stage 0 -> Phase 1 -> Phase 2 Polar-Ring -> Phase 3 Local + Micelle + CtfRefine)
    bl_out = tmp_path / "gpu_blind"
    assert (
        bridge.main(
            [
                "--o", str(bl_out),
                "--in_parts", str(star_path),
                "--mode", "blind",
                "--class2d_box_size", "32",
                "--class2d_classes", "2",
                "--blind_class2d_epochs", "1",
                "--abinitio_box_size", "16",
                "--blind_abinitio_iterations", "2",
                "--abinitio_global_rotations", "16",
                "--abinitio_rotation_chunk_size", "8",
                "--abinitio_top_b", "2",
                "--global_box_size", "32",
                "--global_views", "32",
                "--global_shift_range", "1",
                "--global_topk", "4",
                "--resolutions", "0",
                "--iterations", "1",
                "--batch_size", "4",
                "--micelle", "on",
                "--micelle_band", "12,30",
                "--defocus_polish", "1",
                "--device", device,
            ]
        )
        == 0
    )
    assert (bl_out / "RELION_JOB_EXIT_SUCCESS").is_file()
    for fname in ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc", "run_class001.mrc", "mask.mrc", "blind_summary.json"):
        assert (bl_out / fname).is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual Triton GPU required")
def test_gpu_multidevice_refine_with_micelle_parity_and_memory(tmp_path):
    star_path, _ = _make_synthetic_stack(tmp_path, box=32, pixel=1.5, n_particles=12)
    single_out = tmp_path / "single_mic"
    multi_out = tmp_path / "multi_mic"
    common = [
        "--in_parts", str(star_path),
        "--mode", "refine",
        "--batch_size", "2",
        "--iterations", "1",
        "--resolutions", "0",
        "--angle_step", "2.5",
        "--shift_step", "0.75",
        "--defocus_polish", "1",
        "--posterior_mode", "soft",
        "--whitening", "1",
        "--micelle", "on",
        "--micelle_band", "12,30",
    ]
    assert bridge.main(["--o", str(single_out), "--device", "cuda:0", *common]) == 0
    torch.cuda.synchronize(0)
    alloc_before = torch.cuda.memory_allocated(0)
    assert bridge.main(["--o", str(multi_out), "--devices", "cuda:0,cuda:0", *common]) == 0
    torch.cuda.synchronize(0)
    retained = torch.cuda.memory_allocated(0) - alloc_before
    assert retained < 32 * 1024**2, f"Worker streams retained {retained / 1024**2:.1f} MiB under --micelle on"
    s_p = bridge.Particles(single_out / "run_data.star")
    m_p = bridge.Particles(multi_out / "run_data.star")
    for field in ("R", "S", "C"):
        np.testing.assert_allclose(getattr(m_p, field), getattr(s_p, field), atol=2e-5, rtol=2e-5)
    for name in ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc", "run_class001.mrc"):
        a, _ = bridge.read_mrc(single_out / name)
        b, _ = bridge.read_mrc(multi_out / name)
        np.testing.assert_allclose(b, a, atol=2e-5, rtol=2e-4)


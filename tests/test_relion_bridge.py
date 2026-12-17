"""Verification suite for `triton_cryoem/relion_bridge.py` (`triton-cryoem-relion`
RELION 3.0/3.1/4.0/5.0 External GUI job tab & `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE` hook)."""

import math
import json
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import torch

from triton_cryoem import relion_bridge as bridge


def rz(degrees):
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def ry(degrees):
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def test_euler_against_independent_matrix_products():
    rng = np.random.default_rng(2026)
    angles = rng.uniform([-180, 0, -180], [180, 180, 180], (2000, 3))
    angles = np.vstack([angles, [20, 0, 30], [-70, 180, 42], [10, 1e-10, 80], [-30, 180 - 1e-10, 100]])
    matrices = bridge.euler_zyz_to_triton_R(*angles.T)
    independent = np.stack([rz(a) @ ry(b) @ rz(p) for a, b, p in angles])
    np.testing.assert_allclose(matrices, independent, atol=1e-12)
    recovered = bridge.triton_R_to_euler_zyz(matrices)
    rebuilt = bridge.euler_zyz_to_triton_R(*recovered.T)
    assert np.max(np.abs(rebuilt - matrices)) < 1e-5
    np.testing.assert_allclose(np.linalg.det(matrices), 1.0, atol=1e-12)

    matrix = bridge.euler_zyz_to_triton_R(31, 57, -83)
    assert not np.allclose(matrix, matrix.T)
    k = np.array([2.0, 3.0, 0.0])
    np.testing.assert_allclose(matrix @ k, (rz(31) @ ry(57) @ rz(-83)) @ k)

    with pytest.raises(ValueError):
        bridge.triton_R_to_euler_zyz(np.diag([-1.0, 1.0, 1.0]))


def test_origin_bijection_and_phase_sign():
    x = np.array([1.3, -2.7, 0.0])
    y = np.array([-4.1, 0.2, 7.4])
    pixel = np.array([1.1, 1.5, 2.2])
    shifts = bridge.relion_origins_to_shifts(x, y)
    np.testing.assert_allclose(shifts, np.stack((-y, -x), axis=-1))
    physical = bridge.relion_origins_to_shifts(x * pixel, y * pixel, pixel, angstrom=True)
    np.testing.assert_allclose(physical, shifts, atol=1e-12)
    back = bridge.shifts_to_relion_origins(shifts, pixel, angstrom=True)
    np.testing.assert_allclose(back, np.stack((x * pixel, y * pixel), axis=-1), atol=1e-12)

    n = 16
    image = np.zeros((n, n))
    image[0, 0] = 1
    sr, sc = -2, 3
    shifted = np.roll(image, (sr, sc), axis=(0, 1))
    ky = np.fft.fftfreq(n) * n
    kx = np.arange(n // 2 + 1)
    prediction = np.exp(-2j * np.pi * (ky[:, None] * sr + kx[None, :] * sc) / n)
    np.testing.assert_allclose(np.fft.rfft2(shifted), prediction, atol=1e-12)


@pytest.mark.parametrize("sym,count", [("C1", 1), ("C7", 7), ("D4", 8), ("T", 12), ("O", 24), ("I1", 60)])
def test_point_groups(sym, count):
    group = bridge.build_point_group_symmetry(sym)
    assert group.shape == (count, 3, 3)
    np.testing.assert_allclose(np.linalg.det(group), 1.0, atol=1e-12)
    for left in group:
        for right in group:
            error = np.max(np.abs(group - left @ right), axis=(1, 2))
            assert error.min() < 1e-10


def test_star_multiblock_roundtrip(tmp_path):
    text = """# version 30001
data_optics
loop_
_rlnOpticsGroup #1
_rlnImagePixelSize #2
_rlnUnknownOptics #3
7 1.5 'text # with spaces'
19 2.0 "_quoted_value"

data_particles
loop_
_rlnImageName #1
_rlnOpticsGroup #2
_rlnUnknownParticle #3
'1@stack with spaces.mrcs' 19
;first line
second 'quoted' line
;
2@stack.mrcs 7 ?
"""
    blocks = bridge.parse_star(text)
    path = tmp_path / "roundtrip.star"
    bridge.write_star(path, blocks)
    assert bridge.read_star(path) == blocks
    assert blocks[1].loops[0].rows[0]["_rlnOpticsGroup"] == "19"

    with pytest.raises(ValueError):
        bridge.parse_star("data_x\nloop_\n_a\n_b\n1\n")


def make_particle_fixture(tmp_path, modern=True):
    rng = np.random.default_rng(34)
    rows = []
    optics_rows = []
    specs = [(7, 16, 1.5), (19, 12, 2.0)] if modern else [(7, 16, 1.5)]
    for group, n, pixel in specs:
        stack = tmp_path / f"particles_{group}.mrcs"
        optics_rows.append(
            {
                "_rlnOpticsGroup": str(group),
                "_rlnImagePixelSize": str(pixel),
                "_rlnImageSize": str(n),
                "_rlnVoltage": "300",
                "_rlnSphericalAberration": "2.7",
                "_rlnAmplitudeContrast": "0.1",
                "_rlnUnknownOptics": f"keep group {group}",
            }
        )
        images = []
        ky = np.fft.fftfreq(n) * n
        kx = np.arange(n // 2 + 1)
        yy, xx = np.meshgrid(ky, kx, indexing="ij")
        s2 = (xx ** 2 + yy ** 2) / ((n * pixel) ** 2)
        lam = float(bridge.wavelength_A(300))
        chi = np.pi * lam * 12000 * s2 - 0.5 * np.pi * 2.7e7 * (lam ** 3) * (s2 ** 2)
        ctf = -(np.sqrt(0.99) * np.sin(chi) + 0.1 * np.cos(chi))
        support = xx ** 2 + yy ** 2 <= (n // 2 - 1) ** 2

        gaussian = np.exp(-2 * (np.pi ** 2) * (2.0 ** 2) * s2) / (pixel ** 2)
        for j in range(12):
            origin = rng.uniform(-0.8, 0.8, 2)
            sr, sc = -origin[1], -origin[0]
            phase = np.exp(-2j * np.pi * (yy * sr + xx * sc) / n)
            spectrum = ctf * gaussian * phase * support
            triton_image = np.fft.fftshift(np.fft.irfft2(spectrum, s=(n, n)))
            images.append(-triton_image.astype(np.float32))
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
                "_rlnUnknownParticle": f"keep particle {group}:{j}",
            }
            if modern:
                row.update(
                    {
                        "_rlnOpticsGroup": str(group),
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
                        "_rlnDetectorPixelSize": "15",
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
        blocks.append(bridge.Block("optics", loops=[bridge.Loop(list(optics_rows[0]), optics_rows)]))
    blocks.append(bridge.Block("particles" if modern else "images", loops=[bridge.Loop(list(rows[0]), rows)]))
    path = tmp_path / "particles.star"
    bridge.write_star(path, blocks)
    return path, blocks


def test_particle_metadata_legacy_and_modern(tmp_path):
    for modern in (False, True):
        directory = tmp_path / str(modern)
        directory.mkdir()
        path, original = make_particle_fixture(directory, modern)
        particles = bridge.Particles(path)
        saved = directory / "updated.star"
        bridge.write_star(saved, particles.updated_blocks())
        reread = bridge.Particles(saved)
        np.testing.assert_allclose(reread.R, particles.R, atol=1e-6)
        np.testing.assert_allclose(reread.S, particles.S, atol=1e-6)
        np.testing.assert_array_equal(reread.half, particles.half)
        before = original[-1].loops[0].rows
        after = bridge.read_star(saved)[-1].loops[0].rows
        assert [x["_rlnUnknownParticle"] for x in before] == [x["_rlnUnknownParticle"] for x in after]


def test_missing_subsets_keep_duplicate_images_together(tmp_path):
    path, blocks = make_particle_fixture(tmp_path)
    loop = blocks[-1].loops[0]
    loop.columns.remove("_rlnRandomSubset")
    for row in loop.rows:
        del row["_rlnRandomSubset"]
    loop.rows.append(dict(loop.rows[0]))
    bridge.write_star(path, blocks)
    particles = bridge.Particles(path)
    assert particles.half[0] == particles.half[-1]
    np.testing.assert_array_equal(particles.half, bridge.Particles(path).half)


@pytest.mark.parametrize("modern", [False, True])
def test_abinitio_particles_ignore_all_pose_metadata(tmp_path, modern):
    path, blocks = make_particle_fixture(tmp_path, modern=modern)
    loop = blocks[-1].loops[0]
    loop.columns.extend(["_rlnAnglePsiPrior", "_rlnOriginXPriorAngst"])
    for row in loop.rows:
        for key in list(row):
            if key.startswith(("_rlnAngle", "_rlnOrigin")):
                row[key] = "not-a-number"
        row["_rlnAnglePsiPrior"] = "nan"
        row["_rlnOriginXPriorAngst"] = "inf"
        row["_rlnRandomSubset"] = "1"
    blocks[-1].values["_rlnAngleRotPrior"] = "invalid"
    bridge.write_star(path, blocks)
    particles = bridge.Particles(path, ignore_pose_priors=True, require_halfsets=False)
    np.testing.assert_array_equal(particles.R, np.broadcast_to(np.eye(3), particles.R.shape))
    np.testing.assert_array_equal(particles.S, np.zeros_like(particles.S))
    assert all(not key.startswith(("_rlnAngle", "_rlnOrigin")) for key in particles.loop.columns)
    particles.R[:] = bridge.euler_zyz_to_triton_R(10, 25, 30)
    particles.S[:] = [1.25, -0.5]
    output = particles.updated_blocks()
    assert "_rlnAngleRotPrior" not in output[-1].values
    assert not any("Prior" in key for key in output[-1].loops[0].columns)
    assert float(output[-1].loops[0].rows[0]["_rlnAngleTilt"]) == pytest.approx(25)
    assert output[-1].loops[0].rows[0]["_rlnUnknownParticle"].startswith("keep particle")


def test_abinitio_fourier_loader_preserves_sampling_and_row_order(tmp_path):
    path, _ = make_particle_fixture(tmp_path)
    particles = bridge.Particles(path, ignore_pose_priors=True, require_halfsets=False)
    loader, ctfs, size, pixel = bridge.abinitio_particle_loader(particles, 8, "cpu", False)
    assert size == 8
    assert pixel == pytest.approx(3.0)
    assert torch.all(ctfs[:, 6] == pixel)
    coords = torch.tensor([[0, 0], [1, -2], [2, 1]], dtype=torch.int64)
    ids = torch.tensor([15, 1, 14, 1], dtype=torch.int64)
    actual = loader(ids, coords).numpy()
    expected = []
    for row_id in ids.tolist():
        stack, index = particles.identities[row_id]
        with mrcfile.mmap(stack, permissive=False) as handle:
            image = np.array(handle.data[index], copy=True) / particles.norms[row_id]
        spectrum = np.fft.rfft2(np.fft.ifftshift(image))
        native = particles.sizes[row_id]
        expected.append(spectrum[coords[:, 1].numpy() % native, coords[:, 0].numpy()] * (size / native) ** 2)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=1e-5)
    particles.pixels[0] *= 1.1
    with pytest.raises(ValueError, match="common physical box"):
        bridge.abinitio_particle_loader(particles, 8, "cpu", False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual Triton GPU required")
def test_abinitio_external_job_without_input_poses(tmp_path, monkeypatch):
    from triton_cryoem import ab_initio

    observed = {}
    original_reconstruct = ab_initio.run_ab_initio_reconstruction

    def capture_result(*args, **kwargs):
        result = original_reconstruct(*args, **kwargs)
        observed["shifts"] = result.shifts.detach().cpu().numpy()
        return result

    monkeypatch.setattr(ab_initio, "run_ab_initio_reconstruction", capture_result)
    path, blocks = make_particle_fixture(tmp_path)
    loop = blocks[-1].loops[0]
    pose_keys = [key for key in loop.columns if key.startswith(("_rlnAngle", "_rlnOrigin"))]
    loop.columns[:] = [key for key in loop.columns if key not in pose_keys]
    for row in loop.rows:
        for key in pose_keys:
            row.pop(key)
    bridge.write_star(path, blocks)
    output = tmp_path / "External" / "initial"
    code = bridge.main([
        "--o", str(output), "--in_parts", str(path), "--mode", "abinitio",
        "--iterations", "2", "--batch_size", "4", "--abinitio_box_size", "8",
        "--abinitio_global_rotations", "16", "--abinitio_rotation_chunk_size", "8",
        "--abinitio_top_b", "2", "--abinitio_shift_range", "1", "--abinitio_shift_step", "0.5",
    ])
    assert code == 0
    assert (output / "RELION_JOB_EXIT_SUCCESS").exists()
    volume, pixels = bridge.read_mrc(output / "run_class001.mrc")
    assert volume.shape == (8, 8, 8)
    assert np.isfinite(volume).all() and np.max(np.abs(volume)) > 0
    assert pixels[0] == pytest.approx(3.0)
    saved = bridge.Particles(output / "run_data.star")
    assert np.isfinite(saved.R).all() and np.isfinite(saved.S).all()
    # Modern STAR origins are physical translations, even across different
    # original optics sampling: -origin(y, x) = coarse shift * map pixel size.
    for row, shift in zip(saved.rows, observed["shifts"]):
        np.testing.assert_allclose(
            [-float(row["_rlnOriginYAngst"]), -float(row["_rlnOriginXAngst"])],
            shift * pixels[0],
            atol=1e-6,
        )
    summary = json.loads((output / "abinitio_summary.json").read_text())
    assert summary["input_pose_priors_ignored"]
    assert summary["reference_map_used"] is False
    nodes = bridge.read_star(output / "RELION_OUTPUT_NODES.star")[0].loops[0].rows
    assert len(nodes) == 2
    assert not any("halfmap" in row["_rlnPipeLineNodeTypeLabel"] for row in nodes)


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()),
                    reason="GPU required")
def test_external_job_gpu_end_to_end(tmp_path):
    path, original = make_particle_fixture(tmp_path)
    output = tmp_path / "External" / "job001"
    code = bridge.main(
        [
            "--o",
            str(output),
            "--in_parts",
            str(path),
            "--mode",
            "reconstruct",
            "--oversample",
            "1.5",
            "--sym",
            "O",
            "--batch_size",
            "4",
            "--param1",
            "preserved-extra",
        ]
    )
    assert code == 0
    expected = [
        "RELION_JOB_EXIT_SUCCESS",
        "RELION_OUTPUT_NODES.star",
        "run_half1_class001_unfil.mrc",
        "run_half2_class001_unfil.mrc",
        "run_class001.mrc",
        "run_data.star",
        "fsc_summary.json",
    ]
    for filename in expected:
        assert (output / filename).is_file()
    assert not (output / "RELION_JOB_EXIT_FAILURE").exists()
    for half in (1, 2):
        volume, pixel = bridge.read_mrc(output / f"run_half{half}_class001_unfil.mrc")
        assert volume.shape == (16, 16, 16)
        assert np.isfinite(volume).all()
        assert np.max(np.abs(volume)) > 0
        assert pixel[0] == pytest.approx(1.5)
    updated = bridge.read_star(output / "run_data.star")
    assert [row["_rlnUnknownParticle"] for row in updated[-1].loops[0].rows] == [
        row["_rlnUnknownParticle"] for row in original[-1].loops[0].rows
    ]
    nodes = bridge.read_star(output / "RELION_OUTPUT_NODES.star")[0]
    assert nodes.name == "output_nodes"
    labels = [r["_rlnPipeLineNodeTypeLabel"] for r in nodes.loops[0].rows]
    assert labels.count("DensityMap.mrc.halfmap") == 2


def test_failure_marker(tmp_path):
    output = tmp_path / "External" / "broken"
    code = bridge.main(["--o", str(output), "--in_parts", str(tmp_path / "missing.star"), "--device", "cpu"])
    assert code != 0
    assert (output / "RELION_JOB_EXIT_FAILURE").exists()
    assert not (output / "RELION_JOB_EXIT_SUCCESS").exists()


@pytest.mark.parametrize("padding", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Apple GPU required"))])
def test_official_external_hook_and_normalization(tmp_path, padding, device):
    n = 8
    p = int(n * padding)
    shape = (p, p, p // 2 + 1)
    real = np.zeros(shape, dtype=np.float32)
    imag = np.zeros(shape, dtype=np.float32)
    weight = np.ones(shape, dtype=np.float32)
    real[0, 0, 0] = 3.0

    paths = [tmp_path / name for name in ("real.mrc", "imag.mrc", "weight.mrc")]
    for path, array in zip(paths, (real, imag, weight)):
        bridge.write_mrc(path, array, 1.5)

    destination = tmp_path / "custom_result.mrc"
    general = {
        "_rlnExtReconsDataReal": str(paths[0]),
        "_rlnExtReconsDataImag": str(paths[1]),
        "_rlnExtReconsWeight": str(paths[2]),
        "_rlnExtReconsResult": str(destination),
        "_rlnReferenceDimensionality": "3",
        "_rlnOriginalImageSize": str(n),
        "_rlnCurrentImageSize": "6",
        "_rlnPaddingFactor": str(padding),
        "_rlnTau2FudgeFactor": "1",
        "_rlnPixelSize": "1.5",
    }
    tau_columns = ["_rlnSpectralIndex", "_rlnReferenceTau2", "_rlnGoldStandardFsc"]
    tau_rows = [dict(zip(tau_columns, (str(i), "2", "0.5"))) for i in range(n // 2 + 1)]
    hook = tmp_path / "run_external_reconstruct.star"
    bridge.write_star(
        hook,
        [
            bridge.Block("external_reconstruct_general", values=general),
            bridge.Block("external_reconstruct_tau2", loops=[bridge.Loop(tau_columns, tau_rows)]),
        ],
    )
    assert bridge.main([str(hook), "--device", device]) == 0
    volume, pixels = bridge.read_mrc(destination)
    assert volume.shape == (n, n, n)
    assert pixels[0] == pytest.approx(1.5)

    expected_center = 3.0 / (1.0 + 1.0 / ((padding ** 3) * 2.0)) / ((padding ** 3) * n)
    coordinate = np.arange(n) - n // 2
    radius = np.sqrt(coordinate[:, None, None] ** 2 + coordinate[None, :, None] ** 2 + coordinate[None, None, :] ** 2)
    oracle = expected_center / (np.sinc(radius / (padding * n)) ** 2)
    np.testing.assert_allclose(volume, oracle, rtol=2e-6, atol=1e-7)


def test_hook_rejects_negative_weights():
    n = 8
    shape = (n, n, n // 2 + 1)
    with pytest.raises(ValueError, match="Negative"):
        bridge.external_reconstruct_arrays(
            np.zeros(shape),
            np.zeros(shape),
            -np.ones(shape),
            np.ones(n // 2 + 1),
            original_size=n,
            current_size=n,
            padding_factor=1,
            device="cpu",
        )


def test_device_resolution_auto_explicit_and_legacy_fallback(monkeypatch):
    assert bridge.resolve_devices(None, "cpu") == (torch.device("cpu"),)
    assert bridge.resolve_devices("cpu", "cuda:7") == (torch.device("cpu"),)
    assert bridge.resolve_devices(" cpu, cpu ", "cuda:7") == (torch.device("cpu"),) * 2
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert bridge.resolve_devices("auto", "cpu") == (torch.device("mps"),)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert bridge.resolve_devices("auto", "cuda:7") == (torch.device("cpu"),)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert bridge.resolve_devices("auto", "cpu") == tuple(torch.device(f"cuda:{i}") for i in range(3))


@pytest.mark.parametrize("devices", ["", ",", "cpu,", "cpu,,cpu", "meta", "not-a-device", "mps:1", "mps,mps", "mps,cpu"])
def test_device_resolution_rejects_invalid_lists(devices):
    with pytest.raises((ValueError, RuntimeError)):
        bridge.resolve_devices(devices, "cpu")


def _small_multidevice_fixture(tmp_path):
    path, blocks = make_particle_fixture(tmp_path)
    # Uneven half sizes and partial batches, with both native optics samplings.
    loop = blocks[-1].loops[0]
    loop.rows[:] = loop.rows[:7] + loop.rows[12:17]
    bridge.write_star(path, blocks)
    return path


def _run_device_job(path, output, mode, *, multiple, device="cpu", oversample=1.0):
    options = [
        "--o", str(output), "--in_parts", str(path), "--mode", mode,
        "--batch_size", "2", "--iterations", "2", "--j", "1",
        "--oversample", str(oversample),
    ]
    options += ["--devices", f"{device},{device}"] if multiple else ["--device", device]
    if mode == "refine":
        options += ["--resolutions", "0", "--angle_step", "2", "--shift_step", "0.75",
                    "--defocus_polish", "1"]
    elif mode == "abinitio":
        options += ["--abinitio_box_size", "8", "--abinitio_global_rotations", "16",
                    "--abinitio_rotation_chunk_size", "5", "--abinitio_top_b", "2",
                    "--abinitio_shift_range", "1", "--abinitio_shift_step", "0.5",
                    "--abinitio_seed", "73"]
    assert bridge.main(options) == 0
    assert (output / "RELION_JOB_EXIT_SUCCESS").is_file()
    assert not (output / "RELION_JOB_EXIT_FAILURE").exists()
    return bridge.Particles(output / "run_data.star")


@pytest.mark.parametrize("mode,oversample", [("reconstruct", 1.0), ("reconstruct", 1.5), ("refine", 1.0)])
def test_cpu_multidevice_jobs_match_single_and_isolate_halves(tmp_path, mode, oversample):
    path = _small_multidevice_fixture(tmp_path)
    original = bridge.Particles(path)
    single_dir, multiple_dir = tmp_path / "single", tmp_path / "multiple"
    single = _run_device_job(path, single_dir, mode, multiple=False, oversample=oversample)
    multiple = _run_device_job(path, multiple_dir, mode, multiple=True, oversample=oversample)
    np.testing.assert_array_equal(multiple.half, original.half)
    for name in ("R", "S", "C"):
        np.testing.assert_allclose(getattr(multiple, name), getattr(single, name), atol=2e-6, rtol=2e-6)
    expected_maps = {}
    for name in ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc", "run_class001.mrc"):
        expected, _ = bridge.read_mrc(single_dir / name)
        actual, _ = bridge.read_mrc(multiple_dir / name)
        assert np.isfinite(actual).all() and np.max(np.abs(actual)) > 0
        np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-5)
        expected_maps[name] = actual
    summary = json.loads((multiple_dir / "fsc_summary.json").read_text())
    single_summary = json.loads((single_dir / "fsc_summary.json").read_text())
    assert summary["devices"] == ["cpu", "cpu"]
    assert summary["independent_half_processing"] is True
    assert summary["particle_counts"] == [7, 5]
    assert summary["unhandled_external_arguments"] == []
    np.testing.assert_allclose(summary["fsc"], single_summary["fsc"], atol=2e-6, rtol=2e-5)

    stacks = {}
    for stack, _ in original.identities:
        if stack not in stacks:
            with mrcfile.open(stack) as handle:
                stacks[stack] = handle.data.copy()
    rng = np.random.default_rng(18)
    for changed_half in (1, 2):
        for stack, data in stacks.items():
            changed = data.copy()
            for row_id, (row_stack, image_id) in enumerate(original.identities):
                if row_stack == stack and original.half[row_id] == changed_half:
                    changed[image_id] += rng.normal(0, 0.03, changed[image_id].shape).astype(np.float32)
            with mrcfile.open(stack, mode="r+") as handle:
                handle.data[:] = changed
        output = tmp_path / f"changed_half{changed_half}"
        result = _run_device_job(path, output, mode, multiple=True, oversample=oversample)
        untouched = 3 - changed_half
        unchanged_name = f"run_half{untouched}_class001_unfil.mrc"
        unchanged_map, _ = bridge.read_mrc(output / unchanged_name)
        np.testing.assert_array_equal(unchanged_map, expected_maps[unchanged_name])
        selected = original.half == untouched
        for name in ("R", "S", "C"):
            np.testing.assert_array_equal(getattr(result, name)[selected], getattr(multiple, name)[selected])
        changed_name = f"run_half{changed_half}_class001_unfil.mrc"
        changed_map, _ = bridge.read_mrc(output / changed_name)
        assert not np.allclose(changed_map, expected_maps[changed_name], atol=1e-7, rtol=1e-5)


def test_cpu_multidevice_abinitio_matches_single_without_claiming_halfmaps(tmp_path):
    path = _small_multidevice_fixture(tmp_path)
    original = bridge.Particles(path)
    single_dir, multiple_dir = tmp_path / "single", tmp_path / "multiple"
    single = _run_device_job(path, single_dir, "abinitio", multiple=False)
    multiple = _run_device_job(path, multiple_dir, "abinitio", multiple=True)
    for name in ("R", "S", "C"):
        np.testing.assert_allclose(getattr(multiple, name), getattr(single, name), atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(multiple.half, original.half)
    expected, _ = bridge.read_mrc(single_dir / "run_class001.mrc")
    actual, _ = bridge.read_mrc(multiple_dir / "run_class001.mrc")
    assert np.isfinite(actual).all() and np.max(np.abs(actual)) > 0
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
    summary = json.loads((multiple_dir / "abinitio_summary.json").read_text())
    assert summary["devices"] == ["cpu", "cpu"]
    assert summary["input_pose_priors_ignored"] is True
    assert summary["reference_map_used"] is False
    assert summary["independent_half_processing"] is False
    assert summary["gold_standard_provenance_certified"] is False
    assert summary["unhandled_external_arguments"] == []
    assert not list(multiple_dir.glob("run_half*.mrc"))
    nodes = bridge.read_star(multiple_dir / "RELION_OUTPUT_NODES.star")[0].loops[0].rows
    assert not any("halfmap" in row["_rlnPipeLineNodeTypeLabel"] for row in nodes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual Triton GPU required")
@pytest.mark.parametrize("mode", ["reconstruct", "refine"])
def test_logical_cuda_workers_match_single_device(tmp_path, mode):
    path = _small_multidevice_fixture(tmp_path)
    single_dir, multiple_dir = tmp_path / "single", tmp_path / "multiple"
    single = _run_device_job(path, single_dir, mode, multiple=False, device="cuda:0")
    torch.cuda.synchronize(0)
    allocated_before = torch.cuda.memory_allocated(0)
    multiple = _run_device_job(path, multiple_dir, mode, multiple=True, device="cuda:0")
    torch.cuda.synchronize(0)
    retained_bytes = torch.cuda.memory_allocated(0) - allocated_before
    # Tiny rotations on fresh worker streams must not retain a BLAS workspace
    # per stream. Check live allocations, without hiding them via cache cleanup.
    assert retained_bytes < 32 * 1024**2, f"Worker streams retained {retained_bytes / 1024**2:.1f} MiB"
    for name in ("R", "S", "C"):
        np.testing.assert_allclose(getattr(multiple, name), getattr(single, name), atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(multiple.half, single.half)
    for name in ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc", "run_class001.mrc"):
        expected, _ = bridge.read_mrc(single_dir / name)
        actual, _ = bridge.read_mrc(multiple_dir / name)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
    summary = json.loads((multiple_dir / "fsc_summary.json").read_text())
    assert summary["devices"] == ["cuda:0", "cuda:0"]
    assert summary["independent_half_processing"] is True

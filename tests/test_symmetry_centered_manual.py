"""CPU regression tests for checking an operator-supplied point group."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


# Keep the CPU detector test independent of the optional GPU kernels.
spec = importlib.util.spec_from_file_location(
    "symmetry_under_test", Path(__file__).resolve().parents[1] / "triton_cryoem" / "symmetry.py"
)
sym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sym)

CENTER_XYZ = (0.40, -0.25, 0.55)


def _halves(d2):
    rng = torch.Generator().manual_seed(107)
    v = torch.zeros((40,) * 3, dtype=torch.float64)
    patch = torch.randn((13,) * 3, generator=rng, dtype=v.dtype)
    if d2:
        # Even sign changes about the voxel at (6, 6, 6) generate D2.
        patch = (patch + patch.flip(0, 1) + patch.flip(0, 2) + patch.flip(1, 2)) / 2
    v[14:27, 14:27, 14:27] = patch
    f = torch.fft.fftfreq(len(v), dtype=v.dtype)
    z, y, x = torch.meshgrid(f, f, f, indexing="ij")
    dx, dy, dz = CENTER_XYZ
    ramp = torch.exp(-2j * torch.pi * (x * dx + y * dy + z * dz))
    shifted = torch.fft.ifftn(torch.fft.fftn(v) * ramp).real
    return tuple(shifted + 0.002 * torch.randn(v.shape, generator=rng, dtype=v.dtype) for _ in range(2))


def _detect(d2, manual="D2"):
    return sym.detect_symmetry_from_c1(
        *_halves(d2), candidate_groups=("C2", "D2"), manual_symmetry=manual,
        n_frames=1, n_points=192, n_null=99, seed=387,
    )


def test_shifted_d2_manual_validation_and_center():
    result = _detect(True)
    assert result["manual_validation"]["name"] == "D2"
    assert result["manual_validation"]["passed"]
    assert result["proposed_groups"][0] == "D2"
    candidate = next(c for c in result["candidates"] if c["name"] == "D2")
    np.testing.assert_allclose(candidate["center_xyz_px"], CENTER_XYZ, atol=0.10)
    # Axis ordering and signs are not identifiable for D2.
    assert np.min(np.abs(candidate["U_align"]).max(axis=1)) > 0.99


def test_manual_d2_does_not_override_asymmetric_signal():
    result = _detect(False)
    assert not result["manual_validation"]["passed"]
    assert "D2" not in result["proposed_groups"]
    assert not result["collapse_authorized"]


def test_manual_group_name_is_validated():
    with pytest.raises(ValueError):
        _detect(True, manual="D0")


def test_manual_candidate_added_and_single_seed_is_not_a_half_map_test():
    seed, _ = _halves(True)
    result = sym.detect_symmetry_from_c1(
        seed, seed_radius=12, candidate_groups=(), manual_symmetry=" d2 ",
        n_frames=1, n_points=192, seed=387,
    )
    assert result["selected_group"] == "D2"
    assert result["evidence"] == "single_seed_screen"
    assert result["candidates"][0]["pure_noise_p_fwer"] is None
    assert not result["collapse_authorized"]


def test_strided_d2_statistics_equal_contiguous():
    seed, _ = _halves(True)
    v = torch.fft.rfftn(seed).contiguous().transpose(0, 1)
    w = v.abs().contiguous().transpose(0, 1)
    group = sym.build_point_group("D2", dtype=torch.float64)
    actual = sym.symmetrize_halfspace_cubic_exact(v, w, group)
    expected = sym.symmetrize_halfspace_cubic_exact(v.contiguous(), w.contiguous(), group)
    torch.testing.assert_close(actual, expected)

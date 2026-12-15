"""CPU contracts for the mass estimate and Stage0 spatial and frequency tapers."""
import math

import pytest
import torch

from triton_cryoem.protein_size import protein_diameter_angstrom, size_search_weight, size_support_fractions


def test_assembly_mass_to_diameter():
    diameter = protein_diameter_angstrom(50)
    assert diameter == pytest.approx(48.73317)
    assert math.pi * diameter**3 / 6 == pytest.approx(50 * 1212)
    assert protein_diameter_angstrom(400) == pytest.approx(2 * diameter)


@pytest.mark.parametrize("mass", [0, -1, math.nan, math.inf, -math.inf, True])
def test_invalid_assembly_mass(mass):
    with pytest.raises(ValueError, match="mass"):
        protein_diameter_angstrom(mass)


def test_spatial_support_allows_shape_variation_at_fixed_mass():
    geometry = dict(diameter_angstrom=protein_diameter_angstrom(50), box_angstrom=128 * 1.072)
    template, centroid = size_support_fractions(**geometry)
    r = geometry["diameter_angstrom"] / (2 * 1.072)
    assert [v * 64 for v in template] == pytest.approx([.8 * 1.1 * r, 1.15 * 1.1 * r])
    assert [v * 64 for v in centroid] == pytest.approx([.7 * 1.1 * r, 1.1 * r])
    wider, core = size_support_fractions(**geometry, radius_scale=1.2)
    assert wider[1] > template[1] > core[1] > centroid[1]
    assert size_support_fractions(**geometry, radius_scale=4.) == ((.55, .70), (.55, .70))


@pytest.mark.parametrize("scale", [0., -1., math.nan, math.inf])
def test_invalid_spatial_scale(scale):
    with pytest.raises(ValueError, match="radius scale"):
        size_support_fractions(diameter_angstrom=48., box_angstrom=137.216, radius_scale=scale)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_size_taper_continuous_radii(dtype):
    r = torch.tensor([0., 1e-5, 0.41, 1., 2., 3.], dtype=dtype)
    w = size_search_weight(r, diameter_angstrom=48., box_angstrom=137.216)
    assert w[0] == 0
    assert w[1].item() == pytest.approx((math.pi * 48e-5 / 137.216)**2 / 4, abs=1e-16)
    expected = torch.tensor([0.04969443, 0.26650796, 0.74380224, 0.98187473], dtype=dtype)
    torch.testing.assert_close(w[2:], expected, rtol=1e-6, atol=5e-7)
    torch.testing.assert_close(w, size_search_weight(r * 2, diameter_angstrom=48.,
                                                    box_angstrom=274.432))

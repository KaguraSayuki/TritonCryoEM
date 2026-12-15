"""Estimate a compact protein's equivalent sphere diameter from its total mass.

Standalone CPU example: python triton_cryoem/protein_size.py 50
"""
from __future__ import annotations

import math

# Allow a modest departure from a sphere at fixed mass, in real space only.
DEFAULT_SUPPORT_RADIUS_SCALE = 1.10


def protein_diameter_angstrom(mass_kda: float) -> float:
    """Use the whole assembly's mass in kDa. Elongated particles can span more.

    A typical protein partial specific volume of 0.73 cm^3/g gives 1212 A^3/kDa
    (Erickson 2009, doi:10.1007/s12575-009-9008-x, Eq. 2.1).
    """
    if isinstance(mass_kda, bool) or not math.isfinite(mass_kda) or mass_kda <= 0:
        raise ValueError("total protein mass in kDa must be finite and positive")
    return (6 * 1212 / math.pi) ** (1 / 3) * mass_kda ** (1 / 3)


def size_support_fractions(*, diameter_angstrom: float, box_angstrom: float,
                           radius_scale: float = DEFAULT_SUPPORT_RADIUS_SCALE):
    """Cosine taper intervals for signed templates and centroid power, in half-box units.

    The equivalent sphere sets the scale, not a hard molecular boundary.
    Retain the original Stage0 support as an upper bound for large assemblies.
    """
    if not all(math.isfinite(v) and v > 0 for v in (diameter_angstrom, box_angstrom)):
        raise ValueError("diameter and box length must be finite and positive")
    if not math.isfinite(radius_scale) or radius_scale <= 0:
        raise ValueError("support radius scale must be finite and positive")
    radius = radius_scale * diameter_angstrom / box_angstrom
    template = (min(.55, .80 * radius), min(.70, 1.15 * radius))
    centroid = (min(.55, .70 * radius), min(.70, radius))
    return template, centroid


def size_search_weight(radius, *, diameter_angstrom: float, box_angstrom: float):
    """Heuristic search taper at continuous Fourier radii in cycles per box.

    Subtract the squared normalized disk transform from unity. This geometric
    factor is independent of noise precision and is only used for pose search.
    """
    import torch

    if not all(math.isfinite(v) and v > 0 for v in (diameter_angstrom, box_angstrom)):
        raise ValueError("diameter and box length must be finite and positive")
    x = radius * (math.pi * diameter_angstrom / box_angstrom)
    # Near DC use the series to avoid cancellation and division by zero.
    small = x.abs() < 0.05
    safe = torch.where(small, 1., x)
    disk = 2 * torch.special.bessel_j1(safe) / safe
    x2 = x.square()
    return torch.where(small, x2 * (0.25 - 5 * x2 / 192), 1 - disk.square()).clamp(0, 1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mass_kda", type=float, help="total protein assembly mass in kDa")
    args = parser.parse_args()
    try:
        diameter = protein_diameter_angstrom(args.mass_kda)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{args.mass_kda:g} kDa -> equivalent sphere diameter {diameter:.2f} A ({diameter/10:.3f} nm)")

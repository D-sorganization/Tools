"""Gravitational energy shared by the absolute-angle Plane Tilts kernels."""

import math
import sys
from fractions import Fraction


def potential_energy_j(
    gravity: float, arms: tuple[float, float], angles: tuple[float, float]
) -> float:
    """Return potential in joules relative to the hanging equilibrium.

    Args:
        gravity: Validated in-plane gravitational acceleration in m/s².
        arms: Mass-weighted link lengths in kg m.
        angles: Absolute link angles from the downward direction in radians.
    """
    first, second = arms
    sine1, sine2 = math.sin(angles[0] / 2), math.sin(angles[1] / 2)
    # 1 - cos(theta) = 2 sin²(theta/2), even when cos rounds to one.
    rise = first * sine1 * sine1 + second * sine2 * sine2
    if rise < sys.float_info.min and (sine1 or sine2):
        # Subnormal link contributions can vanish separately. Round only
        # after their sum and the gravity factor have restored the scale.
        weighted = Fraction(first) * Fraction(sine1) ** 2
        weighted += Fraction(second) * Fraction(sine2) ** 2
        return float(2 * Fraction(gravity) * weighted)
    return gravity * (2 * rise)

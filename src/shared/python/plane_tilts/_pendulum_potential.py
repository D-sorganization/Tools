"""Gravitational energy shared by the absolute-angle Plane Tilts kernels."""

import math
import sys
from fractions import Fraction

# At the gate's largest angle (2π), the 80th-order remainder is below
# 1e-55 per unit coefficient. Require agreement even at a rounding boundary.
_MAX_COSINE_TERMS = 40


def _tiny_potential_j(
    gravity: float, arms: tuple[float, float], angles: tuple[float, float]
) -> float:
    """Round the sum once, including when its quadratic term is a midpoint."""
    squared = [Fraction(angle) ** 2 for angle in angles]
    terms = [Fraction(gravity) * Fraction(arm) for arm in arms]
    total = Fraction(0)
    # Consecutive partial sums bound 1 - cos(theta) on opposite sides.
    # Keep refining if the quadratic term lands on a rounding midpoint.
    for order in range(2, 2 * _MAX_COSINE_TERMS + 1, 2):
        divisor = (order - 1) * order
        for index, square in enumerate(squared):
            terms[index] *= -square / divisor
        previous = total
        total -= terms[0] + terms[1]
        if float(previous) == float(total):
            return float(total)
    raise ArithmeticError("pendulum potential bounds do not resolve binary64")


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
    if rise < sys.float_info.min and any(angles):
        return _tiny_potential_j(gravity, arms, angles)
    return gravity * (2 * rise)

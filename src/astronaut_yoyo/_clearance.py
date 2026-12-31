"""Directional hand clearance from the exact quadratic for squared length."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from fractions import Fraction
from typing import TYPE_CHECKING

from ._axle_events import CLEAR_RADII, YoyoLabError

if TYPE_CHECKING:
    from .yoyo_lab_model import AxleYoyoParams


def _first_reached(
    interval: tuple[float, float], reached: Callable[[Fraction], bool]
) -> float | None:
    """Return the first representable absolute time at or after the inbound root."""
    start, stop = interval
    origin = Fraction(start)
    if not reached(Fraction(stop) - origin):
        return None
    # Nonnegative IEEE doubles have the same ordering as their unsigned bits.
    # Bisection terminates within 63 probes even for subnormal event times.
    lower, upper = struct.unpack(">QQ", struct.pack(">dd", start or 0.0, stop))
    while upper - lower > 1:
        middle = (lower + upper) // 2
        seconds = struct.unpack(">d", struct.pack(">Q", middle))[0]
        if reached(Fraction(seconds) - origin):
            upper = middle
        else:
            lower = middle
    return float(struct.unpack(">d", struct.pack(">Q", upper))[0])


def inbound_clearance(
    params: AxleYoyoParams, reduced_mass: float, start_s: float, length_m: float
) -> float | None:
    """Find the first descending crossing on a validated, inward loaded branch.

    The no-slip equations give (l²)'' = 2C with C = 2Ea²/(I + μa²).
    D = (l l')² - C (l² - 4a²) survives the elastic jump. Use launch
    invariants even after the flip so solver drift cannot decide its sign.

    Returns:
        The closed-interval arrival in seconds, or None without a crossing.
    """
    values = reduced_mass, start_s, length_m
    if (
        not all(
            type(value) in (int, float) and math.isfinite(value) for value in values
        )
        or reduced_mass <= 0
        or not 0 <= start_s <= params.max_duration_s
        or not CLEAR_RADII * params.axle_radius_m < length_m <= params.max_length_m
    ):
        raise YoyoLabError("invalid mass, clock or length for inbound branch")
    radius, mass = Fraction(params.axle_radius_m), Fraction(reduced_mass)
    length = Fraction(params.initial_length_m)
    spin = Fraction(params.initial_spin_radps)
    rate = Fraction(params.initial_angular_rate_radps)
    inertia = Fraction(params.axle_inertia_kgm2) + mass * radius**2
    curvature = radius**2 * (spin**2 + mass * (length * rate) ** 2 / inertia)
    limit = (Fraction(CLEAR_RADII) * radius) ** 2
    discriminant = (length * radius * (spin - rate)) ** 2 - curvature * (
        length**2 - limit
    )
    if discriminant <= 0:
        return None
    gap = Fraction(length_m) ** 2 - limit

    def reached(elapsed: Fraction) -> bool:
        # At the first root q = C t² + 2 sqrt(D) t. This predicate stays
        # true past the second root and never needs a rounded square root.
        elapsed_sq = elapsed**2
        remaining = gap - curvature * elapsed_sq
        return remaining <= 0 or remaining**2 <= 4 * discriminant * elapsed_sq

    return _first_reached((start_s, params.max_duration_s), reached)

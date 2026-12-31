"""Directional string events from the exact quadratic for squared length."""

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
    """Find the first binary64 value satisfying a monotone test above the start."""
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


def _launch_terms(
    params: AxleYoyoParams, reduced_mass: float
) -> tuple[Fraction, Fraction, Fraction]:
    """Return l0, -s l0 l0' and the constant half-acceleration of l²."""
    radius, mass = Fraction(params.axle_radius_m), Fraction(reduced_mass)
    length = Fraction(params.initial_length_m)
    spin = Fraction(params.initial_spin_radps)
    rate = Fraction(params.initial_angular_rate_radps)
    inertia = Fraction(params.axle_inertia_kgm2) + mass * radius**2
    curvature = radius**2 * (spin**2 + mass * (length * rate) ** 2 / inertia)
    return length, length * radius * (spin - rate), curvature


def _nearest_length(squared: Fraction, maximum: float) -> float:
    """Round a positive bounded square root without rounding its square first."""
    upper = _first_reached((0.0, maximum), lambda value: value**2 >= squared)
    if upper is None or squared <= 0:
        raise YoyoLabError("invalid squared length at the launch horizon")
    lower = math.nextafter(upper, 0.0)
    midpoint = (Fraction(lower) + Fraction(upper)) / 2
    if squared == midpoint**2:
        return float(midpoint)
    return lower if squared < midpoint**2 else upper


def launch_extension(
    params: AxleYoyoParams, reduced_mass: float, wrap: int
) -> tuple[float | None, float]:
    """Find outward extension on the initial loaded branch without prior clearance.

    Returns:
        First representable arrival and L, or None and the length at the horizon.
        For a launch at L moving inward, only the positive root is eligible.
    """
    if wrap not in (-1, 1) or not math.isfinite(reduced_mass) or reduced_mass <= 0:
        raise YoyoLabError("invalid wrap or reduced mass at launch")
    length, radial, curvature = _launch_terms(params, reduced_mass)
    initial = length**2
    maximum = Fraction(params.max_length_m) ** 2
    linear = -2 * wrap * radial

    def squared(time: Fraction) -> Fraction:
        return initial + time * (linear + curvature * time)

    horizon = params.max_duration_s
    arrival = _first_reached(
        (0.0, horizon), lambda time: time > 0 and squared(time) >= maximum
    )
    if arrival is not None:
        return arrival, params.max_length_m
    return None, _nearest_length(squared(Fraction(horizon)), params.max_length_m)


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
    length, radial, curvature = _launch_terms(params, reduced_mass)
    limit = Fraction(CLEAR_RADII * params.axle_radius_m) ** 2
    discriminant = radial**2 - curvature * (length**2 - limit)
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

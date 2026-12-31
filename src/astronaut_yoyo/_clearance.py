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


def _nearest_length(compare: Callable[[Fraction], Fraction], maximum: float) -> float:
    """Round by comparing trial squares with the exact squared length."""
    upper = _first_reached((0.0, maximum), lambda value: compare(value**2) >= 0)
    if upper is None or compare(Fraction(0)) >= 0:
        raise YoyoLabError("invalid squared length at the horizon")
    lower = math.nextafter(upper, 0.0)
    midpoint = (Fraction(lower) + Fraction(upper)) / 2
    difference = compare(midpoint**2)
    if difference == 0:
        return float(midpoint)
    return lower if difference > 0 else upper


def _extension_terms(
    params: AxleYoyoParams, reduced_mass: float, wrap: int
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Return l₀², L², signed l₀ l₀' and C for either extension event."""
    if wrap not in (-1, 1) or not math.isfinite(reduced_mass) or reduced_mass <= 0:
        raise YoyoLabError("invalid wrap or reduced mass at launch")
    length, radial, curvature = _launch_terms(params, reduced_mass)
    return length**2, Fraction(params.max_length_m) ** 2, -wrap * radial, curvature


def launch_extension(
    params: AxleYoyoParams, reduced_mass: float, wrap: int
) -> tuple[float | None, float]:
    """Find outward extension on the initial loaded branch without prior clearance.

    Returns:
        First representable arrival and L, or None and the length at the horizon.
        For a launch at L moving inward, only the positive root is eligible.
    """
    initial, maximum, offset, curvature = _extension_terms(params, reduced_mass, wrap)
    linear = 2 * offset

    def squared(time: Fraction) -> Fraction:
        return initial + time * (linear + curvature * time)

    horizon = params.max_duration_s
    arrival = _first_reached(
        (0.0, horizon), lambda time: time > 0 and squared(time) >= maximum
    )
    if arrival is not None:
        return arrival, params.max_length_m
    final = squared(Fraction(horizon))
    return None, _nearest_length(lambda trial: trial - final, params.max_length_m)


def _validate_inbound(
    params: AxleYoyoParams, reduced_mass: float, start_s: float, length_m: float
) -> None:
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


def _compare_square(peak: Fraction, clock_sq: Fraction, target: Fraction) -> Fraction:
    """Return the sign of target minus (√peak - √clock_sq)² without roots."""
    remainder = peak + clock_sq - target
    return -remainder if remainder < 0 else 4 * peak * clock_sq - remainder**2


def rewind_extension(
    params: AxleYoyoParams, reduced_mass: float, launch_wrap: int
) -> tuple[float | None, float]:
    """Locate the next outward extension after a jump with no prior clearance.

    Returns:
        The first representable arrival and L, or None and the horizon length.
        The clock starts at launch, including when the first jump is immediate.
    """
    initial, maximum, offset, curvature = _extension_terms(
        params, reduced_mass, launch_wrap
    )
    # At the first jump l l' changes from √D to -√D. Thereafter
    # l l' = Ct + offset - 2√D, reaching +√D again at Ct + offset = 3√D.
    discriminant = offset**2 + curvature * (maximum - initial)

    def reached(time: Fraction) -> bool:
        clock = curvature * time + offset
        return clock >= 0 and clock**2 >= 9 * discriminant

    horizon = params.max_duration_s
    arrival = _first_reached((0.0, horizon), reached)
    if arrival is not None:
        return arrival, params.max_length_m
    clock_sq = (curvature * Fraction(horizon) + offset) ** 2

    def compare(trial: Fraction) -> Fraction:
        target = discriminant + curvature * (trial - maximum)
        return _compare_square(4 * discriminant, clock_sq, target)

    return None, _nearest_length(compare, params.max_length_m)


def inbound_clearance(
    params: AxleYoyoParams, reduced_mass: float, start_s: float, length_m: float
) -> tuple[float | None, float | None]:
    """Find the first descending crossing on a validated, inward loaded branch.

    The no-slip equations give (l²)'' = 2C with C = 2Ea²/(I + μa²).
    D = (l l')² - C (l² - 4a²) survives the elastic jump. Use launch
    invariants even after the flip so solver drift cannot decide its sign.

    Returns:
        Arrival and pre-clearance horizon length, each None if inapplicable.
        A positive start denotes the return from L after an outward launch.
    """
    _validate_inbound(params, reduced_mass, start_s, length_m)
    length, radial, curvature = _launch_terms(params, reduced_mass)
    limit = Fraction(CLEAR_RADII * params.axle_radius_m) ** 2
    discriminant = radial**2 - curvature * (length**2 - limit)
    if discriminant <= 0:
        return None, None
    # D(z) = (l l')² at length z. On direct descent l l' = Ct - |b|.
    # After payout it is Ct + |b| - 2√D(L), with |b| = |l0 l0'|.
    # A launch initially moving inward with D(2a)>0 stops before any flip.
    offset = abs(radial) if start_s else Fraction(0)
    peak = (
        4 * (discriminant + curvature * (Fraction(length_m) ** 2 - limit))
        if start_s
        else radial**2
    )

    def compare(clock_sq: Fraction, trial: Fraction) -> Fraction:
        # D(trial length) >= (√peak - clock)², without rounding √peak.
        target = discriminant + curvature * (trial - limit)
        return _compare_square(peak, clock_sq, target)

    def reached(time: Fraction) -> bool:
        clock_sq = (curvature * time + offset) ** 2
        return clock_sq >= peak or compare(clock_sq, limit) >= 0

    horizon = params.max_duration_s
    arrival = _first_reached((0.0, horizon), reached)
    if arrival is not None:
        return arrival, None
    clock_sq = (curvature * Fraction(horizon) + offset) ** 2
    return None, _nearest_length(lambda trial: compare(clock_sq, trial), length_m)

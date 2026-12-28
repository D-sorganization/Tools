"""Directional event functions for the two smooth axle-winding branches."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

CLEAR_RADII = 2.0
_START_GUARD = 1e-15


def neutral_branch(
    interval: tuple[float, float],
    state: np.ndarray,
    motion: tuple[float, float],
    samples: int,
) -> tuple[np.ndarray, np.ndarray, str, None]:
    """Sample the zero-tension solution through a closed observation horizon.

    The supplied signed speed must approach the boundary. With no torque,
    both angular rates and the tangent direction are constant. Interpolate
    between physical endpoints so a rounded arrival cannot move the boundary.
    """
    start, horizon = interval
    speed, boundary = motion
    length = float(state[0])
    if speed == 0 or (boundary - length) * speed < 0:
        raise ValueError("neutral motion must approach its boundary")
    arrival = start + (boundary - length) / speed
    end = min(arrival, horizon)
    reason = "turnaround" if speed > 0 else "hand_clearance"
    if arrival > horizon:
        boundary = length + speed * (end - start)
        reason = "horizon"
    states = np.tile(state, (samples, 1))
    states[:, 0] = np.linspace(length, boundary, samples)
    return np.linspace(start, end, samples), states, reason, None


def _ev(
    fn: Callable[[float, np.ndarray], float],
    direction: float,
    guard: tuple[float, float] | None = None,
) -> Callable[..., float]:
    def _wrapped(t: float, u: np.ndarray) -> float:
        return guard[1] if guard is not None and t == guard[0] else fn(t, u)

    _wrapped.terminal, _wrapped.direction = True, direction  # type: ignore[attr-defined]
    return _wrapped


def branch_events(
    guard: float | None,
    lower: float | None,
    tension_scale: float,
    slack_threshold: float,
) -> list[Callable[..., float]]:
    """Return terminal events in extension, slack, optional clearance order.

    At every nonstationary zero of the payout speed, its derivative is
    positive. A departing branch cannot return to clearance before the jump.
    """
    start = (guard, -_START_GUARD) if guard is not None else None
    events = [
        _ev(lambda _t, u: float(u[0] - 1.0), 1.0, start),
        _ev(
            lambda _t, u: float(tension_scale * u[0] * u[2] ** 2 + slack_threshold),
            -1.0,
        ),
    ]
    if lower is not None:
        events.append(_ev(lambda _t, u: float(u[0] - lower), -1.0))
    return events


def resolve_event(times: list[np.ndarray]) -> str:
    """Classify the first terminal root in the order returned by branch_events."""
    extension, slack, *clearance = times
    if slack.size:
        return "slack"
    if extension.size:
        return "turnaround"
    if clearance and clearance[0].size:
        return "hand_clearance"
    return "horizon"


def impact_components(
    geometry: tuple[float, float], rates: tuple[float, float], side: int
) -> tuple[float, float]:
    """Return signed radial and tangential speeds in m/s at full extension.

    For length L > 2a and wrap side ±1, the tangent-frame components
    of r and v are (L, side·a) and (-side·a·ω, L θ'). Project before rotating
    so nearly equal rates do not lose their difference. A common binary
    scale keeps the projection independent of the magnitude of L.
    """
    length, radius = geometry
    rate, spin = rates
    if isinstance(side, bool) or side not in (-1, 1):
        raise ValueError("impact requires wrap side ±1")
    if not 0 < CLEAR_RADII * radius < length < math.inf:
        raise ValueError("impact requires L > 2a > 0")
    if not (math.isfinite(rate) and math.isfinite(spin)):
        raise ValueError("impact rates must be finite")
    scaled_length, exponent = math.frexp(length)
    scaled_radius = math.ldexp(radius, -exponent)
    distance = math.hypot(scaled_length, scaled_radius)
    radial = side * radius * (rate - spin) * scaled_length
    tangent = scaled_length * (length * rate) + scaled_radius * (radius * spin)
    components = radial / distance, tangent / distance
    if not all(map(math.isfinite, components)):
        raise ValueError("impact velocity outside the representable range")
    return components

"""Directional event functions for the two smooth axle-winding branches."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

_START_GUARD = 1e-15


def neutral_stop(
    interval: tuple[float, float], length: float, boundary: float, speed: float
) -> tuple[float, str]:
    """Locate the constant-speed event in a closed SI time interval.

    With zero tangent rate, tension and both angular accelerations vanish.
    The initial spin survives the central impulse, so no unit conversion
    or numerical root search is necessary to decide which event comes first.
    """
    start, horizon = interval
    if speed == 0 or (boundary - length) * speed < 0:
        raise ValueError("neutral motion must approach its boundary")
    arrival = start + (boundary - length) / speed
    if arrival > horizon:
        return horizon, "horizon"
    return arrival, "turnaround" if speed > 0 else "hand_clearance"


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

"""Events and diagnostics for the two smooth axle-winding branches."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

CLEAR_RADII = 2.0
# Per branch, independent of adaptive solver steps. Mirrored in yoyo_lab.js.
MAX_SAMPLES = 100_000
_START_GUARD = 1e-15
_SCAN_INTERVALS = 256


class YoyoLabError(ValueError):
    """An input or event violates a physical precondition."""


def _require_numbers(context: str, *values: float) -> tuple[float, ...]:
    message = f"{context} requires finite real numbers"
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, int | float)
        for value in values
    ):
        raise YoyoLabError(message)
    try:
        numbers = tuple(map(float, values))
    except OverflowError as exc:
        raise YoyoLabError(message) from exc
    if not all(map(math.isfinite, numbers)):
        raise YoyoLabError(message)
    return tuple(value or 0.0 for value in numbers)


def validate_samples(samples: int) -> None:
    """Require two endpoints and a bounded per-branch output allocation."""
    if (
        isinstance(samples, bool)
        or not isinstance(samples, int)
        or not 2 <= samples <= MAX_SAMPLES
    ):
        raise YoyoLabError(
            f"samples_per_segment must be an integer in [2, {MAX_SAMPLES}]"
        )


def solver_span(
    start_s: float, horizon_s: float, scale_s: float
) -> tuple[float, float]:
    """Convert an ordered SI interval without losing a positive duration.

    Raises:
        YoyoLabError: The scaled interval is nonfinite, reversed or collapsed.
    """
    first, last, scale = _require_numbers("solver span", start_s, horizon_s, scale_s)
    if not (0 <= start_s <= horizon_s and scale_s > 0):
        raise YoyoLabError("solver span requires valid times and a positive scale")
    start, end = first / scale, last / scale
    # The browser advances in relative time. Both representations must resolve.
    if (first > 0 and start == 0) or not math.isfinite(end):
        raise YoyoLabError("solver span cannot represent an endpoint")
    if start_s < horizon_s and (start == end or (last - first) / scale == 0):
        raise YoyoLabError("solver span cannot represent the observation interval")
    return start or 0.0, end or 0.0


def _time_grid(first: float, last: float, samples: int) -> np.ndarray:
    # A rounded subnormal step times (samples - 2) can exceed the final knot.
    # Form fractions before scaling, as in the browser's uniformGrid.
    validate_samples(samples)
    fractions = np.arange(samples, dtype=float) / (samples - 1)
    with np.errstate(under="ignore"):
        grid = np.minimum(last, first + (last - first) * fractions)
    grid[-1] = last
    return grid


def branch_clock(
    interval: tuple[float, float],
    time_scale: float,
    samples: int,
    stop_s: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample from a start in seconds to the nondimensional solver stop.

    A horizon or confirmed slack time is already known in seconds. Preserve
    that physical endpoint exactly instead of scaling it twice.
    """
    if not isinstance(interval, Sequence) or isinstance(
        interval, (str, bytes, bytearray)
    ):
        raise YoyoLabError("branch clock requires a pair of endpoints")
    try:
        start, end = interval
    except (TypeError, ValueError) as exc:
        raise YoyoLabError("branch clock requires a pair of endpoints") from exc
    start_s, solver_end, scale = _require_numbers(
        "branch clock", start, end, time_scale
    )
    first, _ = solver_span(start_s, start_s, scale)
    if solver_end < first:
        raise YoyoLabError("branch clock ends before the initial solver knot")
    if stop_s is None:
        solver = _time_grid(first, solver_end, samples)
        with np.errstate(over="ignore", under="ignore"):
            physical = np.maximum(start_s, solver * scale)
        if not math.isfinite(physical[-1]):
            raise YoyoLabError("branch clock endpoint outside the representable range")
        physical[0] = start_s
    else:
        (stop,) = _require_numbers("branch clock", stop_s)
        if stop < start_s or not math.isfinite(stop / scale):
            raise YoyoLabError("branch clock requires a representable, ordered stop")
        physical = _time_grid(start_s, stop, samples)
        # The SI endpoint can round past the last knot when scaled a second time.
        with np.errstate(under="ignore"):
            solver = np.clip(physical / scale, first, solver_end)
    return physical + 0.0, solver + 0.0


def dense_samples(
    state_at: Callable[[np.ndarray], np.ndarray],
    interval: tuple[float, float],
    clock: tuple[float, float, float | None],
    samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve the physical endpoint before sampling a solved branch.

    Args:
        state_at: Dense solution on the closed solver interval.
        interval: Initial SI time and final solver knot.
        clock: Seconds per solver unit, SI horizon and optional slack onset.
        samples: Bounded output count including both endpoints.
    """
    start, end = interval
    scale, horizon, slack = clock
    stop = slack
    if stop is None:
        with np.errstate(under="ignore"):
            stop = min(horizon, max(start, end * scale))
            if end == horizon / scale or stop / scale >= horizon / scale:
                stop = horizon
    times, knots = branch_clock(interval, scale, samples, stop)
    if slack is None:
        # The round trip through SI can undershoot a terminal root by one ULP.
        knots[-1] = end or 0.0
    states = state_at(knots).T
    if not np.all(np.isfinite(states)):
        raise YoyoLabError("nonfinite dense state")
    return times, states


def bounded_probe(
    state_at: Callable[[float], np.ndarray], interval: tuple[float, float]
) -> Callable[[float], np.ndarray]:
    """Restrict finite slack probes to the closed solver interval."""
    first, end = interval

    def probe(time: float) -> np.ndarray:
        if not math.isfinite(time):
            raise YoyoLabError("slack probe time must be finite")
        return state_at(min(end, max(first, time)))

    return probe


def dense_tension(
    state_at: Callable[[float], np.ndarray], time_scale: float, tension_scale: float
) -> Callable[[float], float]:
    """Evaluate tension in newtons using one dense state per physical time."""

    def tension(time_s: float) -> float:
        state = state_at(time_s / time_scale)
        return float(tension_scale * state[0] * state[2] ** 2)

    return tension


def _compression_bracket(
    interval: tuple[float, float], tension: Callable[[float], float], eps: float
) -> tuple[float | None, float] | None:
    """Find the last nonnegative sample and first negative one before confirmation.

    Args:
        interval: Closed, ordered time interval in seconds.
        tension: Validated signed tension in newtons.
        eps: Nonnegative compression threshold in newtons.

    Returns:
        None without observed strict compression, equal times for immediate
        slack, or a bracket with a missing left endpoint if no zero is known.
    """
    start, end = interval
    previous = -math.inf
    left = None
    right = start
    for index in range(_SCAN_INTERVALS + 1):
        fraction = index / _SCAN_INTERVALS
        # Interpolate from the start for close clocks. Across zero the span
        # itself can overflow, so scale each endpoint before addition.
        if index == _SCAN_INTERVALS:
            time_s = end
        elif start < 0 < end:
            time_s = (1 - fraction) * start + fraction * end
        else:
            time_s = min(end, start + fraction * (end - start))
        if time_s <= previous:
            continue
        previous = time_s
        force = tension(time_s)
        if force >= 0:
            left = right = time_s
        elif right == left:
            right = time_s
        if force < -eps:
            return (start, start) if index == 0 else (left, right)
        if time_s == end:
            break
    return None


def slack_boundary(
    interval: tuple[float, float],
    tension: Callable[[float], float],
    eps: float,
    tolerance: float,
) -> float | None:
    """Refine the last nonnegative-to-negative crossing before strict compression.

    The callback must return finite samples of a continuous signal. A finite
    scan cannot exclude unsampled dips. Bisection keeps zero on the left so
    a neutral plateau ends at its right boundary.
    """
    bracket = _compression_bracket(interval, tension, eps)
    if bracket is None:
        return None
    lo, hi = bracket
    if lo is None:
        raise YoyoLabError("compression has no preceding zero-tension bracket")
    # A midpoint can already be in compression. Take another bisection
    # for the same error bound, then retain the last verified taut sample.
    while hi - lo > 0.5 * tolerance:
        mid = 0.5 * lo + 0.5 * hi
        if not lo < mid < hi:
            if hi - lo <= tolerance:
                break
            raise YoyoLabError("time resolution cannot resolve slack onset")
        lo, hi = (mid, hi) if tension(mid) >= 0 else (lo, mid)
    return lo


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


def angular_momentum(
    states: np.ndarray, radius: float, reduced_mass: float, inertia: float
) -> np.ndarray:
    """Return finite COM angular momentum for the sampled axle states.

    Use the validated SI parameters and rows (length, angle, rate, spin).
    In the tangent frame r=(l, s*a), v=(-s*a*omega, l*rate). Rotating first
    can destroy exact spin/orbit cancellation.

    Raises:
        YoyoLabError: A sample cannot be represented as a finite momentum.
    """
    length, _, rate, spin = states.T
    with np.errstate(over="ignore", invalid="ignore"):
        orbital = length * (length * rate) + radius * (radius * spin)
        momentum: np.ndarray = reduced_mass * orbital + inertia * spin
    if not np.isfinite(momentum).all():
        raise YoyoLabError("angular momentum outside the representable range")
    return momentum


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
    _require_numbers("impact", length, radius, rate, spin)
    if isinstance(side, (bool, np.bool_)) or side not in (-1, 1):
        raise ValueError("impact requires wrap side ±1")
    if not 0 < CLEAR_RADII * radius < length:
        raise ValueError("impact requires L > 2a > 0")
    scaled_length, exponent = math.frexp(length)
    scaled_radius = math.ldexp(radius, -exponent)
    distance = math.hypot(scaled_length, scaled_radius)
    radial = side * radius * (rate - spin) * scaled_length
    tangent = scaled_length * (length * rate) + scaled_radius * (radius * spin)
    components = radial / distance, tangent / distance
    if not all(map(math.isfinite, components)):
        raise ValueError("impact velocity outside the representable range")
    return components

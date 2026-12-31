"""Events and diagnostics for the two smooth axle-winding branches."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction

import numpy as np

CLEAR_RADII = 2.0
MAX_SAMPLES = 1_000_000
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
    return tuple(0.0 if number == 0.0 else number for number in numbers)


def _require_samples(context: str, samples: int) -> int:
    if (
        isinstance(samples, (bool, np.bool_))
        or not isinstance(samples, int)
        or not (2 <= samples <= MAX_SAMPLES)
    ):
        raise YoyoLabError(
            f"{context} requires an integer sample count in [2, {MAX_SAMPLES}]"
        )
    return samples


def _canonical_nonnegative(values: np.ndarray) -> np.ndarray:
    clamped = np.maximum(values, 0.0)
    return np.where(clamped == 0.0, 0.0, clamped)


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
    _require_samples("time grid", samples)
    # A rounded subnormal step times (samples - 2) can exceed the final knot.
    # Form fractions before scaling, as in the browser's uniformGrid.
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
    _require_samples("branch clock", samples)
    if (
        isinstance(interval, (str, bytes, bytearray))
        or not isinstance(interval, Sequence)
        or len(interval) != 2
    ):
        raise YoyoLabError("branch clock requires a 2-element interval")
    start_s, solver_end, scale = _require_numbers("branch clock", *interval, time_scale)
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
    return _canonical_nonnegative(physical), _canonical_nonnegative(solver)


def dense_tension(
    state_at: Callable[[float], np.ndarray], time_scale: float, tension_scale: float
) -> Callable[[float], float]:
    """Evaluate scaled tension using one dense state per physical time."""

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
    motion: tuple[Fraction, float, float],
    samples: int,
) -> tuple[np.ndarray, np.ndarray, str, None]:
    """Sample the zero-tension solution through a closed observation horizon.

    The supplied signed speed must approach the boundary. With no torque,
    both angular rates and the tangent direction are constant. Interpolate
    between physical endpoints so a rounded arrival cannot move the boundary.
    """
    start, horizon = interval
    speed, boundary, launch = motion
    length = float(state[0])
    gap = Fraction(boundary) - Fraction(length)
    if speed == 0 or gap * speed < 0 or length < launch:
        raise YoyoLabError("neutral motion must approach its boundary")
    # Measure both events from launch. Rewind includes the payout distance,
    # not the elapsed time rounded at the tangent switch.
    distance = Fraction(length) - Fraction(launch) + abs(gap)
    arrival = distance / abs(speed)
    if arrival <= Fraction(horizon):
        end = float(arrival)
        if end < arrival:
            end = math.nextafter(end, math.inf)
        reason = "turnaround" if speed > 0 else "hand_clearance"
    else:
        end, reason = horizon, "horizon"
        remaining = speed * (arrival - Fraction(end))
        boundary = length if start == end else float(Fraction(boundary) - remaining)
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
    tension_scale: float,
    slack_threshold: float,
    analytic_extension: bool,
) -> list[Callable[..., float]]:
    """Ignore rounded length crossings when the exact quadratic limits the span."""
    start = (guard, -_START_GUARD) if guard is not None else None
    slack = _ev(
        lambda _t, u: float(tension_scale * u[0] * u[2] ** 2 + slack_threshold), -1.0
    )
    if analytic_extension:
        return [slack]
    return [_ev(lambda _t, u: float(u[0] - 1.0), 1.0, start), slack]


def resolve_event(times: list[np.ndarray]) -> str:
    """Classify the first terminal root in the order returned by branch_events."""
    if times[-1].size:
        return "slack"
    if len(times) == 2 and times[0].size:
        return "turnaround"
    return "horizon"


def scaled_inertia(inertia: float, total: float, radius: float) -> float:
    """Return positive I/(M a²) from validated inputs, or reject unresolved scales."""
    try:
        ratio = float(Fraction(inertia) / (Fraction(total) * Fraction(radius) ** 2))
    except OverflowError as exc:
        raise YoyoLabError("scaled inertia outside the representable range") from exc
    if ratio == 0:
        raise YoyoLabError("scaled inertia outside the representable range")
    return ratio


def _limit_tension(
    length: np.ndarray, rate: np.ndarray, axle: tuple[float, float, float]
) -> np.ndarray:
    """Round once where an intermediate rounding can change acceptance."""
    radius, reduced_mass, inertia = map(Fraction, axle)
    compliance = 1 / reduced_mass + radius**2 / inertia

    def exact_load(span: float, speed: float) -> float:
        try:
            return float(Fraction(span) * Fraction(speed) ** 2 / compliance)
        except OverflowError as exc:
            raise YoyoLabError("tension outside the representable range") from exc

    result: np.ndarray = np.vectorize(exact_load, otypes=[float])(length, rate)
    return result


def taut_tension(
    states: np.ndarray, radius: float, reduced_mass: float, inertia: float
) -> np.ndarray:
    """Return finite SI tension for positive lengths and validated axle data.

    Scale I and mu*a² to a common exponent before adding. Carry the scale
    separately through l*rate²*mu*I/(I + mu*a²) so only the final force
    needs to fit, even for subnormal effective masses.

    Raises:
        YoyoLabError: A nonzero rate cannot produce a finite positive load.
    """
    length, _, rate, _ = states.T
    mass, mass_exp = math.frexp(reduced_mass)
    arm, arm_exp = math.frexp(radius)
    moment, moment_exp = math.frexp(inertia)
    load_exp = mass_exp + 2 * arm_exp
    common = max(moment_exp, load_exp)
    denominator = math.ldexp(moment, moment_exp - common) + math.ldexp(
        mass * arm * arm, load_exp - common
    )
    span, span_exp = np.frexp(length)
    speed, speed_exp = np.frexp(rate)
    fraction = span * speed * speed * (mass * moment / denominator)
    power = span_exp + 2 * speed_exp + mass_exp + moment_exp - common
    with np.errstate(over="ignore", under="ignore"):
        force: np.ndarray = np.ldexp(fraction, power)
    # Above 75% of max, the spacing is fixed through the overflow midpoint.
    limits = np.finfo(float)
    boundary = (rate != 0) & ((force <= limits.tiny) | (force >= 0.75 * limits.max))
    if np.any(boundary):
        axle = (radius, reduced_mass, inertia)
        force[boundary] = _limit_tension(length[boundary], rate[boundary], axle)
    if not np.isfinite(force).all() or np.any((rate != 0) & (force <= 0)):
        raise YoyoLabError("tension outside the representable range")
    return force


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

"""Impact event-section oracle for the Plane Tilts Lab (#6383).

The web lab's impact outcome map (``impactMapJacobians.ts``) turns a fixed-time
outcome Jacobian ``J_fixed`` into the event-section one ``J = J_fixed Pi``. The
event is ``g(x) = 0`` with gradient ``grad_g`` and the state flows as ``f``::

    r  = -grad_g / (grad_g . f)       event-time shift row, dt* = r . dx
    Pi = I + f r^T                    projection onto the event section
    c  = |grad_g . f| / (|grad_g| |f|)  transversality, in [0, 1]

``Pi f = f + f (r . f) = 0``, so ``J f = 0``: sliding along the flow changes no
event outcome. This module is the independent pure-Python statement of those
closed forms, checked against the golden fixture the TypeScript port is pinned to.

Every guard is an explicit ``if ...: raise`` so ``python -O`` keeps them. The module
is pure: no I/O, RNG or clocks.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DENOMINATOR_EPSILON",
    "GRAZING_TRANSVERSALITY",
    "EventSectionError",
    "event_projection",
    "event_time_shift_row",
    "section_jacobian",
    "transversality",
    "transversality_reliability",
    "verify_section_jacobian",
]

#: below this transversality the event-time shift is not linear (matches the web lab)
GRAZING_TRANSVERSALITY = 0.1
#: relative floor under which ``grad_g . f`` is treated as zero (matches the web lab)
DENOMINATOR_EPSILON = 1e-12
#: scale floor so the relative test stays meaningful for tiny gradients and flows
DENOMINATOR_SCALE_FLOOR = 1.0
# Half the binary64 exponent range leaves room for both products and quotients.
_RATE_DIVISOR = 2.0**512
# 52 subnormal bits plus at most 40 bits gained at the transversality limit.
_PROJECTION_BOOST = 2.0**128

_RELIABLE = "LINEAR_OK"
_UNRELIABLE = "UNRELIABLE_LINEAR_ESTIMATE"


class EventSectionError(ValueError):
    """A precondition failed; ``code`` names the violated contract."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _real_array(
    value: Any, name: str, *, allow_nan: bool = False
) -> NDArray[np.float64]:
    """Return a float64 copy of a real, non-bool array; reject inf/NaN."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise EventSectionError("type", f"{name} is not array-like") from exc
    if raw.dtype.kind not in "iuf":
        raise EventSectionError(
            "type", f"{name} must hold real numbers, not {raw.dtype}"
        )
    out = np.array(raw, dtype=np.float64, copy=True)
    bad = np.isinf(out) if allow_nan else ~np.isfinite(out)
    if bad.any():
        raise EventSectionError("not_finite", f"{name} has non-finite entries")
    return out


def _vector_pair(
    grad_g: Any, flow: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate a nonzero gradient and flow of the same 1-D, nonempty length."""
    gradient = _real_array(grad_g, "grad_g")
    direction = _real_array(flow, "flow")
    for name, vector in (("grad_g", gradient), ("flow", direction)):
        if vector.ndim != 1 or vector.size == 0:
            raise EventSectionError("shape", f"{name} must be a nonempty 1-D vector")
    if gradient.shape != direction.shape:
        raise EventSectionError("shape", "grad_g and flow must have the same length")
    for name, vector in (("grad_g", gradient), ("flow", direction)):
        if not np.max(np.abs(vector)) > 0.0:
            raise EventSectionError("zero_vector", f"{name} must be nonzero")
    return gradient, direction


def _unit_and_scale(vector: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Return ``vector / s`` (largest entry magnitude 1) and ``s``.

    Dividing by the largest entry first keeps every later dot product and norm in
    range, so a large finite vector cannot overflow and a tiny nonzero one cannot
    underflow to zero. ``vector`` must already be validated nonzero.
    """
    scale = float(np.max(np.abs(vector)))
    return vector / scale, scale


class _Section(NamedTuple):
    """Validated section with the original gradient for dimensional shifts."""

    gradient: NDArray[np.float64]
    direction: NDArray[np.float64]
    normal: NDArray[np.float64]
    velocity: NDArray[np.float64]
    gradient_scale: float
    flow_scale: float
    dot: float


def _scaled_section(grad_g: Any, flow: Any) -> _Section:
    """Return scaled factors or raise when not transversal.

    With ``g = sg g_hat`` and ``f = sf f_hat`` the absolute test
    ``|g . f| <= eps max(|g||f|, floor)`` is evaluated as
    ``|g_hat . f_hat| <= eps max(|g_hat||f_hat|, floor / (sg sf))``, which equals
    the unscaled test but never forms ``sg sf`` (it may overflow).
    """
    gradient, direction = _vector_pair(grad_g, flow)
    g_hat, g_scale = _unit_and_scale(gradient)
    f_hat, f_scale = _unit_and_scale(direction)
    dot = float(g_hat @ f_hat)
    magnitude = float(np.linalg.norm(g_hat) * np.linalg.norm(f_hat))
    # Inverting a subnormal gradient first can overflow even for a resolved
    # crossing. Divide by the larger scale first, as in the web impact map.
    larger, smaller = max(g_scale, f_scale), min(g_scale, f_scale)
    floor = DENOMINATOR_SCALE_FLOOR / larger / smaller
    if abs(dot) <= DENOMINATOR_EPSILON * max(magnitude, floor):
        raise EventSectionError(
            "not_transversal",
            "event is not transversal to the flow (g_x f = 0); event time undefined",
        )
    return _Section(gradient, direction, g_hat, f_hat, g_scale, f_scale, dot)


def _dimensional_shift(section: _Section) -> NDArray[np.float64]:
    """Restore the denominator before division if normalization lost precision."""
    scaled = -section.normal / section.dot
    tiny = np.finfo(np.float64).tiny
    weak = (np.abs(section.normal) < tiny) | (np.abs(scaled) < tiny)
    if np.any(weak & (section.gradient != 0)):
        gradient = section.gradient
        rate = section.gradient_scale * section.flow_scale * section.dot
        if not math.isfinite(rate):
            # Reduce both operands exactly before a single subnormal rounding.
            gradient = gradient / _RATE_DIVISOR
            rate = (
                section.gradient_scale
                / _RATE_DIVISOR
                * section.flow_scale
                * section.dot
            )
        if math.isfinite(rate):
            return np.asarray(-gradient / rate, dtype=np.float64)
        # Beyond that range even the largest weak component rounds to zero.
    return np.asarray(scaled / section.flow_scale, dtype=np.float64)


def event_time_shift_row(grad_g: Any, flow: Any) -> NDArray[np.float64]:
    """Return ``r`` with ``dt* = r . dx``: the event-time shift per state change."""
    # A valid projection need not have a representable dimensional time shift.
    with np.errstate(under="ignore", over="ignore"):
        shift = _dimensional_shift(_scaled_section(grad_g, flow))
    if not np.isfinite(shift).all():
        raise EventSectionError("not_finite", "event time shift overflowed")
    return shift


def _projection_axis(
    original: NDArray[np.float64], unit: NDArray[np.float64], scale: float
) -> tuple[NDArray[np.float64], float]:
    """Reserve exponent range for a weak component before forming the outer product."""
    if np.any((original != 0) & (np.abs(unit) < np.finfo(np.float64).tiny)):
        # A nonzero component this small relative to scale implies scale > 2^-52.
        return original / (scale / _PROJECTION_BOOST), _PROJECTION_BOOST
    return unit, 1.0


def event_projection(grad_g: Any, flow: Any) -> NDArray[np.float64]:
    """Return ``Pi = I + f r^T``, the projection of a perturbation onto the section."""
    with np.errstate(under="ignore"):
        section = _scaled_section(grad_g, flow)
        normal, boost_g = _projection_axis(
            section.gradient, section.normal, section.gradient_scale
        )
        velocity, boost_f = _projection_axis(
            section.direction, section.velocity, section.flow_scale
        )
        correction = np.outer(velocity, -normal / section.dot) / (boost_g * boost_f)
        return np.asarray(np.eye(velocity.size) + correction, dtype=np.float64)


def transversality(grad_g: Any, flow: Any) -> float:
    """Return ``|grad_g . f| / (|grad_g| |f|)``; 1 is a head-on crossing."""
    gradient, direction = _vector_pair(grad_g, flow)
    # A negligible coordinate may underflow even when the crossing is resolved.
    with np.errstate(under="ignore"):
        g_hat, _ = _unit_and_scale(gradient)
        f_hat, _ = _unit_and_scale(direction)
        ratio = abs(float(g_hat @ f_hat)) / (
            float(np.linalg.norm(g_hat)) * float(np.linalg.norm(f_hat))
        )
    return min(ratio, 1.0)


def transversality_reliability(value: Any) -> str:
    """Classify a transversality: ``LINEAR_OK`` or ``UNRELIABLE_LINEAR_ESTIMATE``."""
    if isinstance(value, bool) or type(value) is np.bool_:
        raise EventSectionError("type", "transversality must be a real number")
    if not isinstance(value, (int, float)) and not isinstance(
        value, (np.integer, np.floating)
    ):
        raise EventSectionError("type", "transversality must be a real number")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise EventSectionError("range", f"transversality {number!r} is outside [0, 1]")
    return _UNRELIABLE if number < GRAZING_TRANSVERSALITY else _RELIABLE


def section_jacobian(fixed_time: Any, grad_g: Any, flow: Any) -> NDArray[np.float64]:
    """Return ``J = J_fixed Pi``; unavailable (all-NaN) outcome rows stay NaN."""
    fixed = _real_array(fixed_time, "fixed_time", allow_nan=True)
    gradient, direction = _vector_pair(grad_g, flow)
    if fixed.ndim != 2 or fixed.shape[1] != direction.size:
        raise EventSectionError(
            "shape", f"fixed_time must be (n_outcomes, {direction.size})"
        )
    nan_count = np.isnan(fixed).sum(axis=1)
    if np.any((nan_count > 0) & (nan_count < fixed.shape[1])):
        raise EventSectionError(
            "partial_nan", "an outcome row must be all NaN or all finite"
        )
    projection = event_projection(gradient, direction)
    # Overflow and invalid intermediate sums both fail the finite-row check.
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(fixed @ projection, dtype=np.float64)
    finite_rows = nan_count == 0
    if np.any(~np.isfinite(result[finite_rows])):
        raise EventSectionError(
            "not_finite", "section Jacobian overflowed to a non-finite value"
        )
    return result


def _checked_rel_tol(value: Any) -> float:
    """Return a relative tolerance in ``(0, 1]``; reject bool/non-finite/other."""
    if isinstance(value, bool) or type(value) is np.bool_:
        raise EventSectionError("type", "rel_tol must be a real number")
    if not isinstance(value, (int, float)) and not isinstance(
        value, (np.integer, np.floating)
    ):
        raise EventSectionError("type", "rel_tol must be a real number")
    try:
        tol = float(value)
    except OverflowError as exc:
        raise EventSectionError(
            "range", "rel_tol must be finite and in (0, 1]"
        ) from exc
    if not math.isfinite(tol) or not 0.0 < tol <= 1.0:
        raise EventSectionError("range", "rel_tol must be finite and in (0, 1]")
    return tol


def verify_section_jacobian(
    candidate: Any, fixed_time: Any, grad_g: Any, flow: Any, *, rel_tol: float = 1e-9
) -> None:
    """Fail closed unless ``candidate`` matches the recomputed ``J_fixed Pi``.

    All-NaN outcome rows must stay all-NaN; finite rows are compared with a
    relative tolerance scaled by ``max(1, |expected|)`` per entry.

    Raises:
        EventSectionError: ``type``/``shape``/``range``/``not_finite`` on bad
            inputs, or ``mismatch`` when a forged entry or NaN pattern differs.
    """
    tol = _checked_rel_tol(rel_tol)
    want = section_jacobian(fixed_time, grad_g, flow)
    got = _real_array(candidate, "candidate", allow_nan=True)
    if got.shape != want.shape:
        raise EventSectionError("shape", "candidate shape differs from recomputed J")
    want_nan = np.isnan(want)
    if not np.array_equal(np.isnan(got), want_nan):
        raise EventSectionError("mismatch", "candidate NaN pattern was forged")
    if np.any(~np.isfinite(want[~want_nan])):
        raise EventSectionError("not_finite", "recomputed J has non-finite entries")
    limit = tol * np.maximum(1.0, np.abs(want))
    # An overflowing finite-row difference is necessarily a mismatch.
    with np.errstate(over="ignore"):
        gap = np.abs(got - want)
    if np.any(gap > limit):
        raise EventSectionError("mismatch", "candidate disagrees with recomputed J")

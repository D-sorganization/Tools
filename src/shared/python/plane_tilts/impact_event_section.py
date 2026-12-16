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
from typing import Any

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
]

#: below this transversality the event-time shift is not linear (matches the web lab)
GRAZING_TRANSVERSALITY = 0.1
#: relative floor under which ``grad_g . f`` is treated as zero (matches the web lab)
DENOMINATOR_EPSILON = 1e-12
#: scale floor so the relative test stays meaningful for tiny gradients and flows
DENOMINATOR_SCALE_FLOOR = 1.0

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
        if not np.linalg.norm(vector) > 0.0:
            raise EventSectionError("zero_vector", f"{name} must be nonzero")
    return gradient, direction


def _denominator(
    gradient: NDArray[np.float64], direction: NDArray[np.float64]
) -> float:
    """Return ``grad_g . f`` or raise when the event is not transversal to the flow."""
    value = float(gradient @ direction)
    magnitude = float(np.linalg.norm(gradient) * np.linalg.norm(direction))
    if abs(value) <= DENOMINATOR_EPSILON * max(magnitude, DENOMINATOR_SCALE_FLOOR):
        raise EventSectionError(
            "not_transversal",
            "event is not transversal to the flow (g_x f = 0); event time undefined",
        )
    return value


def event_time_shift_row(grad_g: Any, flow: Any) -> NDArray[np.float64]:
    """Return ``r`` with ``dt* = r . dx``: the event-time shift per state change."""
    gradient, direction = _vector_pair(grad_g, flow)
    return np.asarray(-gradient / _denominator(gradient, direction), dtype=np.float64)


def event_projection(grad_g: Any, flow: Any) -> NDArray[np.float64]:
    """Return ``Pi = I + f r^T``, the projection of a perturbation onto the section."""
    gradient, direction = _vector_pair(grad_g, flow)
    row = -gradient / _denominator(gradient, direction)
    return np.asarray(
        np.eye(direction.size) + np.outer(direction, row), dtype=np.float64
    )


def transversality(grad_g: Any, flow: Any) -> float:
    """Return ``|grad_g . f| / (|grad_g| |f|)``; 1 is a head-on crossing."""
    gradient, direction = _vector_pair(grad_g, flow)
    ratio = abs(float(gradient @ direction)) / (
        float(np.linalg.norm(gradient)) * float(np.linalg.norm(direction))
    )
    return min(ratio, 1.0)


def transversality_reliability(value: Any) -> str:
    """Classify a transversality: ``LINEAR_OK`` or ``UNRELIABLE_LINEAR_ESTIMATE``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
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
    return np.asarray(fixed @ projection, dtype=np.float64)

"""Fail-closed input coercion for screw-motion analysis (#6391).

Split from ``screw_analysis`` so that module stays within the 500-line
file-size budget.  ``screw_analysis`` re-exports these names, so existing
imports from it keep working.
"""

from __future__ import annotations

import math

import numpy as np

from rate_of_closure._contracts import PostconditionError, PreconditionError

__all__ = ["ensure", "require"]


def require(condition: bool, message: str, value: object = None) -> None:
    """Raise :class:`PreconditionError` when ``condition`` is false.

    Unlike the shared contract shim this is an explicit raise, so the input
    contracts of this module still hold under ``python -O``.
    """
    if not condition:
        raise PreconditionError(message, value)


def ensure(condition: bool, message: str, value: object = None) -> None:
    """Raise :class:`PostconditionError` when ``condition`` is false."""
    if not condition:
        raise PostconditionError(message, value)


#: Scalar/container types that must never be coerced to real numbers.
_FORBIDDEN_TYPES: tuple[type[object], ...] = (
    bool,
    np.bool_,
    complex,
    np.complexfloating,
    str,
    bytes,
    bytearray,
    memoryview,
)


def _is_forbidden(item: object) -> bool:
    """Return whether ``item`` is a type that must not coerce to a float."""
    return isinstance(item, _FORBIDDEN_TYPES)


def _as_float_array(value: object, name: str) -> np.ndarray:
    """Return ``value`` as a float array, refusing coerced wrong-type input.

    Bools, complex numbers, strings and object arrays are rejected rather
    than silently converted (``True`` would become ``1.0`` and ``"1.0"``
    would parse), and int-to-float overflow becomes a precondition error
    instead of leaking ``OverflowError``.
    """
    require(
        not isinstance(value, (str, bytes, bytearray, memoryview)),
        f"{name} must be a real numeric array",
        type(value).__name__,
    )
    if isinstance(value, (list, tuple)):
        ancestors: set[int] = set()
        stack: list[tuple[object, bool]] = [(value, False)]
        while stack:
            item, exiting = stack.pop()
            if exiting:
                ancestors.discard(id(item))
                continue
            if isinstance(item, (list, tuple)):
                require(
                    id(item) not in ancestors,
                    f"{name} must not contain a cyclic container",
                    type(item).__name__,
                )
                ancestors.add(id(item))
                stack.append((item, True))
                stack.extend((child, False) for child in reversed(item))
            else:
                require(
                    not _is_forbidden(item),
                    f"{name} must not contain bool, complex or string values",
                    type(item).__name__,
                )
    try:
        probe = np.asarray(value, dtype=object)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PreconditionError(f"{name} must be a real numeric array") from exc
    require(
        not any(_is_forbidden(item) for item in probe.ravel()),
        f"{name} must not contain bool, complex or string values",
        probe.dtype,
    )
    try:
        raw = np.asarray(value)
        array = raw.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PreconditionError(f"{name} must be a real numeric array") from exc
    require(
        raw.dtype.kind in "fiu",
        f"{name} must be a real numeric array",
        raw.dtype,
    )
    return np.asarray(array, dtype=float)


def _finite_real(value: object, name: str) -> float:
    """Return ``value`` as a finite-checked real scalar without coercion."""
    require(
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_)),
        f"{name} must be a real number",
        type(value).__name__,
    )
    try:
        number = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise PreconditionError(f"{name} must be a real number") from exc
    require(math.isfinite(number), f"{name} must be finite", value)
    return number


def _vector3(value: np.ndarray, name: str) -> np.ndarray:
    """Return a finite three-vector after enforcing the public contract."""
    vector = _as_float_array(value, name)
    require(vector.shape == (3,), f"{name} must have shape (3,)", vector.shape)
    require(bool(np.all(np.isfinite(vector))), f"{name} must be finite", vector)
    return vector


def _unit_direction(value: np.ndarray, name: str, epsilon: float) -> np.ndarray:
    """Normalize a finite direction without requiring its norm to fit float64."""
    direction = _vector3(value, name)
    # Scale down only. Small directions must still pass the original cutoff.
    divisor = max(1.0, float(np.max(np.abs(direction))))
    scaled = direction / divisor
    magnitude = math.hypot(*scaled)
    require(magnitude > epsilon, f"{name} must be nonzero", direction)
    unit: np.ndarray = scaled / magnitude
    return unit

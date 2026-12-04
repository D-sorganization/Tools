"""Finite-value and range checks shared by the body-parameter contracts.

Ordered comparisons accept NaN and infinity silently, so every measurement and
factor is screened for finiteness before its range is checked.
"""

from __future__ import annotations

from shared.python.contracts import PreconditionError


def finite_error(name: str, value: float) -> str | None:
    """Return an error for NaN or infinity, which ordered range checks accept."""
    is_finite = float("-inf") < value < float("inf")
    return None if is_finite else f"{name} must be finite"


def reject_non_finite(name: str, value: float) -> None:
    """Raise when a measurement or factor is not a finite number."""
    message = finite_error(name, value)
    if message is not None:
        raise PreconditionError(message, value)


def measurement_errors(
    name: str,
    value: float,
    bounds: tuple[float, float],
    range_message: str,
) -> list[str]:
    """Return positivity and range errors, or one non-finite error."""
    error = finite_error(name, value)
    if error is not None:
        return [error]
    errors: list[str] = []
    if value <= 0:
        errors.append(f"{name} must be positive")
    low, high = bounds
    if value < low or value > high:
        errors.append(range_message)
    return errors

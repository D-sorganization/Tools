# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Shared boundary-validation helpers for the falling-chain package."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]


def require_real_float(name: str, value: object) -> float:
    """Validate that ``value`` is a finite real scalar and not a ``bool``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def require_positive_real(name: str, value: object) -> float:
    """Validate that ``value`` is a strictly positive finite real scalar."""
    result = require_real_float(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def require_min_int(name: str, value: object, minimum: int) -> int:
    """Validate that ``value`` is an integer ``>= minimum`` and not a ``bool``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def as_finite_vector(
    name: str, values: object, expected_size: int | None
) -> FloatArray:
    """Convert ``values`` to a 1-D finite float64 array, rejecting booleans."""
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or (
        raw.dtype == object and any(isinstance(item, bool) for item in raw.flat)
    ):
        raise TypeError(f"{name} must not contain booleans")
    if isinstance(values, (list, tuple)) and any(
        isinstance(item, bool) for item in values
    ):
        raise TypeError(f"{name} must not contain booleans")
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if expected_size is not None and array.size != expected_size:
        raise ValueError(f"{name} must contain {expected_size} values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array

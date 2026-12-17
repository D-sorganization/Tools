"""Uniform-sampling guard for joint derivatives (Screw Axis Lab, #6391).

Python's ``numpy.gradient`` and the TypeScript secant agree only at uniformly
spaced interior samples (see ``docs/rate_of_closure/screw_axis_analysis.md``).
This guard lets a caller fail closed when it needs cross-kernel parity.  It
raises explicitly, so it still holds under ``python -O``.
"""

from __future__ import annotations

import math

import numpy as np

DEFAULT_UNIFORM_REL_TOL = 1e-6
"""Default allowed relative spacing deviation; pass ``rel_tol`` to override."""

MIN_SAMPLES = 3


def _reject_booleans(times_s: object) -> None:
    """Raise ``TypeError`` if any element is a bool (it would coerce to 0/1)."""
    raw = np.asarray(times_s)
    if raw.dtype.kind == "b":
        raise TypeError("times_s must not contain bool values")
    if any(
        isinstance(v, (bool, np.bool_)) for v in np.asarray(times_s, dtype=object).flat
    ):
        raise TypeError("times_s must not contain bool values")


def spacing_nonuniformity(times_s: np.ndarray) -> float:
    """Return ``(max dt - min dt) / mean dt`` for strictly increasing times."""
    _reject_booleans(times_s)
    try:
        times = np.asarray(times_s, dtype=float)
    except OverflowError as exc:
        raise ValueError("times_s must be finite") from exc
    if times.ndim != 1 or len(times) < MIN_SAMPLES:
        raise ValueError(f"times_s must be 1-D with >= {MIN_SAMPLES} samples")
    if not bool(np.all(np.isfinite(times))):
        raise ValueError("times_s must be finite")
    # Overflow is reported below as an explicit ValueError; do not leak a warning.
    with np.errstate(over="ignore"):
        steps = np.diff(times)
    if not bool(np.all(np.isfinite(steps))):
        raise ValueError("times_s steps overflow: spacing is not finite")
    if not bool(np.all(steps > 0.0)):
        raise ValueError("times_s must be strictly increasing")
    # Scale by the largest step so the mean cannot overflow for finite inputs.
    scaled = steps / steps.max()
    return float((1.0 - scaled.min()) / scaled.mean())


def require_uniform_sampling(
    times_s: np.ndarray, rel_tol: float = DEFAULT_UNIFORM_REL_TOL
) -> None:
    """Raise ``ValueError`` unless the time grid is uniform within ``rel_tol``."""
    if isinstance(rel_tol, bool) or not isinstance(rel_tol, (int, float)):
        raise TypeError("rel_tol must be a real number")
    try:
        tol = float(rel_tol)
    except OverflowError as exc:
        raise ValueError("rel_tol must be finite and >= 0") from exc
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("rel_tol must be finite and >= 0")
    deviation = spacing_nonuniformity(times_s)
    if deviation > tol:
        raise ValueError(
            f"times_s must be uniformly spaced: deviation {deviation:.3g} "
            f"exceeds rel_tol {tol:.3g}"
        )

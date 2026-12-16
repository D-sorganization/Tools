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


def spacing_nonuniformity(times_s: np.ndarray) -> float:
    """Return ``(max dt - min dt) / mean dt`` for strictly increasing times."""
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or len(times) < MIN_SAMPLES:
        raise ValueError(f"times_s must be 1-D with >= {MIN_SAMPLES} samples")
    if not bool(np.all(np.isfinite(times))):
        raise ValueError("times_s must be finite")
    steps = np.diff(times)
    if not bool(np.all(steps > 0.0)):
        raise ValueError("times_s must be strictly increasing")
    return float((steps.max() - steps.min()) / steps.mean())


def require_uniform_sampling(
    times_s: np.ndarray, rel_tol: float = DEFAULT_UNIFORM_REL_TOL
) -> None:
    """Raise ``ValueError`` unless the time grid is uniform within ``rel_tol``."""
    if isinstance(rel_tol, bool) or not isinstance(rel_tol, (int, float)):
        raise TypeError("rel_tol must be a real number")
    if not math.isfinite(rel_tol) or rel_tol < 0.0:
        raise ValueError("rel_tol must be finite and >= 0")
    deviation = spacing_nonuniformity(times_s)
    if deviation > rel_tol:
        raise ValueError(
            f"times_s must be uniformly spaced: deviation {deviation:.3g} "
            f"exceeds rel_tol {rel_tol:.3g}"
        )

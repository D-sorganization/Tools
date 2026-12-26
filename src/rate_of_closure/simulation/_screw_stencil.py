"""Second-order time derivatives shared by link and endpoint kinematics."""

from __future__ import annotations

import numpy as np

from rate_of_closure.simulation._screw_inputs import require


class JointStencil:
    """Differentiate samples on the same validated grid as the web kernel.

    Args:
        times: At least three finite, strictly increasing sample times in seconds.
    """

    def __init__(self, times: np.ndarray) -> None:
        # Ratios of adjacent spacings avoid products of intervals that can
        # overflow or underflow even when the physical velocity is exactly one.
        with np.errstate(over="ignore", under="ignore"):
            steps = np.diff(times)
            spans = steps[:-1] + steps[1:]
            require(bool(np.isfinite(spans).all()), "joint time spans must be finite")
            first = steps[:-1] / spans
            second = steps[1:] / spans
        require(bool(np.all((first > 0) & (second > 0))), "joint weight underflow")
        self._steps = steps[:, None, None]
        self._first = first[:, None, None]
        self._second = second[:, None, None]

    def rates(self, points: np.ndarray) -> np.ndarray:
        """Return quadratic derivatives at each sample, including both ends.

        Args:
            points: Positions of shape (samples, points, 3) on this grid.
        """
        # Subtract before weighting so a fixed position contributes exactly zero.
        slopes = np.diff(points, axis=0) / self._steps
        first, second = self._first, self._second
        rates = np.empty_like(points)
        rates[1:-1] = second * slopes[:-1] + first * slopes[1:]
        rates[0] = (1 + first[0]) * slopes[0] - first[0] * slopes[1]
        rates[-1] = (1 + second[-1]) * slopes[-1] - second[-1] * slopes[-2]
        return rates

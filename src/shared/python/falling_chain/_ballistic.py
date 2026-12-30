"""Unconstrained uniform-gravity prediction for the RATTLE position stage."""

from fractions import Fraction
from sys import float_info

import numpy as np


def predict_positions(
    positions: np.ndarray, velocities: np.ndarray, dt: float, gravity: float
) -> np.ndarray:
    """Advance validated planar nodes before enforcing supports and link lengths.

    Returns:
        Predicted SI coordinates with the starting mesh left unchanged.
    """
    half_squared = 0.5 * dt * dt
    with np.errstate(under="ignore"):
        drift = dt * velocities
        fall = -half_squared * gravity
        vertical = drift[:, 1]
        # TwoSum keeps the small gravity term when drift cancels the initial height.
        displacement = vertical + fall
        rounded_fall = displacement - vertical
        error = (vertical - (displacement - rounded_fall)) + (fall - rounded_fall)
        drift[:, 1] = displacement
        predicted: np.ndarray = positions + drift
        predicted[:, 1] += error
    if gravity:
        speed = velocities[:, 1]
        half_kick = 0.5 * dt * gravity
        # TwoSum cannot recover bits lost *within* either product. Use exact
        # dyadic arithmetic for comparable opposing terms or a subnormal dt²/2.
        exact = (half_squared < float_info.min) | (
            (speed >= half_kick / 2) & (speed <= 2 * half_kick)
        )
        if np.any(exact):
            step = Fraction(dt)
            kick = step * Fraction(gravity) / 2

            def height(initial: float, rate: float) -> float:
                return float(Fraction(initial) + step * (Fraction(rate) - kick))

            evaluate = np.vectorize(height, otypes=[float])
            predicted[exact, 1] = evaluate(positions[exact, 1], speed[exact])
    return predicted

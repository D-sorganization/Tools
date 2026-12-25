"""Shared trendline computation module.

Provides trendline fitting (linear, polynomial, exponential, power)
with equation string generation and R-squared computation. Used by
both the matplotlib renderer and Plotly converter.

Extracted from data_processor/core/signal_processing.py for DRY reuse.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import curve_fit

from shared.python.exponential_trend import (
    fit_log_linear_exponential,
    stabilize_exponential,
)

logger = logging.getLogger(__name__)

FitMethod = Literal["closed_form", "least_squares", "log_linear_fallback"]


@dataclass
class TrendlineResult:
    """Result of a trendline computation.

    ``fit_method`` has no default so a result cannot hide how it was produced:
    ``closed_form`` (polyfit), ``least_squares`` (``curve_fit`` converged) or
    ``log_linear_fallback`` (``curve_fit`` failed; log-space estimate returned).
    """

    trend_type: str
    coefficients: list[float]
    equation: str
    r_squared: float
    x_pred: np.ndarray = field(repr=False)
    y_pred: np.ndarray = field(repr=False)
    fit_method: FitMethod


def compute_trendline(
    x: np.ndarray,
    y: np.ndarray,
    trend_type: Literal["linear", "polynomial", "exponential", "power"] = "linear",
    degree: int = 2,
    n_points: int = 200,
) -> TrendlineResult:
    """Compute a trendline for the given data.

    Args:
        x: X-axis values.
        y: Y-axis values.
        trend_type: Type of trendline to fit.
        degree: Polynomial degree (only for polynomial type).
        n_points: Number of points in the prediction curve.

    Returns:
        TrendlineResult with coefficients, equation, R², and prediction arrays.

    Raises:
        ValueError: If inputs are non-finite, there are fewer than two points,
            or the values are invalid for the fit type.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be equal-length 1-D arrays")
    # NaN used to be dropped pairwise. #6190 requires a validation error
    # instead, including for inf, which previously raised LinAlgError.
    if x.size == 0 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("trendline inputs must be finite (no inf or NaN)")
    if x.size < 2:
        raise ValueError("At least 2 valid data points required for trendline")

    x_valid = x
    y_valid = y

    x_pred = np.linspace(x_valid.min(), x_valid.max(), n_points)

    if trend_type == "linear":
        return _linear(x_valid, y_valid, x_pred)
    if trend_type == "polynomial":
        return _polynomial(x_valid, y_valid, x_pred, degree)
    if trend_type == "exponential":
        return _exponential(x_valid, y_valid, x_pred)
    if trend_type == "power":
        return _power(x_valid, y_valid, x_pred)
    raise ValueError(f"Unknown trend type: {trend_type}")


def _r_squared(y: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R-squared (coefficient of determination)."""
    if y is None:
        raise ValueError("y must be provided")
    diff = y - y_pred
    y_dev = y - np.mean(y)
    ss_res = float(np.vdot(diff, diff))
    ss_tot = float(np.vdot(y_dev, y_dev))
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0


def _linear(x: np.ndarray, y: np.ndarray, x_pred: np.ndarray) -> TrendlineResult:
    """Linear trendline: y = mx + b."""
    if x is None:
        raise ValueError("x must be provided")
    coeffs = np.polyfit(x, y, 1)
    m, b = coeffs
    y_fit = np.polyval(coeffs, x)
    y_pred = np.polyval(coeffs, x_pred)
    r2 = _r_squared(y, y_fit)

    sign = "+" if b >= 0 else "-"
    equation = f"y = {m:.4g}x {sign} {abs(b):.4g}"

    return TrendlineResult(
        trend_type="linear",
        coefficients=[float(m), float(b)],
        equation=equation,
        r_squared=r2,
        x_pred=x_pred,
        y_pred=y_pred,
        fit_method="closed_form",
    )


def _polynomial(
    x: np.ndarray, y: np.ndarray, x_pred: np.ndarray, degree: int
) -> TrendlineResult:
    """Polynomial trendline: y = a_n*x^n + ... + a_1*x + a_0."""
    if x is None:
        raise ValueError("x must be provided")
    degree = min(degree, len(x) - 1)
    coeffs = np.polyfit(x, y, degree)
    y_fit = np.polyval(coeffs, x)
    y_pred = np.polyval(coeffs, x_pred)
    r2 = _r_squared(y, y_fit)

    # Build equation string
    terms = []
    for i, c in enumerate(coeffs):
        power = degree - i
        if abs(c) < 1e-10:
            continue
        if power == 0:
            terms.append(f"{c:.4g}")
        elif power == 1:
            terms.append(f"{c:.4g}x")
        else:
            terms.append(f"{c:.4g}x^{power}")
    equation = "y = " + " + ".join(terms) if terms else "y = 0"
    # Clean up "+ -" to "- "
    equation = equation.replace("+ -", "- ")

    return TrendlineResult(
        trend_type="polynomial",
        coefficients=[float(c) for c in coeffs],
        equation=equation,
        r_squared=r2,
        x_pred=x_pred,
        y_pred=y_pred,
        fit_method="closed_form",
    )


def _exponential(x: np.ndarray, y: np.ndarray, x_pred: np.ndarray) -> TrendlineResult:
    """Exponential trendline.

    Small abscissas stay ``y = a * exp(b * x)``. Large abscissas (calendar
    years) keep ``y = scale * exp(rate * (x - origin))`` so the scale cannot
    underflow to 0. Preconditions: finite ``x``, ``y``, ``x_pred`` and every
    ``y`` > 0.
    """
    # A log-linear fit is defined only on a positive ordinate, so a zero or
    # negative y is a domain error rather than a row to drop: masking it away
    # published a perfect R² for a series the model does not describe (#6548).
    non_positive = y <= 0.0
    if np.any(non_positive):
        raise ValueError(
            "Exponential fit requires all y > 0; "
            f"{int(np.count_nonzero(non_positive))} of {y.size} points are zero "
            "or negative"
        )

    x_pos = x
    y_pos = y
    log_scale, log_rate, origin = fit_log_linear_exponential(x_pos, y_pos)
    x_check = np.concatenate((x_pos, x_pred))

    def _centered(
        shift: np.ndarray, fitted_scale: float, fitted_rate: float
    ) -> np.ndarray:
        # np.asarray pins the declared return type: numpy's stubs leave the
        # scaled product at Any under the repo's --ignore-missing-imports run.
        return np.asarray(fitted_scale * np.exp(fitted_rate * shift))

    fit_method: FitMethod = "least_squares"
    try:
        fitted, _ = curve_fit(
            _centered,
            x_pos - origin,
            y_pos,
            p0=[log_scale, log_rate],
            maxfev=5000,
        )
        model = stabilize_exponential(
            float(fitted[0]), float(fitted[1]), origin, x_check
        )
    except (RuntimeError, ValueError) as exc:
        logger.warning(
            "Exponential curve_fit did not converge (%s); "
            "using the log-linear estimate instead",
            exc,
        )
        model = stabilize_exponential(log_scale, log_rate, origin, x_check)
        fit_method = "log_linear_fallback"

    y_fit = model.predict(x_pos)
    y_pred_arr = model.predict(x_pred)
    if not np.all(np.isfinite(y_fit)) or not np.all(np.isfinite(y_pred_arr)):
        raise ValueError("exponential fit produced non-finite predictions")
    r2 = _r_squared(y_pos, y_fit)
    if not np.isfinite(r2):
        raise ValueError("exponential fit produced a non-finite r_squared")

    return TrendlineResult(
        trend_type="exponential",
        coefficients=model.coefficients(),
        equation=model.equation(precision=".4g", spaced=False),
        r_squared=r2,
        x_pred=x_pred,
        y_pred=y_pred_arr,
        fit_method=fit_method,
    )


def _power(x: np.ndarray, y: np.ndarray, x_pred: np.ndarray) -> TrendlineResult:
    """Power trendline: y = a * x^b."""
    mask = (x > 0) & (y > 0)
    if mask.sum() < 2:
        raise ValueError("Power fit requires at least 2 positive x and y values")

    x_pos = x[mask]
    y_pos = y[mask]

    log_x = np.log(x_pos)
    log_y = np.log(y_pos)
    coeffs = np.polyfit(log_x, log_y, 1)
    b = coeffs[0]
    a = np.exp(coeffs[1])

    y_fit = a * (x_pos**b)
    # For prediction, only use positive x values
    x_pred_pos = x_pred[x_pred > 0]
    y_pred_arr = a * (x_pred_pos**b)

    r2 = _r_squared(y_pos, y_fit)
    equation = f"y = {a:.4g} * x^{b:.4g}"

    return TrendlineResult(
        trend_type="power",
        coefficients=[float(a), float(b)],
        equation=equation,
        r_squared=r2,
        x_pred=x_pred_pos,
        y_pred=y_pred_arr,
        fit_method="closed_form",
    )

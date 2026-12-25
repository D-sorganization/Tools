"""Shared trendline computation module.

Provides trendline fitting (linear, polynomial, exponential, power)
with equation string generation and R-squared computation. Used by
both the matplotlib renderer and Plotly converter.

Extracted from data_processor/core/signal_processing.py for DRY reuse.
"""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)

FitMethod = Literal["closed_form", "least_squares", "log_linear_fallback"]

_MAX_EXP_ARGUMENT = 700.0
_MAX_UNCENTER_EXPONENT = 10.0


@dataclass(frozen=True)
class _ExponentialCoord:
    """Affine coordinate mapping ``u = (x - x_mid) / x_half`` onto ``[-1, 1]``."""

    x_min: float
    x_mid: float
    x_half: float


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
    y_scale = float(np.max(np.abs(y_dev)))
    if not math.isfinite(y_scale) or y_scale == 0.0:
        return 0.0
    diff_s = diff / y_scale
    y_dev_s = y_dev / y_scale
    ss_res = float(np.vdot(diff_s, diff_s))
    ss_tot = float(np.vdot(y_dev_s, y_dev_s))
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0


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


def _eval_scaled_exp(u: np.ndarray, scale: float, rate_u: float) -> np.ndarray:
    """Evaluate ``scale * exp(rate_u * u)`` without spurious FP warnings."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return scale * np.exp(rate_u * u)


def _fit_scaled_exponential(
    u: np.ndarray, y: np.ndarray
) -> tuple[float, float, FitMethod]:
    """Fit ``y = scale_u * exp(rate_u * u)`` on scaled abscissa ``u`` in ``[-1, 1]``."""
    slope_u, intercept_u = np.polyfit(u, np.log(y), 1)
    log_rate_u = float(slope_u)
    log_scale_u = float(np.exp(intercept_u))
    if not (
        math.isfinite(log_rate_u) and math.isfinite(log_scale_u) and log_scale_u > 0.0
    ):
        raise ValueError("exponential fit failed to produce finite scaled parameters")

    y_norm = y / log_scale_u
    try:
        fitted, _ = curve_fit(
            _eval_scaled_exp,
            u,
            y_norm,
            p0=[1.0, log_rate_u],
            maxfev=5000,
        )
        rel_scale = float(fitted[0])
        rate_u = float(fitted[1])
        scale_u = rel_scale * log_scale_u
        if (
            math.isfinite(rel_scale)
            and math.isfinite(rate_u)
            and math.isfinite(scale_u)
            and rel_scale > 0.0
            and scale_u > 0.0
            and abs(rate_u) <= _MAX_EXP_ARGUMENT
        ):
            return scale_u, rate_u, "least_squares"
    except (RuntimeError, ValueError) as exc:
        logger.warning(
            "Exponential curve_fit did not converge (%s); "
            "using the log-linear estimate instead",
            exc,
        )
        return log_scale_u, log_rate_u, "log_linear_fallback"

    logger.warning(
        "Exponential curve_fit returned invalid parameters; "
        "using the log-linear estimate instead"
    )
    return log_scale_u, log_rate_u, "log_linear_fallback"


def _format_origin(origin: float) -> str:
    """Format a shift origin cleanly without unnecessary scientific notation."""
    if origin == 0.0:
        return "0"
    if abs(origin) < 1e15 and origin.is_integer():
        return str(int(origin))
    return f"{origin:.12g}"


def _can_uncenter_exponential(
    coord: _ExponentialCoord,
    scale_u: float,
    rate_u: float,
    x_check: np.ndarray,
) -> tuple[float, float] | None:
    """Return uncentered ``(a, rate)`` only when accurately representable."""
    rate = rate_u / coord.x_half
    uncenter_exp = -rate * coord.x_mid
    if not (
        math.isfinite(rate)
        and math.isfinite(uncenter_exp)
        and abs(uncenter_exp) <= _MAX_UNCENTER_EXPONENT
    ):
        return None
    a = scale_u * math.exp(uncenter_exp)
    if not (math.isfinite(a) and a >= sys.float_info.min):
        return None
    max_arg = float(np.max(np.abs(rate * x_check)))
    if not (math.isfinite(max_arg) and max_arg <= _MAX_EXP_ARGUMENT):
        return None
    uncentered = _eval_scaled_exp(x_check, a, rate)
    scaled = _eval_scaled_exp((x_check - coord.x_mid) / coord.x_half, scale_u, rate_u)
    if np.all(np.isfinite(uncentered)) and np.allclose(
        uncentered, scaled, rtol=1e-9, atol=0.0
    ):
        return a, rate
    return None


def _publish_exponential(
    coord: _ExponentialCoord,
    scale_u: float,
    rate_u: float,
    x_check: np.ndarray,
) -> tuple[list[float], str]:
    """Return public ``(coefficients, equation)`` preserving conditioning."""
    rate = rate_u / coord.x_half
    if not math.isfinite(rate):
        raise ValueError("exponential fit produced a non-finite rate")

    uncentered = _can_uncenter_exponential(coord, scale_u, rate_u, x_check)
    if uncentered is not None:
        a, uncentered_rate = uncentered
        return [float(a), float(uncentered_rate)], (
            f"y = {a:.4g} * exp({uncentered_rate:.4g}x)"
        )

    origin = coord.x_mid
    scale_origin = scale_u
    if abs(rate_u) <= _MAX_UNCENTER_EXPONENT:
        scale_at_min = scale_u * math.exp(-rate_u)
        if math.isfinite(scale_at_min) and scale_at_min >= sys.float_info.min:
            origin = coord.x_min
            scale_origin = scale_at_min

    shift_expr = (
        f"x - {_format_origin(origin)}"
        if origin >= 0.0
        else f"x + {_format_origin(-origin)}"
    )
    return [float(scale_origin), float(rate), float(origin)], (
        f"y = {scale_origin:.4g} * exp({rate:.4g}({shift_expr}))"
    )


def _exponential(x: np.ndarray, y: np.ndarray, x_pred: np.ndarray) -> TrendlineResult:
    """Exponential trendline fit in shifted and scaled coordinates.

    Rejects any non-positive ``y`` rather than silently dropping points and
    reporting a misleading R-squared. Maps ``x`` onto ``[-1, 1]`` before
    exponentiation and keeps ``y = scale * exp(rate * (x - origin))`` whenever
    uncentering would degrade conditioning or underflow.

    Preconditions: finite, equal-length 1-D ``x`` and ``y`` with at least 2
    distinct ``x`` values and every ``y > 0``.
    """
    non_positive = int(np.sum(y <= 0.0))
    if non_positive > 0:
        raise ValueError(
            "Exponential fit requires strictly positive y values (all y > 0); "
            f"got {non_positive} non-positive y values "
            f"({non_positive} of {y.size} points are zero or negative)"
        )

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_half = 0.5 * x_max - 0.5 * x_min
    if not math.isfinite(x_half) or x_half <= 0.0:
        raise ValueError("Exponential fit requires at least 2 distinct finite x values")

    coord = _ExponentialCoord(x_min=x_min, x_mid=x_min + x_half, x_half=x_half)
    u = (x - coord.x_mid) / coord.x_half
    u_pred = (x_pred - coord.x_mid) / coord.x_half
    scale_u, rate_u, fit_method = _fit_scaled_exponential(u, y)

    y_fit = _eval_scaled_exp(u, scale_u, rate_u)
    y_pred_arr = _eval_scaled_exp(u_pred, scale_u, rate_u)
    if not np.all(np.isfinite(y_fit)) or not np.all(np.isfinite(y_pred_arr)):
        raise ValueError("exponential fit produced non-finite predictions")

    r2 = _r_squared(y, y_fit)
    if not math.isfinite(r2):
        raise ValueError("exponential fit produced a non-finite r_squared")

    x_check = np.concatenate((x, x_pred))
    coefficients, equation = _publish_exponential(coord, scale_u, rate_u, x_check)
    return TrendlineResult(
        trend_type="exponential",
        coefficients=coefficients,
        equation=equation,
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

"""Centered exponential trendline shared by plot and data-explorer fits.

Calendar-year abscissas make ``a * exp(b * x)`` overflow: the uncentered
scale underflows to 0 and the product is NaN. The fit is performed in
shifted coordinates and folded back only when that form stays finite and
readable on the points the caller will publish — a fold that turns a scale of
3 into 1e-87 is no longer a label a reader can check (#6548).

Numpy only. Callers that still need a nonlinear refine (``curve_fit``) do
that themselves via :func:`refine_exponential` and pass the refined scale
and rate back through :func:`stabilize_exponential`.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

# Folding the origin back multiplies the scale by ``exp(-rate * origin)``, so
# the folded scale absorbs the whole offset between the abscissa's origin and
# zero. Past about three decades that factor is all the label says: a
# century-scale abscissa published ``y = 1.527e-87 * exp(0.1x)`` for data whose
# own scale is 3 (#6548). Beyond this bound the centred form is the honest one.
_MAX_FOLD_EXPONENT = math.log(1e3)
_MAX_EXP_ARGUMENT = 700.0
_ORIGIN_INT_LIMIT = 1e15
_FOLD_RTOL = 1e-9
_CURVE_FIT_MAXFEV = 5000
_NUMPY_FIT_STEP_REL = 1e-8
_NUMPY_FIT_CONVERGE_REL = 1e-14

CurveFitFn = Callable[..., tuple[Sequence[float] | np.ndarray, object]]


@dataclass(frozen=True)
class ExponentialModel:
    """``y = scale * exp(rate * (x - origin))``.

    When ``origin_in_equation`` is false, ``origin`` is 0 and ``scale`` is the
    uncentered factor in ``y = scale * exp(rate * x)``.
    """

    scale: float
    rate: float
    origin: float
    origin_in_equation: bool

    def coefficients(self) -> list[float]:
        """``[scale, rate]``, plus ``origin`` when the equation keeps the shift."""
        if self.origin_in_equation:
            return [self.scale, self.rate, self.origin]
        return [self.scale, self.rate]

    def equation(self, *, precision: str, spaced: bool) -> str:
        """Render the published equation.

        ``precision`` is a format spec such as ``.4g`` or ``.6g``. ``spaced``
        selects ``exp(b * x)`` (data explorer) over ``exp(bx)`` (plot engine).
        """
        scale = format(self.scale, precision)
        rate = format(self.rate, precision)
        if self.origin_in_equation:
            shift = (
                f"x - {_format_origin(self.origin)}"
                if self.origin >= 0.0
                else f"x + {_format_origin(-self.origin)}"
            )
            if spaced:
                return f"y = {scale} * exp({rate} * ({shift}))"
            return f"y = {scale} * exp({rate}({shift}))"
        if spaced:
            return f"y = {scale} * exp({rate} * x)"
        return f"y = {scale} * exp({rate}x)"

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the model. Preconditions: ``x`` is finite."""
        shifted = np.asarray(x, dtype=np.float64) - self.origin
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            predicted = self.scale * np.exp(self.rate * shifted)
        return np.asarray(predicted, dtype=np.float64)


def fit_log_linear_exponential(
    x: np.ndarray, y: np.ndarray
) -> tuple[float, float, float]:
    """Return ``(scale, rate, origin)`` for a centered log-linear exponential.

    The model is ``y = scale * exp(rate * (x - origin))`` with ``origin``
    equal to the mean of ``x``.

    Preconditions: ``x`` and ``y`` are finite, equal-length, 1-D, length at
    least 2, and every ``y`` is > 0.

    Postcondition: ``scale``, ``rate``, and ``origin`` are finite and
    ``scale`` > 0.
    """
    abscissa = _as_numeric_1d(x, "x")
    ordinate = _as_numeric_1d(y, "y")
    if abscissa.ndim != 1 or ordinate.ndim != 1 or abscissa.shape != ordinate.shape:
        raise ValueError("x and y must be equal-length 1-D arrays")
    if abscissa.size < 2:
        raise ValueError("exponential fit requires at least 2 points")
    if not np.all(np.isfinite(abscissa)) or not np.all(np.isfinite(ordinate)):
        raise ValueError("exponential fit inputs must be finite")
    non_positive = int(np.count_nonzero(ordinate <= 0.0))
    if non_positive > 0:
        raise ValueError(
            "Exponential fit requires strictly positive y values (all y > 0); "
            f"{non_positive} of {ordinate.size} points are zero or negative"
        )

    u, origin, x_scale = _centered_u_coords(abscissa)
    slope_u, intercept_u = np.polyfit(u, np.log(ordinate), 1)
    rate = float(slope_u / x_scale)
    scale = float(np.exp(intercept_u))
    if not (
        math.isfinite(scale)
        and math.isfinite(rate)
        and math.isfinite(origin)
        and scale > 0.0
    ):
        raise ValueError("exponential fit failed to produce a finite centered scale")
    return scale, rate, origin


def stabilize_exponential(
    scale: float, rate: float, origin: float, x_check: np.ndarray
) -> ExponentialModel:
    """Fold ``origin`` into ``scale`` only when that stays finite and readable.

    Preconditions: ``scale > 0`` and ``scale``, ``rate``, ``origin``, and
    ``x_check`` are finite. ``x_check`` is non-empty.

    Postcondition: :meth:`ExponentialModel.predict` on ``x_check`` is finite.
    """
    scale = _require_finite_float(scale, "scale")
    rate = _require_finite_float(rate, "rate")
    origin = _require_finite_float(origin, "origin")
    if scale <= 0.0:
        raise ValueError("exponential scale must be > 0")
    check = _as_numeric_1d(x_check, "x_check")
    if check.size == 0 or not np.all(np.isfinite(check)):
        raise ValueError("exponential check points must be finite and non-empty")

    centered = ExponentialModel(scale, rate, origin, True)
    centered_pred = centered.predict(check)
    if not np.all(np.isfinite(centered_pred)):
        raise ValueError("exponential fit produced non-finite predictions")

    exponent = -rate * origin
    if abs(exponent) <= _MAX_FOLD_EXPONENT:
        uncentered = scale * math.exp(exponent)
        max_arg = float(np.max(np.abs(rate * check)))
        if (
            math.isfinite(uncentered)
            and uncentered >= sys.float_info.min
            and math.isfinite(max_arg)
            and max_arg <= _MAX_EXP_ARGUMENT
        ):
            candidate = ExponentialModel(uncentered, rate, 0.0, False)
            candidate_pred = candidate.predict(check)
            if np.all(np.isfinite(candidate_pred)) and np.allclose(
                candidate_pred, centered_pred, rtol=_FOLD_RTOL, atol=0.0
            ):
                return candidate
    return centered


def numpy_curve_fit(
    model: Callable[..., np.ndarray],
    abscissa: np.ndarray,
    ordinate: np.ndarray,
    p0: Sequence[float],
    maxfev: int = _CURVE_FIT_MAXFEV,
) -> tuple[np.ndarray, None]:
    """Gauss-Newton refine of ``model``; numpy-only stand-in for ``curve_fit``."""
    params = np.asarray(p0, dtype=np.float64).copy()
    x_vals = np.asarray(abscissa, dtype=np.float64)
    y_vals = np.asarray(ordinate, dtype=np.float64)
    if params.size < 1 or x_vals.size != y_vals.size or x_vals.size < params.size:
        raise ValueError("numpy curve_fit needs aligned samples and a non-empty seed")
    for _ in range(int(maxfev)):
        fitted = np.asarray(model(x_vals, *params), dtype=np.float64)
        jacobian = _fit_jacobian(model, x_vals, params, fitted)
        try:
            delta, *_ = np.linalg.lstsq(jacobian, y_vals - fitted, rcond=None)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("numpy curve_fit Jacobian solve failed") from exc
        params = params + delta
        scale = _NUMPY_FIT_CONVERGE_REL * (1.0 + float(np.linalg.norm(params)))
        if float(np.linalg.norm(delta)) <= scale:
            return params, None
    raise RuntimeError("numpy curve_fit did not converge")


def refine_exponential(
    x: np.ndarray,
    y: np.ndarray,
    seed: tuple[float, float, float],
    curve_fit_fn: CurveFitFn,
) -> tuple[float, float, str | None]:
    """Refine ``(scale, rate)`` in normalized ``u``-space via ``curve_fit_fn``."""
    log_scale = _require_finite_float(seed[0], "scale")
    log_rate = _require_finite_float(seed[1], "rate")
    origin = _require_finite_float(seed[2], "origin")
    if log_scale <= 0.0:
        raise ValueError("exponential scale must be > 0")
    u, _, x_scale = _centered_u_coords(_as_numeric_1d(x, "x"), origin)
    y_norm = _as_numeric_1d(y, "y") / log_scale
    try:
        fitted, _ = curve_fit_fn(
            _eval_scaled_exp,
            u,
            y_norm,
            p0=[1.0, log_rate * x_scale],
            maxfev=_CURVE_FIT_MAXFEV,
        )
    except (RuntimeError, ValueError) as exc:
        return log_scale, log_rate, str(exc)
    rel_scale, rate_u = float(fitted[0]), float(fitted[1])
    scale, rate = rel_scale * log_scale, rate_u / x_scale
    valid = (
        math.isfinite(rel_scale)
        and math.isfinite(rate_u)
        and math.isfinite(scale)
        and math.isfinite(rate)
        and rel_scale > 0.0
        and scale > 0.0
        and abs(rate_u) <= _MAX_EXP_ARGUMENT
    )
    return (scale, rate, None) if valid else (log_scale, log_rate, "invalid parameters")


def compute_r_squared(
    y_true: np.ndarray, y_pred: np.ndarray, *, constant_perfect: bool = False
) -> float:
    """Compute scale-invariant R-squared without squaring overflow/underflow."""
    y_t, y_p = _as_numeric_1d(y_true, "y_true"), _as_numeric_1d(y_pred, "y_pred")
    if y_t.size == 0 or y_t.shape != y_p.shape:
        raise ValueError("y_true and y_pred must be non-empty equal-length 1-D arrays")
    y_dev = y_t - np.mean(y_t)
    y_scale = float(np.max(np.abs(y_dev)))
    if not math.isfinite(y_scale) or y_scale == 0.0:
        if constant_perfect and y_scale == 0.0:
            return 1.0 if bool(np.all(y_t == y_p)) else 0.0
        return 0.0
    diff_s, y_dev_s = (y_t - y_p) / y_scale, y_dev / y_scale
    ss_tot = float(np.vdot(y_dev_s, y_dev_s))
    return 1.0 - (float(np.vdot(diff_s, diff_s)) / ss_tot) if ss_tot > 0.0 else 0.0


def _as_numeric_1d(values: object, name: str) -> np.ndarray:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be numeric, got {type(values).__name__}")
    raw = np.asarray(values)
    if raw.dtype == np.bool_:
        raise TypeError(f"{name} must be numeric, not bool")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr.ndim}-D")
    return arr


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    return result


def _format_origin(origin: float) -> str:
    if origin == 0.0:
        return "0"
    if abs(origin) < _ORIGIN_INT_LIMIT and origin.is_integer():
        return str(int(origin))
    return f"{origin:.12g}"


def _centered_u_coords(
    abscissa: np.ndarray, origin: float | None = None
) -> tuple[np.ndarray, float, float]:
    center = float(np.mean(abscissa)) if origin is None else origin
    shifted = abscissa - center
    x_scale = float(np.max(np.abs(shifted)))
    if not math.isfinite(x_scale) or x_scale <= 0.0:
        raise ValueError("Exponential fit requires at least 2 distinct finite x values")
    return shifted / x_scale, center, x_scale


def _eval_scaled_exp(u: np.ndarray, scale: float, rate_u: float) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.asarray(scale * np.exp(rate_u * u), dtype=np.float64)


def _fit_jacobian(
    model: Callable[..., np.ndarray],
    abscissa: np.ndarray,
    params: np.ndarray,
    fitted: np.ndarray,
) -> np.ndarray:
    if model is _eval_scaled_exp and params.size == 2:
        jacobian = _scaled_exp_jacobian(abscissa, float(params[0]), float(params[1]))
    else:
        jacobian = _numeric_jacobian(model, abscissa, params, fitted)
    if not np.all(np.isfinite(jacobian)):
        raise RuntimeError("numpy curve_fit produced a non-finite Jacobian")
    return jacobian


def _scaled_exp_jacobian(
    abscissa: np.ndarray, scale: float, rate_u: float
) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        exp_term = np.exp(rate_u * abscissa)
        jacobian = np.column_stack((exp_term, scale * abscissa * exp_term))
    return np.asarray(jacobian, dtype=np.float64)


def _numeric_jacobian(
    model: Callable[..., np.ndarray],
    abscissa: np.ndarray,
    params: np.ndarray,
    fitted: np.ndarray,
) -> np.ndarray:
    jacobian = np.empty((abscissa.size, params.size), dtype=np.float64)
    for index in range(params.size):
        step = _NUMPY_FIT_STEP_REL * max(1.0, abs(float(params[index])))
        shifted = params.copy()
        shifted[index] += step
        jacobian[:, index] = (
            np.asarray(model(abscissa, *shifted), dtype=np.float64) - fitted
        ) / step
    return jacobian

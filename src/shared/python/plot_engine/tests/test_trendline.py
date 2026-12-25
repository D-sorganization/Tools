"""TDD tests for shared trendline computation module.

Tests accuracy for all 4 trendline types, edge cases,
and TrendlineResult structure.
"""

from __future__ import annotations

import numpy as np
import pytest
from plot_engine.trendline import TrendlineResult, compute_trendline

# ── Linear trendline ─────────────────────────────────────────────────────────


class TestLinearTrendline:
    def test_perfect_line(self) -> None:
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = 2.0 * x + 3.0
        result = compute_trendline(x, y, "linear")

        assert isinstance(result, TrendlineResult)
        assert result.trend_type == "linear"
        assert result.r_squared == pytest.approx(1.0, abs=1e-10)
        assert len(result.coefficients) == 2
        assert result.coefficients[0] == pytest.approx(2.0, abs=1e-6)
        assert result.coefficients[1] == pytest.approx(3.0, abs=1e-6)

    def test_equation_format(self) -> None:
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = 2.5 * x + 1.0
        result = compute_trendline(x, y, "linear")
        assert "y =" in result.equation
        assert "x" in result.equation

    def test_noisy_data(self) -> None:
        rng = np.random.default_rng(42)
        x = np.linspace(0, 10, 100)
        y = 3.0 * x + 5.0 + rng.normal(0, 0.5, 100)
        result = compute_trendline(x, y, "linear")

        assert result.r_squared > 0.95
        assert result.coefficients[0] == pytest.approx(3.0, abs=0.3)
        assert result.coefficients[1] == pytest.approx(5.0, abs=1.0)

    def test_prediction_arrays(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        result = compute_trendline(x, y, "linear", n_points=50)

        assert len(result.x_pred) == 50
        assert len(result.y_pred) == 50
        assert result.x_pred[0] == pytest.approx(0.0)
        assert result.x_pred[-1] == pytest.approx(2.0)

    def test_negative_intercept(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([-5.0, -3.0, -1.0])
        result = compute_trendline(x, y, "linear")
        assert "-" in result.equation


# ── Polynomial trendline ─────────────────────────────────────────────────────


class TestPolynomialTrendline:
    def test_perfect_quadratic(self) -> None:
        x = np.linspace(-2, 2, 50)
        y = 3.0 * x**2 - 2.0 * x + 1.0
        result = compute_trendline(x, y, "polynomial", degree=2)

        assert result.trend_type == "polynomial"
        assert result.r_squared == pytest.approx(1.0, abs=1e-8)
        assert result.coefficients[0] == pytest.approx(3.0, abs=1e-4)
        assert result.coefficients[1] == pytest.approx(-2.0, abs=1e-4)
        assert result.coefficients[2] == pytest.approx(1.0, abs=1e-4)

    def test_cubic(self) -> None:
        x = np.linspace(0, 5, 100)
        y = x**3 - 2 * x**2 + x
        result = compute_trendline(x, y, "polynomial", degree=3)
        assert result.r_squared > 0.999

    def test_equation_contains_powers(self) -> None:
        x = np.linspace(0, 3, 20)
        y = x**2
        result = compute_trendline(x, y, "polynomial", degree=2)
        assert "x^2" in result.equation

    def test_degree_capped_at_data_size(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 4.0])
        # degree=5 but only 3 points — should cap at degree 2
        result = compute_trendline(x, y, "polynomial", degree=5)
        assert len(result.coefficients) == 3  # degree 2 + 1


# ── Exponential trendline ────────────────────────────────────────────────────


class TestExponentialTrendline:
    def test_perfect_exponential(self) -> None:
        x = np.linspace(0, 3, 50)
        y = 2.0 * np.exp(0.5 * x)
        result = compute_trendline(x, y, "exponential")

        assert result.trend_type == "exponential"
        assert result.r_squared > 0.999
        assert result.coefficients[0] == pytest.approx(2.0, abs=0.1)
        assert result.coefficients[1] == pytest.approx(0.5, abs=0.05)

    def test_equation_format(self) -> None:
        x = np.linspace(0, 2, 20)
        y = 1.5 * np.exp(0.3 * x)
        result = compute_trendline(x, y, "exponential")
        assert "exp(" in result.equation

    def test_requires_positive_y(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([-1.0, -2.0, -3.0])
        with pytest.raises(ValueError, match="all y > 0"):
            compute_trendline(x, y, "exponential")

    def test_negative_y_is_rejected_not_dropped(self) -> None:
        """One negative ordinate must fail closed, not be masked away (#6548).

        The old ``mask = y > 0`` dropped the ``-8`` and still published
        ``y = 1 * exp(0.6931x)`` with ``R² = 1`` over the four survivors.
        """
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([2.0, 4.0, -8.0, 16.0, 32.0])

        with pytest.raises(ValueError, match="all y > 0") as excinfo:
            compute_trendline(x, y, "exponential")

        assert "1 of 5" in str(excinfo.value)

    def test_zero_y_is_rejected_not_dropped(self) -> None:
        """A zero ordinate is outside the log domain and must fail closed."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 0.0, 8.0])

        with pytest.raises(ValueError, match="all y > 0") as excinfo:
            compute_trendline(x, y, "exponential")

        assert "1 of 4" in str(excinfo.value)

    def test_century_scale_abscissa_publishes_the_centred_scale(self) -> None:
        """A calendar-year abscissa must keep the readable centred scale (#6548).

        Folding the origin back multiplies the scale by ``exp(-rate*origin)``,
        so this fit used to publish ``y = 1.527e-87 * exp(0.1x)``.
        """
        x = np.array([2000.0, 2010.0, 2020.0])
        y = 3.0 * np.exp(0.1 * (x - 2010.0))

        result = compute_trendline(x, y, "exponential")

        # This lane anchors large abscissas at x_min (2000) rather than the
        # midpoint (2010) used by #6549; either anchor must reconstruct y.
        scale, rate, origin = result.coefficients
        assert scale * np.exp(rate * (x - origin)) == pytest.approx(y, rel=1e-6)
        assert rate == pytest.approx(0.1, rel=1e-6)
        assert "e-87" not in result.equation
        assert result.equation == "y = 1.104 * exp(0.1(x - 2000))"
        assert result.r_squared == pytest.approx(1.0, abs=1e-10)

    def test_published_coefficients_reproduce_the_reported_r_squared(self) -> None:
        """R² must be computed on the model the label publishes (#6548)."""
        x = np.array([2000.0, 2005.0, 2010.0, 2015.0, 2020.0])
        y = np.array([1.0, 3.0, 10.0, 40.0, 90.0])

        result = compute_trendline(x, y, "exponential")
        scale, rate, origin = result.coefficients
        predicted = scale * np.exp(rate * (x - origin))
        ss_res = float(np.sum((y - predicted) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))

        assert result.r_squared == pytest.approx(1.0 - ss_res / ss_tot, rel=1e-9)
        assert 0.0 < result.r_squared < 1.0

    def test_calendar_years_stay_finite(self) -> None:
        """Calendar years must not underflow to ``y = 0 * exp(...)`` (#6190)."""
        x = np.array([2020.0, 2021.0, 2022.0])
        y = np.array([1.0, 2.0, 4.0])
        result = compute_trendline(x, y, "exponential")

        assert np.all(np.isfinite(result.y_pred))
        assert np.isfinite(result.r_squared)
        assert result.r_squared > 0.99
        assert not result.equation.startswith("y = 0 ")
        assert np.all(np.isfinite(result.coefficients))

    def test_rejects_negative_y_mixed_with_positives(self) -> None:
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([-5.0, -1.0, 2.0, 4.0])
        with pytest.raises(ValueError, match="strictly positive y"):
            compute_trendline(x, y, "exponential")

    def test_rejects_zero_y_mixed_with_positives(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="strictly positive y"):
            compute_trendline(x, y, "exponential")

    def test_calendar_years_avoids_degenerate_coefficient(self) -> None:
        """Calendar-year gentle growth must not emit ``2.437e-82`` (#6548)."""
        x = np.array([2020.0, 2021.0, 2022.0, 2023.0])
        y = np.array([100.0, 110.0, 121.0, 133.1])
        result = compute_trendline(x, y, "exponential", n_points=4)

        assert "2.437e-82" not in result.equation
        assert "(x - 2020)" in result.equation
        assert len(result.coefficients) == 3
        assert result.coefficients[0] == pytest.approx(100.0, rel=1e-6)
        assert result.coefficients[1] == pytest.approx(np.log(1.1), rel=1e-6)
        assert result.coefficients[2] == pytest.approx(2020.0)
        assert result.y_pred == pytest.approx(y, rel=1e-9)
        assert result.r_squared == pytest.approx(1.0, abs=1e-12)

    def test_large_x_and_large_span_shifted_and_scaled_without_underflow(self) -> None:
        x_a = np.array([1e9, 1e9 + 1e6, 1e9 + 2e6, 1e9 + 3e6])
        y_a = np.array([10.0, 20.0, 40.0, 80.0])
        res_a = compute_trendline(x_a, y_a, "exponential", n_points=4)
        assert len(res_a.coefficients) == 3
        assert res_a.coefficients[0] == pytest.approx(10.0, rel=1e-6)
        assert res_a.coefficients[1] == pytest.approx(np.log(2.0) / 1e6, rel=1e-6)
        assert res_a.coefficients[2] == pytest.approx(1e9)
        assert res_a.y_pred == pytest.approx(y_a, rel=1e-9)
        assert res_a.r_squared == pytest.approx(1.0, abs=1e-12)

        x_b = np.array([2020.0, 2021.0, 2022.0])
        y_b = 1e-10 * np.exp(0.346 * np.array([0.0, 1.0, 2.0]))
        res_b = compute_trendline(x_b, y_b, "exponential", n_points=3)
        assert len(res_b.coefficients) == 3
        assert res_b.coefficients[0] == pytest.approx(1e-10, rel=1e-6)
        assert res_b.y_pred == pytest.approx(y_b, rel=1e-9)
        assert res_b.r_squared == pytest.approx(1.0, abs=1e-12)

        x_c = np.array([2020.0, 2021.0, 2022.0, 2023.0])
        y_c = np.array([100.0, 90.0, 81.0, 72.9])
        res_c = compute_trendline(x_c, y_c, "exponential", n_points=4)
        assert len(res_c.coefficients) == 3
        assert res_c.coefficients[0] == pytest.approx(100.0, rel=1e-6)
        assert res_c.coefficients[1] == pytest.approx(np.log(0.9), rel=1e-6)
        assert res_c.y_pred == pytest.approx(y_c, rel=1e-9)

    def test_noisy_large_x_reports_honest_r_squared(self) -> None:
        x = np.array([2020.0, 2021.0, 2022.0, 2023.0])
        y = np.array([100.0, 150.0, 110.0, 140.0])
        result = compute_trendline(x, y, "exponential", n_points=4)

        ss_res = float(np.sum((y - result.y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        assert result.r_squared == pytest.approx(1.0 - ss_res / ss_tot, abs=1e-12)
        assert 0.0 < result.r_squared < 0.5
        assert len(result.coefficients) == 3
        assert 50.0 < result.coefficients[0] < 200.0

    def test_rejects_constant_x(self) -> None:
        x = np.array([2020.0, 2020.0, 2020.0])
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="distinct"):
            compute_trendline(x, y, "exponential")

    def test_r_squared_scale_invariant_for_extreme_y(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y_tiny = np.array([1e-200, 2e-200, 4e-200])
        res_tiny = compute_trendline(x, y_tiny, "exponential", n_points=3)
        assert res_tiny.r_squared == pytest.approx(1.0, abs=1e-12)
        assert res_tiny.y_pred == pytest.approx(y_tiny, rel=1e-6)

        y_huge = np.array([1e200, 2e200, 4e200])
        res_huge = compute_trendline(x, y_huge, "exponential", n_points=3)
        assert res_huge.r_squared == pytest.approx(1.0, abs=1e-12)
        assert res_huge.y_pred == pytest.approx(y_huge, rel=1e-6)


# ── Power trendline ──────────────────────────────────────────────────────────


class TestPowerTrendline:
    def test_perfect_power(self) -> None:
        x = np.linspace(0.5, 5, 50)
        y = 3.0 * x**2.0
        result = compute_trendline(x, y, "power")

        assert result.trend_type == "power"
        assert result.r_squared > 0.999
        assert result.coefficients[0] == pytest.approx(3.0, abs=0.1)
        assert result.coefficients[1] == pytest.approx(2.0, abs=0.05)

    def test_equation_format(self) -> None:
        x = np.linspace(1, 5, 20)
        y = 2.0 * x**1.5
        result = compute_trendline(x, y, "power")
        assert "x^" in result.equation

    def test_requires_positive_x_and_y(self) -> None:
        x = np.array([-1.0, 0.0, 1.0])
        y = np.array([1.0, 0.0, 1.0])
        with pytest.raises(ValueError, match="positive"):
            compute_trendline(x, y, "power")


# ── Edge cases ───────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_two_points_linear(self) -> None:
        x = np.array([0.0, 1.0])
        y = np.array([0.0, 5.0])
        result = compute_trendline(x, y, "linear")
        assert result.coefficients[0] == pytest.approx(5.0)

    def test_insufficient_data(self) -> None:
        x = np.array([1.0])
        y = np.array([2.0])
        with pytest.raises(ValueError, match="At least 2"):
            compute_trendline(x, y, "linear")

    def test_empty_arrays(self) -> None:
        with pytest.raises(ValueError):
            compute_trendline(np.array([]), np.array([]), "linear")

    def test_nan_input_is_validation_error(self) -> None:
        x = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
        y = np.array([0.0, 2.0, 4.0, np.nan, 8.0])
        with pytest.raises(ValueError, match="finite"):
            compute_trendline(x, y, "linear")

    def test_inf_input_is_validation_error(self) -> None:
        x = np.array([0.0, 1.0, np.inf])
        y = np.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="finite"):
            compute_trendline(x, y, "linear")

    def test_all_nan(self) -> None:
        x = np.array([np.nan, np.nan])
        y = np.array([np.nan, np.nan])
        with pytest.raises(ValueError, match="finite"):
            compute_trendline(x, y, "linear")

    def test_unknown_trend_type(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="Unknown"):
            compute_trendline(x, y, "logarithmic")

    def test_default_n_points(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        result = compute_trendline(x, y, "linear")
        assert len(result.x_pred) == 200  # default

    def test_custom_n_points(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        result = compute_trendline(x, y, "linear", n_points=10)
        assert len(result.x_pred) == 10


# ── TrendlineResult structure ────────────────────────────────────────────────


class TestTrendlineResult:
    def test_fields(self) -> None:
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([1.0, 3.0, 5.0, 7.0])
        result = compute_trendline(x, y, "linear")

        assert hasattr(result, "trend_type")
        assert hasattr(result, "coefficients")
        assert hasattr(result, "equation")
        assert hasattr(result, "r_squared")
        assert hasattr(result, "x_pred")
        assert hasattr(result, "y_pred")

    def test_repr_excludes_arrays(self) -> None:
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        result = compute_trendline(x, y, "linear")
        r = repr(result)
        # x_pred and y_pred have repr=False
        assert "x_pred" not in r
        assert "y_pred" not in r

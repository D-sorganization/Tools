"""Exponential trendline kernels for the Data Explorer statistics service.

These cases pin the calendar-year scale handling (#6190), the centered
``origin = mean(x)`` anchor shared with ``plot_engine`` (#6549), and the
scale-invariant ``R²`` used for extreme magnitudes.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from data_explorer_stats import fit_trendline  # noqa: E402


def test_fit_trendline_exponential_calendar_years_stay_finite() -> None:
    """Years must not publish ``y = 0 * exp(...)`` or NaN predictions (#6190)."""
    x = np.array([2020.0, 2021.0, 2022.0])
    y = np.array([1.0, 2.0, 4.0])
    result = fit_trendline(x, y, "exponential", 1)
    assert np.all(np.isfinite(result["y_fit"]))
    assert np.isfinite(result["r_squared"])
    assert result["r_squared"] == pytest.approx(1.0)
    assert not str(result["equation"]).startswith("y = 0 ")
    assert all(np.isfinite(c) for c in result["coefficients"])


def test_fit_trendline_exponential_extreme_y_and_parity_with_plot_engine() -> None:
    """Scale-invariant R² and identical centered anchor across surfaces (#6549)."""
    from plot_engine.trendline import compute_trendline

    x_cal, y_cal = (
        np.array([2020.0, 2021.0, 2022.0, 2023.0]),
        np.array([100.0, 110.0, 121.0, 133.1]),
    )
    de_res = fit_trendline(x_cal, y_cal, "exponential", 1, num_points=4)
    pe_res = compute_trendline(x_cal, y_cal, "exponential", n_points=4)
    assert de_res["coefficients"] == pytest.approx(pe_res.coefficients, rel=1e-6)
    assert (
        "(x - 2021.5)" in str(de_res["equation"]) and "(x - 2021.5)" in pe_res.equation
    )
    for mag in (1e-200, 1e200):
        y_ext = np.array([1.0, 2.0, 4.0]) * mag
        res = fit_trendline(
            np.array([0.0, 1.0, 2.0]), y_ext, "exponential", 1, num_points=3
        )
        assert res["r_squared"] == pytest.approx(1.0, abs=1e-12) and res[
            "y_fit"
        ] == pytest.approx(y_ext, rel=1e-6)


def test_fit_trendline_exponential_recovers_b() -> None:
    x = np.linspace(0.0, 2.0, 40)
    a_true, b_true = 1.5, 0.7
    y = a_true * np.exp(b_true * x)
    result = fit_trendline(x, y, "exponential", 1)
    a, b = result["coefficients"]
    assert a == pytest.approx(a_true, rel=1e-6)
    assert b == pytest.approx(b_true, rel=1e-6)
    assert 0.0 <= result["r_squared"] <= 1.0
    assert result["r_squared"] == pytest.approx(1.0)


def test_fit_trendline_exponential_noisy_parity_with_plot_engine() -> None:
    """Noisy series must share estimator, equation form, and R² across surfaces."""
    from plot_engine.trendline import compute_trendline

    cases = (
        (
            np.array([2020.0, 2021.0, 2022.0, 2023.0]),
            np.array([100.0, 150.0, 110.0, 140.0]),
        ),
        (
            np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            np.array([1.0, 3.0, 4.0, 9.0, 14.0]),
        ),
        (
            np.arange(31.721, 38.721 + 0.1, 1.0),
            np.array([4.904, 6.869, 9.332, 7.543, 13.965, 16.632, 18.665, 21.096]),
        ),
    )
    for abscissa, ordinate in cases:
        de_res = fit_trendline(
            abscissa, ordinate, "exponential", 1, num_points=len(abscissa)
        )
        pe_res = compute_trendline(
            abscissa, ordinate, "exponential", n_points=len(abscissa)
        )
        assert de_res["coefficients"] == pytest.approx(pe_res.coefficients, rel=1e-6)
        assert de_res["r_squared"] == pytest.approx(pe_res.r_squared, rel=1e-6)
        de_centered = "(x - " in str(de_res["equation"]) or "(x + " in str(
            de_res["equation"]
        )
        pe_centered = "(x - " in pe_res.equation or "(x + " in pe_res.equation
        assert de_centered == pe_centered


def test_fit_trendline_rejects_bool_nan_inf_and_wrong_types() -> None:
    y = np.array([1.0, 2.0, 4.0])
    with pytest.raises(TypeError, match="bool"):
        fit_trendline([True, False, True], y, "exponential", 1)
    with pytest.raises(TypeError, match="bool"):
        fit_trendline(np.array([0.0, 1.0, 2.0]), [True, False, True], "linear", 1)
    with pytest.raises(ValueError, match="finite"):
        fit_trendline(np.array([0.0, np.nan, 2.0]), y, "exponential", 1)
    with pytest.raises(ValueError, match="finite"):
        fit_trendline(np.array([0.0, np.inf, 2.0]), y, "exponential", 1)
    with pytest.raises(TypeError):
        fit_trendline("abc", y, "exponential", 1)

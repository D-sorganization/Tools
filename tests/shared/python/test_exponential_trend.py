"""Unit tests for the shared centered exponential trendline helper."""

from __future__ import annotations

import numpy as np
import pytest

import shared.python.exponential_trend as exp_mod
from shared.python.exponential_trend import (
    compute_r_squared,
    fit_log_linear_exponential,
    refine_exponential,
    stabilize_exponential,
)


def test_pure_numpy_validation_refine_and_r2() -> None:
    assert not hasattr(exp_mod, "curve_fit")
    with pytest.raises(TypeError, match="bool"):
        fit_log_linear_exponential(np.array([True, False]), np.array([1.0, 2.0]))
    with pytest.raises(TypeError, match="bool"):
        stabilize_exponential(True, 0.1, 0.0, np.array([0.0, 1.0]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="distinct"):
        fit_log_linear_exponential(np.array([2020.0, 2020.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        fit_log_linear_exponential(np.array([0.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        fit_log_linear_exponential(np.array([0.0, np.inf]), np.array([1.0, 2.0]))
    with pytest.raises(TypeError, match="bool"):
        fit_log_linear_exponential(np.array([0.0, 1.0]), np.array([True, False]))
    with pytest.raises((TypeError, ValueError)):
        fit_log_linear_exponential(["a", "b"], [1.0, 2.0])
    for mag in (1e-200, 1e200):
        y = np.array([1.0, 2.0, 4.0]) * mag
        assert compute_r_squared(y, y) == pytest.approx(1.0, abs=1e-12)
    c = np.array([2.0, 2.0])
    assert compute_r_squared(c, c, constant_perfect=False) == 0.0
    assert compute_r_squared(c, c, constant_perfect=True) == 1.0

    x = np.array([1e9, 1e9 + 1e6, 1e9 + 2e6, 1e9 + 3e6])
    y_l = np.array([10.0, 20.0, 40.0, 80.0])
    seed = fit_log_linear_exponential(x, y_l)
    assert refine_exponential(
        x, y_l, seed, lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))
    ) == (seed[0], seed[1], "boom")
    s2, r2, reason = refine_exponential(
        x, y_l, seed, lambda *_a, **_k: (np.array([-1.0, 0.5]), None)
    )
    assert (s2, r2) == (seed[0], seed[1]) and reason is not None

"""Uniform-sampling guard for the joint-derivative parity domain (#6391)."""

from __future__ import annotations

import numpy as np
import pytest

from rate_of_closure.simulation.screw_sampling import (
    DEFAULT_UNIFORM_REL_TOL,
    require_uniform_sampling,
    spacing_nonuniformity,
)


def test_uniform_grid_has_zero_nonuniformity() -> None:
    times = np.arange(0.0, 0.01, 0.001)
    assert spacing_nonuniformity(times) == pytest.approx(0.0, abs=1e-9)
    require_uniform_sampling(times)


def test_nonuniform_grid_is_rejected_with_measured_value() -> None:
    times = np.array([0.0, 0.001, 0.003, 0.004])
    assert spacing_nonuniformity(times) == pytest.approx(0.75)
    with pytest.raises(ValueError, match="uniform"):
        require_uniform_sampling(times)


def test_tolerance_is_a_setting_not_a_constant() -> None:
    times = np.array([0.0, 0.001, 0.0021, 0.0031])
    with pytest.raises(ValueError):
        require_uniform_sampling(times, rel_tol=DEFAULT_UNIFORM_REL_TOL)
    require_uniform_sampling(times, rel_tol=0.2)


@pytest.mark.parametrize(
    "times",
    [
        np.array([0.0, 0.001]),
        np.array([0.0, 0.001, np.nan]),
        np.array([0.0, 0.002, 0.001]),
        np.zeros((2, 3)),
    ],
)
def test_malformed_times_raise(times: np.ndarray) -> None:
    with pytest.raises(ValueError):
        spacing_nonuniformity(times)


@pytest.mark.parametrize("tol", [-1.0, float("nan"), float("inf"), True, "x"])
def test_invalid_tolerance_raises(tol: object) -> None:
    times = np.arange(4) * 0.001
    with pytest.raises((ValueError, TypeError)):
        require_uniform_sampling(times, rel_tol=tol)  # type: ignore[arg-type]

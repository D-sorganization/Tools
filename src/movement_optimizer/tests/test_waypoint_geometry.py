# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Waypoint order, pinned controls and dimensional scaling of seeded perturbations."""

from __future__ import annotations

import numpy as np
import pytest

from movement_optimizer.trajectory.optimizer_guess import (
    build_bounds,
    build_initial_guess,
    build_perturbed_guess,
    perturb_waypoints,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_odd_free_grid_skips_the_pinned_via_and_orders_bounds_by_row() -> None:
    """One free midpoint precedes the via, two trisection points follow it."""
    start, via, end = np.array([[-2.0, 1.0], [2.0, -3.0], [5.0, 3.0]])
    bounds = np.array([[-2.0, 5.0], [-3.0, 3.0]])
    expected = np.array([[0.0, -1.0], [3.0, -1.0], [4.0, 1.0]])
    guess = build_initial_guess(start, end, 3, 2, q_via=via)
    np.testing.assert_array_equal(guess, expected)
    np.testing.assert_array_equal(
        build_perturbed_guess(start, end, bounds, 3, 2, seed=0, q_via=via), expected
    )
    assert build_bounds(bounds, 3, 2) == [(-2.0, 5.0), (-3.0, 3.0)] * 3


def test_one_free_waypoint_is_the_midpoint() -> None:
    """The minimal grid has one row, with no endpoints in the free vector."""
    start, end = np.array([[-0.5, 1.0, 2.0], [0.5, -3.0, 4.0]])
    guess = build_initial_guess(start, end, 1, 3)
    np.testing.assert_array_equal(guess, [[0.0, -1.0, 3.0]])


def test_noise_respects_each_joints_units_origin_and_fixed_range() -> None:
    """A unit conversion on each column must commute with seeded perturbation."""
    waypoints = np.array([[0.0, 0.2, 0.5], [1.0, 0.7, 0.5]])
    bounds = np.array([[0.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    waypoints.flags.writeable = bounds.flags.writeable = False
    scale = np.array([2.0, 0.5, 4.0])
    offset = np.array([-1.0, 2.0, -3.0])
    converted_bounds = bounds * scale[:, None] + offset[:, None]
    base = perturb_waypoints(waypoints, bounds, seed=3)
    converted = perturb_waypoints(waypoints * scale + offset, converted_bounds, seed=3)
    assert base.shape == waypoints.shape
    assert np.any(base[:, 1] != waypoints[:, 1])
    assert np.all((base >= bounds[:, 0]) & (base <= bounds[:, 1]))
    np.testing.assert_array_equal(base[:, 2], waypoints[:, 2])
    np.testing.assert_allclose(converted, base * scale + offset, atol=1e-14, rtol=0)

# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Synthetic strength ratios and load bracketing with no optimizer execution."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from movement_optimizer import trajectory
from movement_optimizer.models import BodyModel
from movement_optimizer.strength import (
    HillTorqueModel,
    JointTorqueSet,
    compute_max_load,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _joints() -> JointTorqueSet:
    return JointTorqueSet(
        ("wrist", "shoulder"),
        {"shoulder": 12.0, "wrist": 4.0},
        {"shoulder": 0.0, "wrist": 0.0},
        v_max=8.0,
    )


def test_hill_factors_multiply_across_angle_and_velocity_axes() -> None:
    """At one width the Gaussian gives 1/e. At half speed the hyperbola gives 1/4."""
    model = HillTorqueModel(
        20.0,
        0.25,
        angle_width=0.5,
        v_max=6.0,
        k_shape=0.5,
        ecc_factor=4.0,
        max_ecc_ratio=1.5,
    )
    angles = np.array([[-0.25], [0.25], [0.75]])
    # Braking at speed 3 gives 13/7 before the 1.5 cap, shortening at 6 gives zero.
    rates = np.array([0.0, 3.0, -3.0, 6.0])
    expected = np.outer([1 / np.e, 1, 1 / np.e], [20.0, 5.0, 30.0, 0.0])
    available = model.available_torque(angles, rates, torque_sign=1.0)
    assert available.shape == (3, 4)
    np.testing.assert_allclose(available, expected, atol=1e-13, rtol=0)


def test_peak_depends_on_capacity_and_contraction_direction() -> None:
    """Use the requested sign per sample and the specified joint order."""
    joints = _joints()
    angles = np.zeros((3, 2))
    rates = np.array([[0.0, 0.0], [-4.0, 4.0], [4.0, -4.0]])
    torque = np.array([[1.0, 9.0], [-1.0, -1.0], [-0.25, -0.5]])
    # At speed 4 the factors are 4/24 for shortening and 2.2/17 for braking.
    expected = [[1 / 4, 9 / 12], [6 / 4, 17 / 26.4], [0.25 * 17 / 8.8, 3 / 12]]
    ratios = joints.torque_utilization(angles, rates, torque)
    np.testing.assert_allclose(ratios, expected, atol=1e-13, rtol=0)
    time_index, name, peak = joints.find_sticking_point(angles, rates, torque)
    assert (time_index, name) == (1, "wrist")
    assert peak == pytest.approx(1.5)
    joints.set_max_torque("wrist", 8.0)
    updated = joints.torque_utilization(angles, rates, torque)
    np.testing.assert_allclose(updated, ratios / [2, 1], atol=1e-13, rtol=0)


@pytest.mark.parametrize(("via_present", "limit"), [(False, 4.0), (True, 3.2)])
def test_load_search_retains_feasible_metadata(via_present: bool, limit: float) -> None:
    """Bracket both an exact midpoint and a cutoff between representable trials."""
    body = BodyModel()
    joints = _joints()
    joints.set_max_torque("wrist", limit)
    zero = np.zeros((2, 2))
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    via = np.array([0.25, -0.5]) if via_present else None
    tolerance = 0.125
    with patch.object(trajectory, "TrajectoryOptimizer", autospec=True) as constructor:
        stub = constructor.return_value

        def config(subject: BodyModel, load: float) -> tuple[object, ...]:
            assert subject is body
            # Below the failed midpoint, peak wrist torque equals the load.
            trial = SimpleNamespace(success=False)
            if load < 8:
                torques = load * np.array([[-0.25, 1.5], [-1.0, 0.5]])
                trial = SimpleNamespace(success=True, q=zero, qd=zero, torques=torques)
            stub.optimize.return_value = trial
            inputs = (object(), zero[0], zero[1], bounds)
            return (*inputs, via) if via_present else inputs

        load, index, name, peak = compute_max_load(
            config,
            body,
            joints,
            "synthetic",
            load_range=(0.0, 16.0),
            tol=tolerance,
            n_eval=2,
        )
        assert 0 <= limit - load < tolerance
        assert (index, name) == (1, "wrist")
        assert peak == pytest.approx(load / limit)
        options = constructor.call_args.kwargs
        assert options["q_via"] is via and options["n_eval"] == 2


def test_missing_joint_parameters_name_the_incomplete_mapping() -> None:
    """Reject a missing model entry before indexing a torque trajectory."""
    names = ("wrist", "shoulder")
    complete = {"wrist": 1.0, "shoulder": 2.0}
    with pytest.raises(ValueError, match="max_torques"):
        JointTorqueSet(names, {"wrist": 1.0}, complete)
    with pytest.raises(ValueError, match="optimal_angles"):
        JointTorqueSet(names, complete, {"shoulder": 2.0})
    with pytest.raises(ValueError, match="elbow"):
        _joints().get_max_torque("elbow")


@pytest.mark.parametrize("tolerance", [0.0, -0.5])
def test_invalid_load_tolerance_rejected_before_trials(tolerance: float) -> None:
    """A nonpositive binary search tolerance cannot guarantee termination."""

    def forbidden(*args: object) -> None:
        pytest.fail("A trial was started for an invalid tolerance")

    with pytest.raises(ValueError, match="tolerance"):
        compute_max_load(forbidden, BodyModel(), _joints(), "synthetic", tol=tolerance)

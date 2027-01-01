# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Independent world-frame and mass-moment checks for synthetic poses."""

from __future__ import annotations

import numpy as np
import pytest

from movement_optimizer.models import (
    Bilateral3DModel,
    Bilateral3DPose,
    BodyModel,
    LagrangianDynamics,
    make_bench_press_config,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.mark.parametrize("direction", [-1, 1])
def test_clubhead_quarter_turn_is_about_positive_world_y(direction: int) -> None:
    """The distal +z axis turns to signed x and +y stays fixed."""
    body = BodyModel(abduction_angle=60.0)
    model = LagrangianDynamics(body, body.m_squat, body.I_squat, 0.0)
    # Shin forward, thigh vertical, distal link horizontal. Only legs project.
    shin, thigh, torso = body.L
    pose = model.clubhead_pose(np.array([np.pi / 2, 0.0, direction * np.pi / 2]))
    expected = [
        [0, 0, direction, shin / 2 + direction * torso],
        [0, 1, 0, 0],
        [-direction, 0, 0, thigh / 2],
        [0, 0, 0, 1],
    ]
    np.testing.assert_allclose(pose, expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize(
    "rates",
    [(0.6, -0.2, 0.45), (0.0, 0.3, 0.0), (-0.5, 0.1, -0.7)],
)
def test_twist_differentiates_world_pose(rates: tuple[float, float, float]) -> None:
    """Check m/s and rad/s independently using a central difference in time."""
    body = BodyModel(abduction_angle=30.0)
    model = LagrangianDynamics(body, body.m_squat, body.I_squat, 0.0)
    angles = np.array([0.22, -0.4, 0.63])
    velocity = np.array(rates)
    step_s = np.cbrt(np.finfo(float).eps)  # Balance truncation and round-off.
    delta = step_s * velocity
    forward = model.clubhead_pose(angles + delta)
    backward = model.clubhead_pose(angles - delta)
    derivative = (forward - backward) / (2 * step_s)
    rotation = model.clubhead_pose(angles)[:3, :3]
    twist = model.clubhead_twist(angles, velocity)
    assert twist.shape == (6,)
    np.testing.assert_allclose(twist[:3], [0, rates[2], 0], atol=1e-14, rtol=0)
    np.testing.assert_allclose(twist[3:], derivative[:3, 3], atol=1e-9, rtol=0)
    # Each basis vector u rotates with du/dt = omega cross u.
    np.testing.assert_allclose(
        np.cross(twist[:3], rotation.T), derivative[:3, :3].T, atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("width", [None, 0.0, 0.34])
def test_asymmetric_stance_and_independent_torso(width: float | None) -> None:
    """Distinguish left from right and absolute angles from joint increments."""
    body = BodyModel(abduction_angle=30.0)
    model = Bilateral3DModel(body, stance_width_m=width)
    # At 30 degrees the full abduction chord is one unprojected thigh.
    half = (body.L[1] if width is None else width) / 2
    shin, thigh = body.L[:2] * (np.sqrt(3) / 2)
    turn = np.pi / 2
    pose = Bilateral3DPose((turn, 0.0, 0.2), (0.0, -turn, -0.4), torso=turn)
    points = model.forward_kinematics(pose)
    pelvis = np.array([(shin - thigh) / 2, 0, (thigh + shin) / 2])
    expected = {
        "left_ankle": [0, half, 0],
        "left_knee": [shin, half, 0],
        "left_hip": [shin, half, thigh],
        "right_ankle": [0, -half, 0],
        "right_knee": [0, -half, shin],
        "right_hip": [-thigh, -half, shin],
        "pelvis": pelvis,
        "shoulder": pelvis + np.array([body.L[2], 0, 0]),
    }
    for name, xyz in expected.items():
        np.testing.assert_allclose(points[name], xyz, atol=1e-14, rtol=0, err_msg=name)


def test_rotating_offset_contributes_its_mass_fraction_to_com() -> None:
    """A local backward and downward offset rotates with the distal link."""
    depth, height, load = 0.04, 0.07, 6.0
    body = BodyModel(squat_bar_depth=depth, squat_bar_height=height)
    model = LagrangianDynamics(body, body.m_squat, body.I_squat, load)
    angles = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2]])
    shin, thigh, torso = body.L
    tilted_bar = np.array([torso - height, shin + thigh + depth])
    # Subtract unloaded first moments to isolate both offset components.
    mass = body.body_mass
    loaded = model.com_position(angles[1], "full_squat", load)
    unloaded = model.com_position(angles[1], "full_squat", 0.0)
    moment = (mass + load) * loaded - mass * unloaded
    np.testing.assert_allclose(moment, load * tilted_bar, atol=1e-12, rtol=0)
    # Use a reversed view to exercise row order and non-contiguous input.
    batch = model.com_x_batch(angles[::-1], "full_squat", load)
    feet = body.m_feet * body.foot_com_x
    trunk = body.m_squat[2] * body.d[2]
    load_moment = load * np.array([tilted_bar[0], -depth])
    expected_x = (feet + np.array([trunk, 0]) + load_moment) / (mass + load)
    assert batch.shape == (2,)
    np.testing.assert_allclose(batch, expected_x, atol=1e-14, rtol=0)


@pytest.mark.parametrize(
    ("mode", "arm_lengths"),
    [("deadlift", -1), ("clean", 0), ("clean_and_jerk", 0), ("snatch", 1)],
)
def test_distal_height_uses_vertical_arm_offset(mode: str, arm_lengths: int) -> None:
    """An overhead or hanging load stays vertical even with a tilted torso."""
    body = BodyModel()
    model = LagrangianDynamics(body, body.m_deadlift, body.I_deadlift, 0.0)
    angle = np.array([0.0, 0.0, np.pi / 2])
    expected = [body.L[2], np.sum(body.L[:2]) + arm_lengths * body.L_arm]
    actual = model.bar_position(angle, mode)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


def test_arm_geometry_places_the_load_at_the_hand() -> None:
    """The shoulder is the origin for this geometry, the hand is the tip."""
    model, *_ = make_bench_press_config(BodyModel(), 0.0)
    upper, forearm, hand = model.segment_lengths
    bar = model.bar_position(np.array([np.pi / 2, 0.0, 0.0]), "bench_press")
    np.testing.assert_allclose(bar, [upper, forearm + hand], atol=1e-14, rtol=0)

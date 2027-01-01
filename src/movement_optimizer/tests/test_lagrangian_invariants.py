# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Virtual work and balance oracles for the three absolute segment angles."""

from __future__ import annotations

import numpy as np
import pytest

from movement_optimizer.constants import JOINT_LIMITS, JOINT_NAMES
from movement_optimizer.models import BodyModel, LagrangianDynamics, balance_pose
from movement_optimizer.models.lagrangian_batch import (
    batch_coriolis_torques,
    batch_gravity_torques,
    batch_inertia_torques,
    numpy_inverse_dynamics_batch,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.mark.parametrize("supine", [False, True])
def test_batch_torques_from_cartesian_virtual_work(supine: bool) -> None:
    """Project Cartesian forces with the tip Jacobian for each sample."""
    # A point mass of 2 on links of length 1, 2, 3, plus independent rotary
    # inertias 1, 2, 3. Gravity magnitude 5 keeps the coefficients integral.
    lengths = np.array([1.0, 2.0, 3.0])
    spin = np.array([1.0, 2.0, 3.0])
    diagonal = dict(M00=3.0, M11=10.0, M22=21.0)  # spin + mass * length**2
    coupling = dict(a01=4.0, a02=6.0, a12=12.0)  # mass * length_i * length_j
    gravity = dict(g0=10.0, g1=20.0, g2=30.0)
    angles = np.array([[0.0, np.pi / 2, -np.pi / 2], [0.3, -0.6, 0.4]])
    rates = np.array([[0.2, -0.5, 0.8], [-0.3, 0.6, 0.4]])
    accel = np.array([[-0.1, 0.3, 0.6], [0.25, -0.45, 0.8]])
    radial = lengths[:, None] * np.stack((np.sin(angles), np.cos(angles)), axis=-1)
    tangent = radial[..., ::-1] * [1, -1]
    tangential = np.einsum("ni,nij->nj", accel, tangent)
    centripetal = -np.einsum("ni,nij->nj", rates**2, radial)
    inertia = spin * accel + 2 * np.einsum("nij,nj->ni", tangent, tangential)
    velocity = 2 * np.einsum("nij,nj->ni", tangent, centripetal)
    weight = tangent @ np.array([10, 0] if supine else [0, -10])

    differences = angles[:, [0, 0, 1]] - angles[:, [1, 2, 2]]
    cos01, cos02, cos12 = np.cos(differences).T
    sin01, sin02, sin12 = np.sin(differences).T
    inertial = batch_inertia_torques(accel, cos01, cos02, cos12, **diagonal, **coupling)
    coriolis = batch_coriolis_torques(rates, sin01, sin02, sin12, **coupling)
    static = batch_gravity_torques(angles, **gravity, supine=supine)
    total = numpy_inverse_dynamics_batch(
        angles, rates, accel, **diagonal, **coupling, **gravity, supine=supine
    )
    for actual, expected in (
        (inertial, inertia),
        (coriolis, velocity),
        (static, weight),
        (total, inertia + velocity + weight),
    ):
        assert actual.shape == (2, 3)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("joint", [0, 1, 2], ids=JOINT_NAMES)
def test_balance_single_rotating_link_or_nearest_limit(joint: int) -> None:
    """Solve the first moment analytically and exercise the unreachable knee target."""
    body = BodyModel()
    model = LagrangianDynamics(body, body.m_squat, body.I_squat, 0.0)
    # With every other link vertical, only this link's COM and the translated
    # distal masses move horizontally. The feet already sit at mid-support.
    moving = body.m_squat[joint] * body.d[joint]
    distal = body.m_squat[joint + 1 :].sum() * body.L[joint]
    required = body.inner_center * (body.body_mass - body.m_feet)
    root = np.arcsin(required / (moving + distal))
    upper = JOINT_LIMITS[JOINT_NAMES[joint]][1]
    expected = np.zeros(3)
    expected[joint] = min(root, upper)
    initial = np.zeros(3)
    initial.flags.writeable = False
    result = balance_pose(model, initial, "squat", 0.0, adjust_joint=joint)
    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=0)
    if root <= upper:
        center = model.com_position(result)[0]
        assert center == pytest.approx(body.inner_center, abs=1e-6)
    else:
        assert result[joint] == upper


def test_balance_finds_the_first_of_two_interior_roots() -> None:
    """The hip interval contains two solutions with equal-sign end residuals."""
    body = BodyModel()
    model = LagrangianDynamics(body, body.m_squat, body.I_squat, 0.0)
    # Choose the knee moment so sin(hip) must equal sin(75 degrees).
    # Both 75 and 105 degrees work, and neither bound brackets them alone.
    first = np.deg2rad(75.0)
    target = body.inner_center * (body.body_mass - body.m_feet)
    torso = body.m_squat[2] * body.d[2]
    knee = body.m_squat[1] * body.d[1] + body.m_squat[2] * body.L[1]
    angle = np.arcsin((target - torso * np.sin(first)) / knee)
    initial = np.array([0.0, angle, 0.0])
    result = balance_pose(model, initial, "squat", 0.0)
    np.testing.assert_allclose(result, [0, angle, first], atol=1e-6, rtol=0)

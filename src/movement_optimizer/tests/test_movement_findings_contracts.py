"""Regression contracts for the movement_optimizer handoff findings (1256)."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from movement_optimizer import trajectory
from movement_optimizer.exercises import make_gait_config
from movement_optimizer.models import BodyModel, ChainGeometry, LagrangianDynamics, balance_pose
from movement_optimizer.strength import HillTorqueModel, JointTorqueSet, compute_max_load

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _zero_rust_module() -> ModuleType:
    """Fake accelerator returning zeros, standing in for the upright-only kernel."""
    module = ModuleType("movement_optimizer_core")
    module.inverse_dynamics_batch_rs = lambda q, qd, qdd, *a: np.zeros_like(
        np.asarray(q, dtype=float)
    )  # type: ignore[attr-defined]
    return module


def test_supine_batch_ignores_upright_only_rust_kernel() -> None:
    """Supine gravity needs the NumPy path; the Rust kernel has no orientation flag."""
    body = BodyModel(60.0, 1.6)
    lengths = np.array([0.20, 0.30, 0.50])
    geometry = ChainGeometry(lengths, lengths / 2, ["base", "hinge", "grip", "clubhead"])
    model = LagrangianDynamics(body, np.ones(3), np.ones(3), 0.0, geometry, supine=True)
    zero = np.zeros(3)
    row = zero[None, :]
    with patch.dict(sys.modules, {"movement_optimizer_core": _zero_rust_module()}):
        batch = model.inverse_dynamics_batch(row, row, row)[0]
    assert batch == pytest.approx(model.inverse_dynamics(zero, zero, zero))


def test_named_distal_tip_pose_carries_translation() -> None:
    """clubhead_pose must resolve the configured distal joint name, not 'shoulder'."""
    body = BodyModel(60.0, 1.6)
    lengths = np.array([0.20, 0.30, 0.50])
    geometry = ChainGeometry(lengths, lengths / 2, ["base", "hinge", "grip", "clubhead"])
    model = LagrangianDynamics(body, np.ones(3), np.ones(3), 0.0, geometry, supine=True)
    pose = model.clubhead_pose(np.zeros(3))
    fk = model.forward_kinematics(np.zeros(3))["clubhead"]
    assert pose[:3, 3] == pytest.approx([fk[0], 0.0, fk[1]])
    assert pose[:3, 3][2] == pytest.approx(1.0)


def test_gait_com_matches_independent_first_moment() -> None:
    """Gait COM must not add arm mass already carried by the third segment."""
    body = BodyModel(60.0, 1.6)
    gait = make_gait_config(body)[0]
    q = np.array([0.25, 0.0, 0.0])
    moment = body.m_feet * body.foot_com_x + np.sin(q[0]) * (
        body.m_squat[0] * body.d[0] + (body.m_squat[1] + body.m_squat[2]) * body.L[0]
    )
    expected = moment / body.body_mass
    assert gait.com_position(q, "gait")[0] == pytest.approx(expected)
    assert gait.com_x_batch(q[None, :], "gait")[0] == pytest.approx(expected)


def test_balance_pose_accepts_integer_pose() -> None:
    """An integer-dtype pose must not truncate the balance correction to zero."""
    body = BodyModel(60.0, 1.6)
    upright = LagrangianDynamics(body, body.m_squat, body.I_squat, 0.0)
    result = balance_pose(upright, np.zeros(3, dtype=int), "squat", 0.0, adjust_joint=0)
    assert result[0] != 0.0
    assert upright.com_position(result)[0] - body.inner_center == pytest.approx(0.0, abs=1e-6)


def test_progress_report_improvement_is_over_previous_report() -> None:
    """improvement_pct compares with the previous report; history is complete."""
    reports: list[trajectory.ProgressReport] = []
    tracker = trajectory.ProgressTracker(reports.append)
    tracker.reset()
    for cost in [100.0] * 19 + [80.0] * 20 + [60.0] * 21:
        tracker.record(cost)
    assert [report.cost for report in reports] == [80.0, 60.0, 60.0]
    assert reports[1].improvement_pct == pytest.approx(25.0)
    for _ in range(180):
        tracker.record(60.0)
    assert len(reports[-1].cost_history) == len(tracker.cost_history)


@pytest.mark.parametrize("k_shape", [0.0, -1.0])
def test_hill_model_rejects_nonpositive_k_shape(k_shape: float) -> None:
    """k_shape divides the velocity factor; zero reaches an invalid 0/0."""
    with pytest.raises(ValueError, match="k_shape"):
        HillTorqueModel(10.0, 0.0, k_shape=k_shape)


def test_progress_tracker_zero_previous_cost_does_not_divide() -> None:
    """emit with previous report cost 0 must not raise ZeroDivisionError."""
    reports: list[trajectory.ProgressReport] = []
    tracker = trajectory.ProgressTracker(reports.append)
    tracker.reset()
    tracker.emit(0.0)
    tracker.emit(0.0)
    assert reports[-1].improvement_pct == 0.0


def test_gait_dynamics_retain_arm_mass_as_tip_load() -> None:
    """Gait torques keep arm mass (deadlift pattern), not dropped with m_deadlift."""
    body = BodyModel(60.0, 1.6)
    gait = make_gait_config(body)[0]
    reference = LagrangianDynamics(
        body, body.m_deadlift.copy(), body.I_deadlift.copy(), body.m_arms
    )
    q = np.array([0.25, 0.3, 0.4])
    zero = np.zeros(3)
    assert gait.inverse_dynamics(q, zero, zero) == pytest.approx(
        reference.inverse_dynamics(q, zero, zero)
    )
    assert gait.com_position(q, "gait")[0] == pytest.approx(reference.com_position(q, "gait")[0])


def _max_load_with_limit(
    limit: float, load_range: tuple[float, float], tol: float
) -> tuple[float, int, str, float]:
    body = BodyModel(60.0, 1.6)
    joints = JointTorqueSet(("wrist",), {"wrist": limit}, {"wrist": 0.0})
    zeros = np.zeros((1, 1))
    with patch.object(trajectory, "TrajectoryOptimizer", autospec=True) as fake:

        def config(subject: object, load: float) -> tuple[object, object, object, object]:
            fake.return_value.optimize.return_value = SimpleNamespace(
                success=True, q=zeros, qd=zeros, torques=np.array([[load]])
            )
            return object(), zeros[0], zeros[0], np.array([[-1.0, 1.0]])

        return compute_max_load(config, body, joints, "synthetic", load_range=load_range, tol=tol)


def test_max_load_lower_bound_feasible_is_reported() -> None:
    """If lo itself is feasible, report it instead of the zero sentinel."""
    assert _max_load_with_limit(5.01, (5.0, 6.0), 0.125)[0] == pytest.approx(5.0)
    assert _max_load_with_limit(100.0, (5.0, 5.4), 0.5)[0] == pytest.approx(5.0)


def test_max_load_infeasible_returns_zero_sentinel() -> None:
    """When no load in range is feasible, never report the untested lower bound."""
    body = BodyModel(60.0, 1.6)
    joints = JointTorqueSet(("wrist",), {"wrist": 4.0}, {"wrist": 0.0})
    zeros = np.zeros((1, 1))
    with patch.object(trajectory, "TrajectoryOptimizer", autospec=True) as fake:

        def config(subject: object, load: float) -> tuple[object, object, object, object]:
            fake.return_value.optimize.return_value = SimpleNamespace(
                success=True, q=zeros, qd=zeros, torques=np.array([[load]])
            )
            return object(), zeros[0], zeros[0], np.array([[-1.0, 1.0]])

        result = compute_max_load(
            config, body, joints, "synthetic", load_range=(5.0, 6.0), tol=0.125
        )
    assert result == (0.0, 0, "", 0.0)

"""Frame, scale and coordinate contracts for synthetic retained trajectories."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.figure import Figure

from rate_of_closure.ui.pyqt6 import simulation_scene_renderer as scene
from shared.python.swing_sim.ball_setup import BallSetup

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _toggle(enabled: bool) -> SimpleNamespace:
    return SimpleNamespace(isChecked=lambda: enabled)


@pytest.fixture
def view() -> SimpleNamespace:
    """Use binary-exact sample times and a nonzero impact time."""
    setup = BallSetup()
    run = SimpleNamespace(
        config=SimpleNamespace(ball_setup=setup, ball_position_m=setup.ball_center_m),
        swing_times=np.array([0.0, 0.25, 0.5]),
        swing_positions=np.array([[-2, 0, 0], [-1, 1, 0], [0, 0, 0]]),
        swing_joints=np.empty((3, 0, 3)),
        impact_time_s=0.5,
        flight_times=np.array([0.0, 0.25, 0.5]),
        flight_positions=np.array([[0, 0, 0], [5, 1, -1], [10, 0, -2]]),
    )
    return SimpleNamespace(
        _run=run,
        _time=0.5,
        _axes=Figure().add_subplot(projection="3d"),
        _canvas=Mock(),
        _display=lambda points: points[..., [2, 0, 1]],
        _camera_state=SimpleNamespace(
            target_m=(2, 3, 4), zoom=2, tracking_enabled=True
        ),
        _flight_check=_toggle(True),
        _trail_check=_toggle(True),
        _ball_check=_toggle(True),
        _ground_check=_toggle(False),
        _kinetics_check=_toggle(False),
        _screw_check=_toggle(False),
        _screw_readout=Mock(),
        _wedge_clearance=None,
        _impact_scene=None,
        legend_visible=lambda: False,
    )


def test_flight_clock_starts_at_impact_and_advances_only_to_retained_samples(
    view: SimpleNamespace,
) -> None:
    """Do not show a future sample on either side of a frame boundary."""
    renderer = scene.SimulationSceneRenderer(view, lambda index: f"C{index}")
    axes = view._axes
    axes.view_init(elev=17, azim=-33)
    renderer.draw()
    assert "(swing)" in axes.get_title()
    assert axes.get_xlim() == pytest.approx((2.9, 5.1))
    assert axes.get_zlim() == pytest.approx((2.23, 3.77))
    np.testing.assert_array_equal(
        view._rendered_ball_center_m, view._run.config.ball_position_m
    )

    view._time = 0.749
    renderer.draw()
    assert "(flight)" in axes.get_title()
    assert "ball flight" not in axes.get_legend_handles_labels()[1]

    view._time = 0.75
    renderer.draw()
    lines = {line.get_label(): line.get_data_3d() for line in axes.lines}
    np.testing.assert_array_equal(lines["ball flight"], [[0, -1], [0, 5], [0, 1]])
    np.testing.assert_array_equal(
        lines["clubhead path"], [[0, 0, 0], [-2, -1, 0], [0, 1, 0]]
    )
    assert axes.get_xlim() == pytest.approx((-1.25, 9.25))
    assert axes.get_ylim() == pytest.approx((-3.25, 7.25))
    assert axes.get_zlim() == pytest.approx((0.375, 5.625))
    assert (axes.elev, axes.azim) == (17, -33)


def test_miss_and_empty_scene_clear_stale_ball_and_path(view: SimpleNamespace) -> None:
    """A miss stays in the swing frame and has no implied flight."""
    view._run.flight_positions = np.empty((0, 3))
    view._run.impact_time_s = None
    view._run.impact_outcome = SimpleNamespace(candidate_time_s=0.25)
    view._time = 1.25
    view._camera_state.tracking_enabled = False
    renderer = scene.SimulationSceneRenderer(view, lambda index: f"C{index}")
    renderer.draw()
    assert "no impact" in view._axes.get_title()
    assert "closest approach at 0.250 s" in view._axes.get_title()
    assert view._axes.get_zlim() == pytest.approx((-0.44, 1.1))
    assert view._rendered_ball_center_m is not None
    view._run = None
    renderer.draw()
    assert view._rendered_ball_center_m is None
    assert not view._axes.lines
    view._screw_readout.setVisible.assert_called_with(False)


def test_joint_selection_reuses_the_series_and_preserves_twist_order(
    view: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic series distinguish the selected joint from adjacent entries."""
    view._run.swing_joints = np.zeros((3, 3, 3))
    view._run.swing_joint_ids = ()
    view._joint_motion = None
    view._screw_entity = SimpleNamespace(currentData=lambda: "joint.elbow")
    series = SimpleNamespace(
        joint_ids=("joint.shoulder", "joint.elbow"),
        angular_velocity_rad_s=np.arange(18).reshape(3, 2, 3),
        contribution_velocity_m_s=np.arange(18, 36).reshape(3, 2, 3),
        reconstruction_residual_m_s=np.array([0.0, 0.012, 0.004]),
    )
    analyze = Mock(return_value=series)
    twist = Mock()
    monkeypatch.setattr(scene, "analyze_joint_motion", analyze)
    monkeypatch.setattr(scene, "analyze_twist", twist)
    renderer = scene.SimulationSceneRenderer(view, str)
    label, _, residual = renderer._selected_motion(1)
    assert (label, residual) == ("Elbow Joint", 0.012)
    np.testing.assert_array_equal(twist.call_args.args[0], [9, 10, 11, 27, 28, 29])
    np.testing.assert_array_equal(twist.call_args.args[1], [-1, 1, 0])
    renderer._selected_motion(2)
    analyze.assert_called_once()
    assert analyze.call_args.args[2] == series.joint_ids


def test_extra_joints_receive_stable_identifiers_and_readable_labels() -> None:
    """The generic fourth joint must not alias the wrist."""
    assert scene.fallback_joint_ids(0) == ()
    assert scene.fallback_joint_ids(4) == (
        "joint.shoulder",
        "joint.elbow",
        "joint.wrist",
        "joint.4",
    )
    assert scene.joint_label("joint.lead_hip") == "Lead Hip Joint"


def test_swing_only_data_stops_at_impact_even_when_the_flight_path_is_hidden(
    view: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clock controls the active phase independently of layer visibility."""
    view._flight_check = _toggle(False)
    view._kinetics_check = _toggle(True)
    view._impact_check = _toggle(True)
    view._impact_scene = object()
    view._wedge_clearance = object()
    view.impact_visible_layers = lambda: ("contact",)
    view._kinetics = None
    data = Mock(return_value=Mock(spec=scene.KineticsSeries))
    frame = Mock(
        return_value=SimpleNamespace(
            arcs=(("torque", np.array([[1, 2, 3], [4, 5, 6]])),),
            arrows=(("force", np.zeros(3), np.array([0, 1, 0])),),
        )
    )
    contact, clearance = Mock(), Mock()
    monkeypatch.setattr(scene, "kinetics_for_presentation", data)
    monkeypatch.setattr(scene, "overlay_frame", frame)
    monkeypatch.setattr(scene, "draw_impact_scene_3d", contact)
    monkeypatch.setattr(scene, "draw_wedge_ground_overlay_3d", clearance)
    renderer = scene.SimulationSceneRenderer(view, lambda index: f"C{index}")
    renderer.draw()
    lines = {line.get_label(): line.get_data_3d() for line in view._axes.lines}
    np.testing.assert_array_equal(lines["torque"], [[3, 6], [1, 4], [2, 5]])
    assert clearance.call_args.args[2] == 0.5
    assert contact.call_args.args[-1] == ("contact",)
    view._time = 0.75
    renderer.draw()
    assert "(flight)" in view._axes.get_title()
    assert "torque" not in view._axes.get_legend_handles_labels()[1]
    frame.assert_called_once_with(data.return_value, 2)
    contact.assert_called_once()
    clearance.assert_called_once()

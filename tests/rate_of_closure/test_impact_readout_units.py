"""Unit and availability contracts for retained impact readouts."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rate_of_closure.simulation import ImpactKinematicSnapshot, SimulationRun
from rate_of_closure.ui import impact_kinematics_presentation as readout
from shared.python.golf_club._wedge_delivery_metrics import (
    LinearVelocityWaterfall,
    LinearWaterfallStep,
    WedgeDeliveryMetrics,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def snapshot() -> Mock:
    """Use distinct component values so a frame or axis swap is detectable."""
    return Mock(
        spec=ImpactKinematicSnapshot,
        event_time_s=0.125,
        event_label="Closest Approach",
        geometry_basis="Synthetic frame",
        model_limitations="Sample only",
        analysis=SimpleNamespace(
            total_aoa_deg=-4.25,
            without_shaft_aoa_deg=-3.0,
            shaft_counterfactual_aoa_delta_deg=-1.25,
            shaft_rotation_velocity_mps=(1.0, -0.125, 0.75),
            shaft_rotation_rate_rad_s=-math.pi,
            face_normal_3d_rate_rad_s=math.pi / 2,
            leading_edge_relative_arc_heading_rate_rad_s=None,
            screw_axis=SimpleNamespace(contact_distance_m=0.0123),
        ),
        face_center_dplane=SimpleNamespace(
            spin_loft_3d_deg=38.5,
            planar_spin_loft_deg=38.0,
            spin_loft_residual_deg=0.5,
            dplane_tilt_deg=-3.75,
        ),
    )


def test_contact_rates_and_vertical_velocity_use_different_units(
    snapshot: Mock,
) -> None:
    """Angular rates are degrees per second and the vertical velocity is y."""
    html = readout.format_impact_kinematics(snapshot)
    assert "Closest Approach Kinematics</b> at 0.125 s" in html
    assert "Shaft Rotation Rate:</b> -180.0 °/s" in html
    assert "Face-Normal 3D Rate:</b> 90.0 °/s" in html
    assert "Leading Edge vs Arc Rate:</b> Unavailable" in html
    assert "Shaft-Induced Vertical Velocity:</b> -0.125 m/s" in html
    assert "Contact-to-Screw-Axis Distance:</b> 0.0123 m" in html
    assert "3D Minus Planar Residual:</b> 0.50 °" in html


def test_summary_and_details_preserve_missing_data(
    snapshot: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing or non-finite values must remain distinct from measured zero."""
    snapshot.analysis.screw_axis = None
    snapshot.analysis.total_aoa_deg = math.nan
    snapshot.face_center_dplane.dplane_tilt_deg = -math.inf
    snapshot.face_center_dplane.spin_loft_3d_deg = 0.0
    monkeypatch.setattr(readout, "impact_kinematics_for_run", lambda run: snapshot)
    details = readout.format_impact_kinematics(snapshot)
    summary = readout.format_simulation_key_metrics(Mock(spec=SimulationRun))
    assert "Contact-to-Screw-Axis Distance:</b> Unavailable" in details
    assert "Contact-Point AoA:</b> Unavailable" in details
    assert "Contact AoA:</b> Unavailable" in summary
    assert "D-plane tilt:</b> Unavailable" in summary
    assert "Face-center spin loft:</b> 0.00 °" in summary
    assert "Shaft contribution:</b> -1.25 °" in summary
    assert "Run a simulation" in readout.format_simulation_key_metrics(None)


def test_invalid_clearance_preserves_contact_and_omits_delivery(
    snapshot: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed optional layer must leave the inspection event readable."""
    run = Mock(spec=SimulationRun)
    error = Mock(side_effect=ValueError("sole & face disagree"))
    delivery = Mock()
    monkeypatch.setattr(readout, "impact_kinematics_for_run", lambda run: snapshot)
    monkeypatch.setattr(readout, "simulation_ground_clearance_snapshot", error)
    monkeypatch.setattr(readout, "simulation_wedge_delivery_metrics", delivery)
    assert readout.ground_clearance_snapshot_for_scene(None) is None
    error.assert_not_called()
    assert readout.ground_clearance_snapshot_for_scene(run) is None
    html = readout.format_simulation_engineering_readout(run)
    assert "Contact-Point AoA:</b> -4.25 °" in html
    assert "Unavailable — sole &amp; face disagree" in html
    delivery.assert_not_called()


@pytest.mark.parametrize("first_contact", [True, False])
def test_unavailable_delivery_keeps_valid_ground_evidence(
    first_contact: bool, snapshot: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clearance sequence is independent of optional delivery metrics."""
    contact = SimpleNamespace(feature=SimpleNamespace(value="leading_edge"), time_s=0.2)
    ground = SimpleNamespace(
        analysis=SimpleNamespace(
            first_ground_contact=contact if first_contact else None,
            leading_edge_clearance_at_ball_m=0.0025,
            sole_entry_margin_m=-0.001,
            ground_after_ball_time_margin_s=0.075 if first_contact else None,
            delivered_bounce_deg_at_ball=12.0,
            path_projected_effective_bounce_deg_at_ball=None,
            bounce_utilization_margin_deg=3.0,
            sequence=SimpleNamespace(value="ball_first"),
        ),
        parameters=SimpleNamespace(
            provenance=SimpleNamespace(uncertainty_note="A & B")
        ),
        model_limitations="Synthetic",
    )
    monkeypatch.setattr(readout, "impact_kinematics_for_run", lambda run: snapshot)
    monkeypatch.setattr(
        readout, "simulation_ground_clearance_snapshot", lambda run: ground
    )
    monkeypatch.setattr(
        readout, "simulation_wedge_delivery_metrics", Mock(side_effect=ValueError)
    )
    html = readout.format_simulation_engineering_readout(Mock(spec=SimulationRun))
    expected = "Leading Edge at 0.2000 s" if first_contact else "No Ground Contact"
    assert f"First Ground Contact:</b> {expected}" in html
    assert "Sole-Entry Margin:</b> -0.0010 m" in html
    assert "Leading-Edge Clearance at Ball:</b> 0.0025 m" in html
    assert "Wedge Geometry:</b> A &amp; B" in html
    assert "Wedge Delivery Metrics" not in html


def _step(downrange: float, vertical: float, lateral: float) -> LinearWaterfallStep:
    return LinearWaterfallStep(
        "step",
        "Step",
        downrange,
        vertical,
        lateral,
        math.hypot(downrange, vertical, lateral),
        "Synthetic",
    )


def test_delivery_vectors_keep_axis_order_and_rates_keep_input_units() -> None:
    """LE angular rate is already in degrees per second, unlike shaft rate."""
    waterfall = LinearVelocityWaterfall(
        base_axis=_step(10, -3, 1),
        shaft_rotation=_step(0, 2, -1),
        other_rotation=_step(1, 0, 2),
        total_contact=_step(11, -1, 2),
        total_aoa_deg=-5.1,
        without_shaft_aoa_deg=-15.2,
        shaft_counterfactual_aoa_delta_deg=10.1,
        without_other_aoa_deg=None,
        other_counterfactual_aoa_delta_deg=None,
        shaft_shapley_aoa_deg=10.6,
        other_shapley_aoa_deg=None,
    )
    metrics = Mock(
        spec=WedgeDeliveryMetrics,
        waterfall=waterfall,
        le_downrange_rate_mps=3,
        le_vertical_rate_mps=-4,
        le_lateral_rate_mps=0,
        le_total_speed_mps=5,
        le_3d_angular_rate_dps=90,
        dynamic_loft_deg=27,
        dynamic_lie_deg=45,
        dynamic_face_angle_deg=None,
        delivered_bounce_deg=5,
        low_point_world_m=(0.25, -0.004, 0.5),
    )
    html = readout.format_wedge_delivery_metrics(metrics)
    assert "LE Vertical Rate:</b> -4.00 m/s" in html
    assert "LE 3D Rate:</b> 90.0 °/s" in html
    assert "Shaft Rotation:</b> (0.00, 2.00, -1.00) m/s" in html
    assert "Total Contact:</b> (11.00, -1.00, 2.00) m/s" in html
    assert "Low Point:</b> (0.250, -0.004, 0.500) m" in html
    assert "Shaft AoA Δ:</b> 10.10 °" in html
    assert "Shaft Shapley AoA:</b> 10.60 °" in html
    metrics.low_point_world_m = None
    assert "Low Point:</b> Unavailable" in readout.format_wedge_delivery_metrics(
        metrics
    )


def test_delivery_uses_one_inspection_time_and_the_matching_low_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep all numerical routines outside the presentation adapter test."""
    run = Mock(spec=SimulationRun, inspection_time_s=0.375)
    run.config = SimpleNamespace(club="fixture")
    run.swing_times = (0.25, 0.5)
    run.swing_poses = ("before", "after")
    run.swing_twists = ("slow", "fast")
    low_point = (0.2, -0.003, 0.1)
    ground = SimpleNamespace(analysis=SimpleNamespace(low_point_world_m=low_point))
    parameters = Mock(return_value=None)
    clearance = Mock(return_value=ground)
    pose, twist, delivery = Mock(), Mock(), Mock()
    monkeypatch.setattr(readout, "representative_wedge_parameters_for_club", parameters)
    monkeypatch.setattr(readout, "ground_clearance_for_run", clearance)
    monkeypatch.setattr(readout, "interpolated_pose", pose)
    monkeypatch.setattr(readout, "interpolated_twist", twist)
    monkeypatch.setattr(readout, "compute_wedge_delivery_metrics", delivery)
    assert readout.simulation_ground_clearance_snapshot(run) is None
    assert readout.simulation_wedge_delivery_metrics(run) is None
    pose.assert_not_called()
    clearance.assert_not_called()
    parameters.return_value = object()
    assert readout.simulation_wedge_delivery_metrics(run) is delivery.return_value
    pose.assert_called_once_with(run.swing_times, run.swing_poses, 0.375)
    twist.assert_called_once_with(run.swing_times, run.swing_twists, 0.375)
    assert clearance.call_args.args[2].frame_id == "app_frame:x_target,y_up,z_right"
    delivery.assert_called_once_with(
        parameters=parameters.return_value,
        pose=pose.return_value,
        twist=twist.return_value,
        low_point_world_m=low_point,
    )

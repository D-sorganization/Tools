"""Signed SI examples for the identities in GOLF_CLUB_WEDGE_KINEMATICS.md."""

from dataclasses import replace
from math import atan, degrees, sqrt
from typing import Any

import pytest

from shared.python.golf_club import WedgeKinematicState, analyze_wedge_kinematics

pytestmark = [pytest.mark.unit, pytest.mark.contract]

_ZERO = (0.0, 0.0, 0.0)
_UP = (0.0, 0.0, 1.0)
# Synthetic z-up frame. The 50 mm x lever converts 20 rad/s into 1 m/s.
_STATE = WedgeKinematicState(
    frame_id="synthetic_z_up",
    reference_position_m=_ZERO,
    reference_velocity_mps=(1.0, 0.0, 0.0),
    angular_velocity_rad_s=(0.0, 20.0, 0.0),
    shaft_axis_point_m=_ZERO,
    shaft_axis_unit=(0.0, 1.0, 0.0),
    contact_point_m=(0.05, 0.0, 0.0),
    face_normal_unit=(1.0, 0.0, 0.0),
    leading_edge_tangent_unit=(0.0, 1.0, 0.0),
    ground_up_unit=_UP,
    arc_tangent_unit=(1.0, 0.0, 0.0),
    arc_tangent_rate_per_s=_ZERO,
)


@pytest.mark.parametrize("axis_sign", [1, -1])
def test_helical_motion_about_offset_line(axis_sign: int) -> None:
    """Reversing the shaft's direction label changes only its signed spin."""
    # The datum descends axially at 0.5 m/s. Rotation about +z takes a
    # (30, 40) mm radius into a (-0.4, 0.3) m/s planar velocity.
    datum = (0.03, -0.04, 0.25)
    state = replace(
        _STATE,
        reference_position_m=datum,
        reference_velocity_mps=(0.0, 0.0, -0.5),
        angular_velocity_rad_s=(0.0, 0.0, 10.0),
        shaft_axis_point_m=datum,
        shaft_axis_unit=(0.0, 0.0, axis_sign),
        contact_point_m=(0.06, 0.0, 0.27),
        arc_tangent_rate_per_s=(0.0, -2.0, 0.0),
    )
    result = analyze_wedge_kinematics(state)
    screw = result.screw_axis
    assert screw is not None
    assert screw.point_nearest_origin_m == pytest.approx((0.03, -0.04, 0.0))
    assert screw.direction_unit == pytest.approx(_UP)
    assert screw.pitch_m_per_rad == pytest.approx(-0.05)
    assert screw.contact_distance_m == pytest.approx(0.05)
    assert result.shaft_rotation_rate_rad_s == pytest.approx(axis_sign * 10)
    assert result.shaft_rotation_velocity_mps == pytest.approx((-0.4, 0.3, 0))
    assert result.contact_velocity_mps == pytest.approx((-0.4, 0.3, -0.5))
    assert result.total_aoa_deg == pytest.approx(-45.0)
    assert result.leading_edge_relative_arc_heading_rate_rad_s == pytest.approx(12)
    # Removing all spin leaves a vertical velocity with no horizontal direction.
    assert result.without_shaft_aoa_deg is None
    assert result.shaft_counterfactual_aoa_delta_deg is None
    assert result.shaft_shapley_aoa_deg is None
    assert result.non_shaft_shapley_aoa_deg is None


def test_shapley_averages_both_orders_of_rotation() -> None:
    """The order matters when one component changes horizontal speed."""
    state = replace(_STATE, angular_velocity_rad_s=(0.0, 20.0, 20.0))
    result = analyze_wedge_kinematics(state)

    # About y gives -z at 1 m/s, about z gives +y at 1 m/s.
    # Starting from +x, shaft first changes AoA by -45 degrees.
    # Shaft last changes it from level to a 1-in-sqrt(2) descent.
    descent_deg = -degrees(atan(1 / sqrt(2)))
    assert result.without_shaft_velocity_mps == pytest.approx((1, 1, 0))
    assert result.contact_velocity_mps == pytest.approx((1, 1, -1))
    assert result.total_aoa_deg == pytest.approx(descent_deg)
    assert result.shaft_counterfactual_aoa_delta_deg == pytest.approx(descent_deg)
    assert result.shaft_shapley_aoa_deg == pytest.approx((descent_deg - 45) / 2)
    assert result.non_shaft_shapley_aoa_deg == pytest.approx((descent_deg + 45) / 2)


@pytest.mark.parametrize("rise, share", [(0.5, 2.0), (1.5, -2.0), (1.0, None)])
def test_opposing_vertical_terms_are_not_clipped(
    rise: float, share: float | None
) -> None:
    """A downward 1 m/s spin contribution can dominate or cancel upward motion."""
    state = replace(_STATE, reference_velocity_mps=(1.0, 0.0, rise))
    result = analyze_wedge_kinematics(state)
    assert result.contact_velocity_mps == pytest.approx((1, 0, rise - 1))
    if share is None:
        assert result.shaft_vertical_velocity_share is None
        assert result.total_aoa_deg == pytest.approx(0.0)
    else:
        assert result.shaft_vertical_velocity_share == pytest.approx(share)


def test_tilted_edge_heading_is_signed_and_distinct_from_3d_rate() -> None:
    """The horizontal projection of the edge has length 0.6."""
    state = replace(_STATE, leading_edge_tangent_unit=(0.0, 0.6, 0.8))
    result = analyze_wedge_kinematics(state)
    # Spin about +y moves the edge toward +x at 20 * 0.8 per second.
    # From +y this is clockwise about +z, at a projected radius of 0.6.
    assert result.leading_edge_rate_per_s == pytest.approx((16, 0, 0))
    assert result.leading_edge_3d_rate_rad_s == pytest.approx(16)
    assert result.leading_edge_ground_heading_rate_rad_s == pytest.approx(-16 / 0.6)


def test_vertical_edge_has_3d_motion_but_no_heading() -> None:
    """A vertical edge makes its own and relative headings undefined."""
    result = analyze_wedge_kinematics(replace(_STATE, leading_edge_tangent_unit=_UP))
    assert result.leading_edge_ground_heading_rate_rad_s is None
    assert result.arc_ground_heading_rate_rad_s == 0.0
    assert result.leading_edge_relative_arc_heading_rate_rad_s is None
    assert result.leading_edge_rate_per_s == pytest.approx((20, 0, 0))
    assert result.leading_edge_3d_rate_rad_s == pytest.approx(20)


def test_vertical_arc_has_no_heading() -> None:
    """A vertical arc leaves the edge's own ground heading available."""
    result = analyze_wedge_kinematics(replace(_STATE, arc_tangent_unit=_UP))
    assert result.arc_ground_heading_rate_rad_s is None
    assert result.leading_edge_ground_heading_rate_rad_s == 0.0
    assert result.leading_edge_relative_arc_heading_rate_rad_s is None


def test_rest_has_no_screw_axis_or_motion_angle() -> None:
    """A stationary head has no preferred screw line or attack angle."""
    state = replace(_STATE, reference_velocity_mps=_ZERO, angular_velocity_rad_s=_ZERO)
    result = analyze_wedge_kinematics(state)
    assert result.screw_axis is None
    assert result.contact_velocity_mps == _ZERO
    assert result.total_aoa_deg is None
    assert result.without_shaft_aoa_deg is None
    assert result.shaft_vertical_velocity_share is None
    assert result.face_normal_3d_rate_rad_s == result.leading_edge_3d_rate_rad_s == 0.0


def test_unparsed_state_is_rejected() -> None:
    """The public analysis requires a validated state."""
    raw: Any = {}
    with pytest.raises(TypeError, match="WedgeKinematicState"):
        analyze_wedge_kinematics(raw)

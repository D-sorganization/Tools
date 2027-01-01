"""Named-point geometry from GOLF_CLUB_WEDGE_GROUND_CLEARANCE.md, in SI."""

from dataclasses import replace
from math import asin, atan, degrees, pi, sqrt
from typing import Any

import numpy as np
import pytest

from shared.python.golf_club import (
    ContactSequence,
    GroundPlane,
    Handedness,
    WedgeContactFeature,
    WedgePreset,
    analyze_wedge_ground_clearance,
    wedge_preset,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]

# An 80 mm span puts each end of the leading edge 40 mm off the roll axis.
# At zero bounce the named sole points are 2 mm above the leading-edge datum.
_HEAD = replace(
    wedge_preset(WedgePreset.LOW_BOUNCE),
    face_length_m=0.080,
    bounce_deg=0.0,
    face_progression_m=0.0,
    leading_edge_radius_m=0.002,
)


@pytest.mark.parametrize("hand, sign", [(Handedness.RIGHT, 1), (Handedness.LEFT, -1)])
def test_rolling_toe_crossing_has_rigid_point_velocity(
    hand: Handedness, sign: int
) -> None:
    """Mirror both the head and roll to keep the toe on the descending side."""
    # Roll through 60 degrees about x at 20 rad/s and translate at 2 m/s.
    end_s = pi / 60
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[:, 1, 3] = 0.024
    poses[1, 0, 3] = 2 * end_s
    sine = sign * sqrt(3) / 2
    poses[1, 1:3, 1:3] = ((0.5, -sine), (sine, 0.5))
    twists = [(sign * 20, 0, 0, 2, 0, 0)] * 2

    result = analyze_wedge_ground_clearance(
        replace(_HEAD, handedness=hand),
        (0.0, end_s),
        poses,
        twists,
        GroundPlane(),
        ball_contact_time_s=0.040,
    )

    # The 24 mm drop leaves a 32 mm lateral arm (3-4-5 triangle).
    # Differentiate (2t, .024 - .04 sin(20t), +/- .04 cos(20t)).
    entry_s = asin(3 / 5) / 20
    event = result.first_ground_contact
    assert event is not None
    assert event.feature is WedgeContactFeature.LEADING_EDGE_TOE
    assert event.time_s == pytest.approx(entry_s, abs=1e-12)
    assert event.world_point_m == pytest.approx(
        (2 * entry_s, 0, sign * 0.032), abs=1e-12
    )
    assert event.normal_velocity_mps == pytest.approx(-0.64, abs=1e-12)
    assert event.tangential_velocity_mps == pytest.approx(
        (2, 0, -sign * 0.48), abs=1e-12
    )
    assert result.sequence is ContactSequence.GROUND_FIRST
    assert result.ground_after_ball_time_margin_s == pytest.approx(
        entry_s - 0.040, abs=1e-12
    )


def test_oblique_plane_resolves_heel_gap_and_time_lead() -> None:
    """Separate motion along a slope from descent along its normal."""
    ground = GroundPlane(normal_unit=(0.0, 0.8, 0.6))
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[0, :3, 3] = (0.0, 0.040, 0.0)
    poses[1, :3, 3] = (0.040, 0.024, -0.012)
    twists = [(0, 0, 0, 2, -0.8, -0.6)] * 2

    result = analyze_wedge_ground_clearance(
        _HEAD,
        (0.0, 0.020),
        poses,
        twists,
        ground,
        ball_contact_time_s=0.006,
    )

    # Right heel gap starts at 0.8 * 40 - 0.6 * 40 = 8 mm.
    # At 1 m/s, 2 mm remain at 6 ms (between audit samples), plus 1.6 mm
    # for the sole. Measure to the ball instant, not the preceding grid point.
    event = result.first_ground_contact
    assert event is not None
    assert event.feature is WedgeContactFeature.LEADING_EDGE_HEEL
    assert event.time_s == pytest.approx(0.008, abs=1e-12)
    assert event.world_point_m == pytest.approx((0.016, 0.0336, -0.0448), abs=1e-12)
    assert event.normal_velocity_mps == pytest.approx(-1.0)
    assert event.tangential_velocity_mps == pytest.approx((2, 0, 0))
    assert result.sequence is ContactSequence.BALL_FIRST
    assert result.ground_after_ball_time_margin_s == pytest.approx(0.002)
    assert result.leading_edge_clearance_at_ball_m == pytest.approx(0.002)
    assert result.minimum_pre_ball_clearance_m == pytest.approx(0.002)
    assert result.sole_entry_margin_m == pytest.approx(0.0036)
    assert result.reference_aoa_deg_at_ball == pytest.approx(-degrees(atan(0.5)))


@pytest.mark.parametrize("ball_time", [-0.001, 0.021, float("nan")])
def test_ball_time_must_lie_in_retained_interval(ball_time: float) -> None:
    """An unavailable ball pose must never silently use a sweep endpoint."""
    with pytest.raises(ValueError, match="ball_contact_time_s"):
        analyze_wedge_ground_clearance(
            _HEAD,
            (0.0, 0.020),
            [np.eye(4)] * 2,
            np.zeros((2, 6)),
            GroundPlane(),
            ball_contact_time_s=ball_time,
        )


def test_plane_requires_unit_normal() -> None:
    """An unnormalized dot product would scale all signed distances."""
    with pytest.raises(ValueError, match="normal_unit"):
        GroundPlane(normal_unit=(0.0, 2.0, 0.0))


def test_clearance_requires_typed_geometry() -> None:
    """Unparsed values must fail before any geometric computation."""
    raw: Any = {}
    sweep = ((0.0, 0.020), [np.eye(4)] * 2, np.zeros((2, 6)))
    with pytest.raises(TypeError, match="WedgeHeadParameters"):
        analyze_wedge_ground_clearance(raw, *sweep, GroundPlane())
    with pytest.raises(TypeError, match="GroundPlane"):
        analyze_wedge_ground_clearance(_HEAD, *sweep, raw)

"""Check profile arithmetic with synthetic coordinates and two colored bands."""

from __future__ import annotations

import json
from dataclasses import asdict
from math import sqrt
from types import SimpleNamespace
from typing import cast

import pytest
from vessel_drafter.models.vessel_drafter import (
    MM_PER_INCH,
    RadialBand,
    VesselDrafterLayout,
)
from vessel_drafter.projects.vessel_drafter_profiles import (
    ProfilePoint,
    ShellBandProfile,
    build_band_boundary_loops,
    build_bottom_head_curve,
    build_full_boundary_loop,
    build_glass_boundary_half,
    build_plenum_boundary_half,
    build_top_head_curve,
)


def _profile(radius: float | None = 3.0) -> VesselDrafterLayout:
    """Supply only the coordinates read by the profile helpers."""
    data = SimpleNamespace(
        inner_radius_in=radius,
        head_depth_in=4.0,
        straight_shell_height_in=7.0,
        glass_depth_in=2.0,
        shell_bands=(
            RadialBand("a", "#112233", 3.0, 3.25),
            RadialBand("b", "#445566", 3.25, 4.0),
        ),
    )
    return cast(VesselDrafterLayout, data)


def test_mirrored_json_points_preserve_order_and_units() -> None:
    """Reflect the return path once and check the serialized coordinates in mm."""
    rows = json.loads(
        """[
            {"x_in": 0.0, "z_in": -0.5},
            {"x_in": 1.25, "z_in": 0.0},
            {"x_in": 0.75, "z_in": 1.0},
            {"x_in": 0.0, "z_in": 1.5}
        ]"""
    )
    half = tuple(ProfilePoint(**row) for row in rows)
    loop = build_full_boundary_loop(half)
    encoded = json.dumps([asdict(point) for point in loop], allow_nan=False)
    points = json.loads(encoded)
    assert [point["x_in"] * MM_PER_INCH for point in points] == pytest.approx(
        [0.0, 31.75, 19.05, 0.0, -19.05, -31.75, 0.0]
    )
    assert [point["z_in"] * MM_PER_INCH for point in points] == pytest.approx(
        [-12.7, 0.0, 25.4, 38.1, 25.4, 0.0, -12.7]
    )


def test_offset_curves_follow_the_normal_in_opposite_orders() -> None:
    """Check both endpoints and an off-axis sample of a noncircular ellipse."""
    data = _profile()
    upper = build_top_head_curve(data, offset_in=1.25, sample_count=2)
    lower = build_bottom_head_curve(data, offset_in=1.25, sample_count=2)

    # At 45 degrees the tangent is parallel to (-3, 4), so a normal of
    # length 1.25 adds (1, 0.75) to the upper midpoint.
    mid_x = 3.0 / sqrt(2) + 1.0
    mid_z = 4.0 / sqrt(2) + 0.75
    assert [p.x_in for p in upper] == pytest.approx([4.25, mid_x, 0.0])
    assert [p.z_in for p in upper] == pytest.approx([7.0, 7.0 + mid_z, 12.25])
    assert [p.x_in for p in lower] == pytest.approx([0.0, mid_x, 4.25])
    assert [p.z_in for p in lower] == pytest.approx([-5.25, -mid_z, 0.0])


def test_unshifted_curve_samples_equal_angles() -> None:
    """Three intervals give the two distinct 30- and 60-degree samples."""
    curve = build_top_head_curve(_profile(), sample_count=3)
    assert [p.x_in for p in curve] == pytest.approx([3, 1.5 * sqrt(3), 1.5, 0])
    assert [p.z_in for p in curve] == pytest.approx([7, 9, 7 + 2 * sqrt(3), 11])


def test_rectangular_halves_share_the_same_dividing_edge() -> None:
    """Check the ordered corners on either side of the split at z = 2."""
    data = _profile()
    assert build_glass_boundary_half(data) == (
        ProfilePoint(0, 0),
        ProfilePoint(3, 0),
        ProfilePoint(3, 2),
        ProfilePoint(0, 2),
    )
    assert build_plenum_boundary_half(data) == (
        ProfilePoint(0, 2),
        ProfilePoint(3, 2),
        ProfilePoint(3, 7),
        ProfilePoint(0, 7),
    )


def test_adjacent_bands_share_a_loop_and_accumulate_widths() -> None:
    """Distinguish the flat inner base from the two curved outer boundaries."""
    data = _profile()
    first, second = build_band_boundary_loops(data)
    first_profile, first_outer, cavity = first
    second_profile, second_outer, second_inner = second
    assert first_profile == ShellBandProfile(data.shell_bands[0], 0.0, 0.25)
    assert second_profile == ShellBandProfile(data.shell_bands[1], 0.25, 1.0)
    assert cavity[:3] == (ProfilePoint(0, 0), ProfilePoint(3, 0), ProfilePoint(3, 7))
    assert second_inner == first_outer
    assert min(p.z_in for p in first_outer) == pytest.approx(-4.25)
    assert max(p.z_in for p in second_outer) == pytest.approx(12.0)
    assert second_outer.count(ProfilePoint(4, 7)) == 1
    assert second_outer.count(ProfilePoint(-4, 7)) == 1


def test_missing_radius_is_rejected_before_sampling() -> None:
    """Surface the missing field when a row has no radius."""
    with pytest.raises(ValueError, match="radius_in must be provided"):
        build_top_head_curve(_profile(radius=None), sample_count=1)

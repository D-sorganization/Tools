"""Golden parity for the shared screw-axis fixture (#6392).

``screw_axis_golden_v1.json`` is the cross-language contract between
``rate_of_closure.simulation.screw_analysis`` and the web
``screwAnalysis.ts`` kernel: both suites recompute every case and compare
against the same stored values, so a convention drift on either side fails.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rate_of_closure._contracts import PostconditionError
from rate_of_closure.simulation.screw_analysis import (
    analyze_joint_motion,
    analyze_twist,
    build_screw_glyph,
    project_motion,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/rate_of_closure/web/src/model/__fixtures__/screw_axis_golden_v1.json"
)
FIXTURE: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
ATOL = float(FIXTURE["tolerance"]["absolute"])
TWISTS = FIXTURE["twist_cases"]
JOINTS = FIXTURE["joint_cases"]
GLYPH = json.loads(
    FIXTURE_PATH.with_name("screw_glyph_range_v1.json").read_text(encoding="utf-8")
)
GLYPH_SCALE = 2.0 ** GLYPH["scale_exponent"]
PROJECTIONS = json.loads(
    FIXTURE_PATH.with_name("screw_projection_v1.json").read_text(encoding="utf-8")
)
RECONSTRUCTION = json.loads(
    FIXTURE_PATH.with_name("screw_axis_reconstruction_v1.json").read_text(
        encoding="utf-8"
    )
)


def test_radius_range_with_finite_axis_coordinates() -> None:
    """The scaled 3-4-5 arm fits, but the longer diagonal exceeds float64."""
    arm = GLYPH["lever_arm"]

    def twist(velocity: list[float]) -> np.ndarray:
        vx, vy = velocity
        return np.array(
            [0, 0, arm["spin_z_rad_s"], vx * GLYPH_SCALE, vy * GLYPH_SCALE, 0]
        )

    motion = analyze_twist(twist(arm["velocity_xy_m_s"]), np.zeros(3))
    assert motion.radius_m == arm["radius_m"] * GLYPH_SCALE
    with pytest.raises(PostconditionError, match="finite"):
        analyze_twist(twist(arm["overflow_velocity_xy_m_s"]), np.zeros(3))


def test_glyph_preserves_every_point_when_full_span_overflows() -> None:
    """Each end fits, although their separation exceeds the binary64 range."""
    motion = analyze_twist(np.array(GLYPH["twist"]), np.zeros(3))
    extent = GLYPH["extent_m"]
    with np.errstate(all="raise"):
        unit = build_screw_glyph(motion, extent)
        large = build_screw_glyph(motion, extent * GLYPH_SCALE)
    assert unit is not None and large is not None
    assert unit.axis_line_m[1, 2] == GLYPH["half_length_m"]
    assert np.isfinite(large.helix_m).all()
    np.testing.assert_array_equal(large.axis_line_m, unit.axis_line_m * GLYPH_SCALE)
    np.testing.assert_array_equal(large.helix_m, unit.helix_m * GLYPH_SCALE)


@pytest.mark.parametrize("case", GLYPH["rejected"], ids=lambda case: case["id"])
def test_glyph_rejects_unrepresentable_world_points(case: dict[str, Any]) -> None:
    """A finite twist and reference can still place a vertex beyond float64."""
    origin = np.array(case["origin_m"]) * GLYPH_SCALE
    motion = analyze_twist(np.array(GLYPH["twist"]), origin)
    with np.errstate(all="raise"), pytest.raises(PostconditionError, match="glyph"):
        build_screw_glyph(motion, GLYPH["extent_m"] * GLYPH_SCALE)


def _world_screw(case: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Unit z spin makes the signed lever arm equal to the orbital y speed."""
    twist = np.array([0, 0, 1, 0, case["velocity_y_m_s"], 2], dtype=float)
    return twist, np.array([case["reference_x_m"], 0, 0], dtype=float)


@pytest.mark.parametrize(
    "case", RECONSTRUCTION["resolved"], ids=lambda case: case["id"]
)
def test_velocity_from_reported_axis(case: dict[str, Any]) -> None:
    """Keep the actual geometric residual, including a lost quarter ulp."""
    motion = analyze_twist(*_world_screw(case))
    np.testing.assert_array_equal(motion.axis_point_m, [case["axis_x_m"], 0, 0])
    np.testing.assert_array_equal(
        motion.orbital_velocity_m_s, [0, case["orbital_y_m_s"], 0]
    )
    assert motion.reconstruction_residual_m_s == case["residual_m_s"]


@pytest.mark.parametrize(
    "case", RECONSTRUCTION["rejected"], ids=lambda case: case["id"]
)
def test_inaccurate_world_axis_fails_closed(case: dict[str, Any]) -> None:
    """Reject an axis that would imply a different velocity at the reference."""
    with pytest.raises(PostconditionError, match="reconstruct"):
        analyze_twist(*_world_screw(case))


@pytest.mark.parametrize("case", PROJECTIONS["cases"], ids=lambda case: case["id"])
def test_signed_projection_at_large_scales(case: dict[str, Any]) -> None:
    """An axis and a 3-4-5 direction retain both signed velocity components."""
    motion = analyze_twist(
        np.array(PROJECTIONS["twist"]), np.array(PROJECTIONS["reference_m"])
    )
    with np.errstate(over="raise", invalid="raise"):
        projection = project_motion(motion, {"probe": np.array(case["raw"])})["probe"]
    np.testing.assert_array_equal(projection.direction, case["unit"])
    assert [
        projection.total_m_s,
        projection.orbital_m_s,
        projection.axial_m_s,
    ] == case["total_orbital_axial_m_s"]


def test_unrepresentable_signed_velocity_fails_closed() -> None:
    """A finite input record cannot justify an infinite projection."""
    motion = analyze_twist(np.zeros(6), np.zeros(3))
    oversized = replace(motion, reference_velocity_m_s=np.full(3, np.finfo(float).max))
    with pytest.raises(PostconditionError, match="projection"):
        project_motion(oversized, {"probe": np.ones(3)})


@pytest.mark.parametrize(
    "case",
    json.loads(FIXTURE_PATH.with_name("screw_translation_v1.json").read_text("utf-8")),
    ids=lambda case: case["id"],
)
def test_translation_speed_and_direction(case: dict[str, Any]) -> None:
    """Check speed before projection, even when its square overflows."""
    twist = np.array([0, 0, 0, *case["velocity_m_s"]])
    with np.errstate(all="raise"):
        motion = analyze_twist(twist, np.zeros(3))
    assert motion.kind.value == "translation"
    assert motion.axis_point_m is None
    assert motion.axial_speed_m_s == case["speed_m_s"]
    np.testing.assert_array_equal(motion.axis_direction, case["direction"])
    np.testing.assert_array_equal(motion.axial_velocity_m_s, case["velocity_m_s"])


def test_unrepresentable_translation_speed_fails_closed() -> None:
    """Two maximum components have no representable resultant speed."""
    maximum = np.finfo(float).max
    with pytest.raises(PostconditionError, match="speed"):
        analyze_twist(np.array([0, 0, 0, maximum, maximum, 0]), np.zeros(3))


def _close(actual: Any, expected: Any) -> None:
    if expected is None:
        assert actual is None
        return
    np.testing.assert_allclose(np.asarray(actual, float), expected, rtol=0, atol=ATOL)


def test_fixture_declares_the_app_frame_convention() -> None:
    """The fixture pins the frame, twist layout and units both kernels share."""
    convention = FIXTURE["convention"]
    assert FIXTURE["schema"] == "rate-of-closure/screw-axis-golden/v1"
    assert convention["axes"] == {"x": "target", "y": "up", "z": "right_of_target"}
    assert convention["twist_layout"] == [
        "omega_x",
        "omega_y",
        "omega_z",
        "v_ref_x",
        "v_ref_y",
        "v_ref_z",
    ]
    assert convention["linear_term"] == "velocity_of_reference_point"
    kinds = {case["expected"]["kind"] for case in TWISTS}
    assert kinds == {"finite", "translation", "stationary"}


@pytest.mark.parametrize("case", TWISTS, ids=[case["id"] for case in TWISTS])
def test_twist_case_matches_golden(case: dict[str, Any]) -> None:
    motion = analyze_twist(np.array(case["twist"]), np.array(case["reference_m"]))
    expected = case["expected"]
    assert motion.kind.value == expected["kind"]
    _close(motion.axis_direction, expected["axis_direction"])
    _close(motion.axis_point_m, expected["axis_point_m"])
    _close(motion.pitch_m_rad, expected["pitch_m_rad"])
    _close(motion.angular_rate_rad_s, expected["angular_rate_rad_s"])
    _close(motion.axial_speed_m_s, expected["axial_speed_m_s"])
    _close(motion.radius_m, expected["radius_m"])
    _close(motion.orbital_velocity_m_s, expected["orbital_velocity_m_s"])
    _close(motion.axial_velocity_m_s, expected["axial_velocity_m_s"])
    for name, projection in project_motion(motion).items():
        _close(
            [projection.total_m_s, projection.orbital_m_s, projection.axial_m_s],
            case["projections"][name],
        )
    glyph = build_screw_glyph(motion, float(FIXTURE["glyph_scene_extent_m"]))
    if case["glyph"] is None:
        assert glyph is None
        return
    assert glyph is not None
    assert glyph.handedness == case["glyph"]["handedness"]
    _close(glyph.axis_line_m, case["glyph"]["axis_line_m"])
    _close(glyph.radius_line_m, case["glyph"]["radius_line_m"])
    _close(glyph.helix_m[[0, -1]], case["glyph"]["helix_ends_m"])


@pytest.mark.parametrize("case", JOINTS, ids=[case["id"] for case in JOINTS])
def test_joint_case_matches_golden(case: dict[str, Any]) -> None:
    series = analyze_joint_motion(
        np.array(case["times_s"]),
        np.array(case["joint_positions_m"]),
        tuple(case["joint_ids"]),
    )
    index = int(case["index"])
    expected = case["expected"]
    _close(series.angular_velocity_rad_s[index], expected["angular_velocity_rad_s"])
    _close(series.contribution_velocity_m_s[index], expected["contribution_m_s"])
    _close(series.endpoint_velocity_m_s[index], expected["endpoint_velocity_m_s"])
    _close(series.reconstruction_residual_m_s[index], expected["residual_m_s"])

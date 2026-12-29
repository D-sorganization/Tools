"""Plane axis guide oracle for the Plane Tilts Lab (#6383).

Independent statement of ``buildPlaneAxisGuide`` (``planeTiltsLab.ts``): the frame is
yaw about up, then side tilt about target, then forward tilt about right, in the app
frame x = target, y = up, z = right. Cases are closed-form and checked by hand.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest

from shared.python.plane_tilts.plane_axis_guide import (
    PlaneAxisError,
    plane_axis_guide,
    plane_rotation,
)

pytestmark = pytest.mark.unit

ATOL = 1e-12


def _require(condition: bool, message: str) -> None:
    """Fail the test even under ``python -O`` (a bare ``assert`` is stripped there)."""
    if not condition:
        pytest.fail(message)


def _dirs(yaw: float, side: float, forward: float) -> dict[str, np.ndarray]:
    guide = plane_axis_guide(yaw, side, forward, (0.0, 0.0, 0.0), 1.0)
    return {axis.name: axis.direction for axis in guide.axes}


def test_zero_tilt_is_the_identity_frame_with_tips_at_origin_plus_length() -> None:
    guide = plane_axis_guide(0.0, 0.0, 0.0, (1.0, 2.0, 3.0), 2.0)
    _require(
        [a.name for a in guide.axes] == ["target", "up", "right"],
        "[a.name for a in guide.axes] == ['target', 'up', 'right']",
    )
    np.testing.assert_allclose(plane_rotation(0.0, 0.0, 0.0), np.eye(3), atol=ATOL)
    np.testing.assert_allclose(guide.axes[1].tip, [1.0, 4.0, 3.0], atol=ATOL)
    np.testing.assert_allclose(guide.axes[0].tip, [3.0, 2.0, 3.0], atol=ATOL)
    _require(guide.length_m == 2.0, "guide.length_m == 2.0")
    np.testing.assert_allclose(guide.origin, [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("angles", "target", "up", "right"),
    [
        ((90.0, 0.0, 0.0), (0, 0, -1), (0, 1, 0), (1, 0, 0)),
        ((0.0, 90.0, 0.0), (1, 0, 0), (0, 0, 1), (0, -1, 0)),
        ((0.0, 0.0, 90.0), (0, 1, 0), (-1, 0, 0), (0, 0, 1)),
        ((90.0, 90.0, 0.0), (0, 0, -1), (1, 0, 0), (0, -1, 0)),
        ((180.0, 0.0, 0.0), (-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    ],
)
def test_closed_form_quarter_turn_frames(
    angles: tuple[float, float, float],
    target: tuple[int, int, int],
    up: tuple[int, int, int],
    right: tuple[int, int, int],
) -> None:
    dirs = _dirs(*angles)
    np.testing.assert_allclose(dirs["target"], target, atol=ATOL)
    np.testing.assert_allclose(dirs["up"], up, atol=ATOL)
    np.testing.assert_allclose(dirs["right"], right, atol=ATOL)


def test_composition_order_is_yaw_then_side_then_forward() -> None:
    """Swapping the order of two non-commuting tilts changes the frame."""
    yaw_side = plane_rotation(90.0, 90.0, 0.0)
    side_yaw_equivalent = plane_rotation(0.0, 90.0, 0.0) @ plane_rotation(
        90.0, 0.0, 0.0
    )
    _require(
        not np.allclose(yaw_side, side_yaw_equivalent, atol=1e-6),
        "not np.allclose(yaw_side, side_yaw_equivalent, atol=1e-6)",
    )
    np.testing.assert_allclose(
        plane_rotation(30.0, 20.0, -10.0),
        plane_rotation(30.0, 0.0, 0.0)
        @ plane_rotation(0.0, 20.0, 0.0)
        @ plane_rotation(0.0, 0.0, -10.0),
        atol=ATOL,
    )


@pytest.mark.parametrize(
    "angles",
    list(itertools.product([-170.0, -45.0, 0.0, 33.0, 120.0], repeat=3)),
)
def test_every_frame_is_a_proper_right_handed_rotation(
    angles: tuple[float, float, float],
) -> None:
    rotation = plane_rotation(*angles)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-12)
    dirs = _dirs(*angles)
    np.testing.assert_allclose(
        np.cross(dirs["target"], dirs["up"]), dirs["right"], atol=1e-12
    )


def test_pure_yaw_keeps_up_vertical_and_turns_target_in_the_ground_plane() -> None:
    dirs = _dirs(37.0, 0.0, 0.0)
    np.testing.assert_allclose(dirs["up"], [0.0, 1.0, 0.0], atol=ATOL)
    _require(
        abs(float(dirs["target"][1])) < ATOL, "abs(float(dirs['target'][1])) < ATOL"
    )
    np.testing.assert_allclose(
        dirs["target"],
        [math.cos(math.radians(37.0)), 0.0, -math.sin(math.radians(37.0))],
        atol=ATOL,
    )


def test_angles_a_full_turn_apart_give_the_same_frame() -> None:
    np.testing.assert_allclose(
        plane_rotation(25.0, -40.0, 10.0),
        plane_rotation(385.0, 320.0, -350.0),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "args",
    [
        (math.nan, 0.0, 0.0),
        (0.0, math.inf, 0.0),
        (0.0, 0.0, -math.inf),
        (True, 0.0, 0.0),
        ("0", 0.0, 0.0),
        (None, 0.0, 0.0),
    ],
)
def test_bad_tilts_are_rejected_with_a_code(args: tuple[Any, ...]) -> None:
    with pytest.raises(PlaneAxisError) as info:
        plane_rotation(*args)
    _require(
        info.value.code in {"type", "not_finite"},
        "info.value.code in {'type', 'not_finite'}",
    )
    _require(isinstance(info.value, ValueError), "isinstance(info.value, ValueError)")


@pytest.mark.parametrize("length", [0.0, -1.0, math.nan, math.inf, True, "1", None])
def test_bad_length_is_rejected(length: Any) -> None:
    with pytest.raises(PlaneAxisError):
        plane_axis_guide(0.0, 0.0, 0.0, (0.0, 0.0, 0.0), length)


@pytest.mark.parametrize(
    "origin",
    [
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (math.nan, 0.0, 0.0),
        (0.0, math.inf, 0.0),
        ("a", 0.0, 0.0),
        (True, 0.0, 0.0),
        None,
        5.0,
        [[0.0, 0.0, 0.0]],
    ],
)
def test_bad_origin_is_rejected(origin: Any) -> None:
    with pytest.raises(PlaneAxisError):
        plane_axis_guide(0.0, 0.0, 0.0, origin, 1.0)


def test_result_is_read_only_and_the_origin_is_copied() -> None:
    origin = np.array([1.0, 2.0, 3.0])
    guide = plane_axis_guide(10.0, 5.0, -5.0, origin, 1.5)
    origin[0] = 99.0
    np.testing.assert_allclose(guide.origin, [1.0, 2.0, 3.0])
    for axis in guide.axes:
        with pytest.raises(ValueError, match="read-only"):
            axis.direction[0] = 0.0
        with pytest.raises(ValueError, match="read-only"):
            axis.tip[0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        guide.origin[0] = 0.0


def test_numpy_scalars_are_accepted_like_floats() -> None:
    guide = plane_axis_guide(
        np.float64(10.0), np.float32(5.0), np.int64(-5), (0, 0, 0), 1
    )
    _require(len(guide.axes) == 3, "len(guide.axes) == 3")


@pytest.mark.parametrize("yaw", [-30.0, 30.0])
@pytest.mark.parametrize("side", [-90.0, 90.0])
def test_cancelling_rotations_preserve_zero_components(yaw: float, side: float) -> None:
    """At quarter side tilt, equal opposing products cancel at any guide length."""
    origin = (1.0, 2.0, 3.0)
    forward = yaw if side > 0 else -yaw
    guide = plane_axis_guide(yaw, side, forward, origin, 1e13)
    target, up, _ = guide.axes
    _require(target.tip[2] == origin[2], "target must stay in the origin's xy plane")
    _require(up.tip[0] == origin[0], "up must stay in the origin's yz plane")

"""Screw-analysis input contracts hold with contracts compiled out (#6391).

The #6392 audit lists input validation as a Python-reference property: a
non-finite twist, a duplicate joint id or a blank projection name is refused.
``rate_of_closure._contracts.require`` is a no-op under ``python -O``, so those
refusals must be explicit raises for the property to hold in every run mode.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rate_of_closure._contracts import PostconditionError, PreconditionError
from rate_of_closure.simulation import screw_analysis as sa
from rate_of_closure.simulation.screw_analysis import (
    analyze_joint_motion,
    analyze_twist,
    build_screw_glyph,
    project_motion,
)

pytestmark = pytest.mark.unit

_REF = np.zeros(3)
_GOOD_TWIST = np.array([0.0, 0.0, 2.0, 1.0, 0.0, 0.0])


def _planar_arm(n: int = 5) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    times = np.linspace(0.0, 0.4, n)
    angle = 0.5 * times
    shoulder = np.zeros((n, 3))
    elbow = np.stack([np.cos(angle), np.sin(angle), np.zeros(n)], axis=1)
    wrist = elbow + np.stack(
        [np.cos(2 * angle), np.sin(2 * angle), np.zeros(n)], axis=1
    )
    return times, np.stack([shoulder, elbow, wrist], axis=1), ("shoulder", "elbow")


@pytest.mark.parametrize(
    "twist",
    [
        np.array([np.nan, 0, 0, 0, 0, 0]),
        np.array([0, 0, np.inf, 0, 0, 0]),
        np.array([0, 0, 1, 0, 0, np.nan]),
        np.zeros(5),
        np.zeros((2, 3)),
    ],
    ids=["nan-omega", "inf-omega", "nan-velocity", "short", "matrix"],
)
def test_analyze_twist_rejects_bad_twist(twist: np.ndarray) -> None:
    with pytest.raises(PreconditionError):
        analyze_twist(twist, _REF)


@pytest.mark.parametrize(
    "reference",
    [np.array([np.nan, 0, 0]), np.array([0, np.inf, 0]), np.zeros(2), np.zeros(4)],
    ids=["nan", "inf", "short", "long"],
)
def test_analyze_twist_rejects_bad_reference_point(reference: np.ndarray) -> None:
    with pytest.raises(PreconditionError):
        analyze_twist(_GOOD_TWIST, reference)


def test_project_motion_rejects_non_motion_blank_names_and_zero_directions() -> None:
    motion = analyze_twist(_GOOD_TWIST, _REF)
    with pytest.raises(PreconditionError):
        project_motion("not-a-motion")
    with pytest.raises(PreconditionError):
        project_motion(motion, {"  ": np.array([1.0, 0.0, 0.0])})
    with pytest.raises(PreconditionError):
        project_motion(motion, {"target": np.zeros(3)})
    with pytest.raises(PreconditionError):
        project_motion(motion, {"target": np.array([np.nan, 0.0, 0.0])})


@pytest.mark.parametrize("extent", [0.0, -1.0, math.nan, math.inf])
def test_build_screw_glyph_rejects_bad_scene_extent(extent: float) -> None:
    with pytest.raises(PreconditionError):
        build_screw_glyph(analyze_twist(_GOOD_TWIST, _REF), extent)


def test_joint_inputs_reject_bad_samples() -> None:
    times, points, ids = _planar_arm()
    nan_times = times.copy()
    nan_times[2] = np.nan
    nan_points = points.copy()
    nan_points[1, 1, 0] = np.nan
    cases = [
        (times[:2], points[:2], ids),
        (nan_times, points, ids),
        (times[::-1].copy(), points, ids),
        (np.repeat(times[:1], len(times)), points, ids),
        (times, points[:, :2, :], ids),
        (times, nan_points, ids),
        (times, points, ("shoulder", "shoulder")),
    ]
    for t, p, j in cases:
        with pytest.raises(PreconditionError):
            analyze_joint_motion(t, p, j)


def test_zero_length_link_is_rejected() -> None:
    times, points, ids = _planar_arm()
    points[:, 1, :] = points[:, 0, :]
    with pytest.raises(PreconditionError):
        analyze_joint_motion(times, points, ids)


def test_reconstruction_postcondition_raises_when_residual_exceeds_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The named tolerance is the gate; tightening it below the round-off trips it."""
    monkeypatch.setattr(sa, "RECONSTRUCTION_TOLERANCE_M_S", -1.0)
    with pytest.raises(PostconditionError):
        analyze_twist(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), _REF)


def test_reconstruction_tolerance_is_a_named_positive_setting() -> None:
    assert math.isfinite(sa.RECONSTRUCTION_TOLERANCE_M_S)
    assert 0.0 < sa.RECONSTRUCTION_TOLERANCE_M_S <= 1e-6


def test_valid_inputs_still_analyse() -> None:
    motion = analyze_twist(_GOOD_TWIST, _REF)
    assert motion.kind is sa.MotionKind.FINITE
    times, points, ids = _planar_arm()
    assert analyze_joint_motion(times, points, ids).joint_ids == ids

"""Forged-record verifiers for Plane Tilts oracles (#6383, slice 2936).

Each verifier recomputes its quantity from the inputs and fails closed on a
candidate record that disagrees, however plausible its fields look.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from shared.python.plane_tilts.auto_center_solver import (
    AutoCenterError,
    AutoCenterResult,
    solve_auto_center_tilt,
    verify_auto_center_result,
)
from shared.python.plane_tilts.impact_event_section import (
    EventSectionError,
    section_jacobian,
    verify_section_jacobian,
)
from shared.python.plane_tilts.plane_axis_guide import (
    PlaneAxisError,
    plane_axis_guide,
    verify_plane_axis_guide,
)

pytestmark = pytest.mark.unit


def _require(condition: bool, message: str) -> None:
    if not condition:
        pytest.fail(message)


# --- plane axis guide verifier -------------------------------------------------


def test_axis_guide_verifier_accepts_fresh_and_rejects_forged() -> None:
    guide = plane_axis_guide(30.0, 10.0, -5.0, (1.0, 2.0, 3.0), 2.0)
    verify_plane_axis_guide(guide, 30.0, 10.0, -5.0, (1.0, 2.0, 3.0), 2.0)
    forged_tip = np.array(guide.axes[0].tip)
    forged_tip[0] += 1.0
    forged_tip.setflags(write=False)
    axes = (dataclasses.replace(guide.axes[0], tip=forged_tip), *guide.axes[1:])
    with pytest.raises(PlaneAxisError) as info:
        verify_plane_axis_guide(
            dataclasses.replace(guide, axes=axes),
            30.0,
            10.0,
            -5.0,
            (1.0, 2.0, 3.0),
            2.0,
        )
    _require(info.value.code == "mismatch", "code == 'mismatch'")


def test_axis_guide_verifier_rejects_forged_scale_and_bad_tolerance() -> None:
    guide = plane_axis_guide(0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0)
    with pytest.raises(PlaneAxisError):
        verify_plane_axis_guide(
            dataclasses.replace(guide, length_m=2.0),
            0.0,
            0.0,
            0.0,
            (0.0, 0.0, 0.0),
            1.0,
        )
    for bad_tol in (0.0, -1e-9, math.nan, math.inf, True, "1e-9"):
        with pytest.raises(PlaneAxisError):
            verify_plane_axis_guide(
                guide,
                0.0,
                0.0,
                0.0,
                (0.0, 0.0, 0.0),
                1.0,
                rel_tol=bad_tol,  # type: ignore[arg-type]  # Exercise runtime validation.
            )
    with pytest.raises(PlaneAxisError):
        verify_plane_axis_guide(
            "not-a-guide",  # type: ignore[arg-type]  # Exercise runtime validation.
            0.0,
            0.0,
            0.0,
            (0.0, 0.0, 0.0),
            1.0,
        )


@np.errstate(over="raise", invalid="raise")
def test_axis_guide_rejects_overflowed_tip_and_forged_finite_tip() -> None:
    guide = plane_axis_guide(0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0)
    with pytest.raises(PlaneAxisError) as info:
        plane_axis_guide(0.0, 0.0, 0.0, (1e308, 0.0, 0.0), 1e308)
    _require(info.value.code == "not_finite", "code == 'not_finite'")
    with pytest.raises(PlaneAxisError) as verify_info:
        verify_plane_axis_guide(
            guide,
            0.0,
            0.0,
            0.0,
            (1e308, 0.0, 0.0),
            1e308,
        )
    _require(verify_info.value.code == "not_finite", "code == 'not_finite'")


def test_axis_guide_rejects_huge_int_and_zero_d_array() -> None:
    guide = plane_axis_guide(0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 1.0)
    with pytest.raises(PlaneAxisError) as info:
        verify_plane_axis_guide(
            guide,
            10**400,
            0.0,
            0.0,
            (0.0, 0.0, 0.0),
            1.0,
        )
    _require(info.value.code == "not_finite", "code == 'not_finite'")
    with pytest.raises(PlaneAxisError) as tol_info:
        verify_plane_axis_guide(
            guide,
            0.0,
            0.0,
            0.0,
            (0.0, 0.0, 0.0),
            1.0,
            rel_tol=10**400,
        )
    _require(tol_info.value.code == "not_finite", "code == 'not_finite'")
    with pytest.raises(PlaneAxisError) as shape_info:
        verify_plane_axis_guide(
            guide,
            0.0,
            0.0,
            0.0,
            np.array(1.0),
            1.0,
        )
    _require(shape_info.value.code == "shape", "code == 'shape'")


# --- impact event-section verifier ---------------------------------------------


def test_section_jacobian_verifier_accepts_fresh_and_rejects_forged() -> None:
    fixed = np.array([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]])
    grad = np.array([1.0, 0.5, -2.0])
    flow = np.array([0.3, 1.0, 0.2])
    expected = section_jacobian(fixed, grad, flow)
    verify_section_jacobian(expected, fixed, grad, flow)
    forged = np.array(expected)
    forged[0, 0] += 1.0
    with pytest.raises(EventSectionError) as info:
        verify_section_jacobian(forged, fixed, grad, flow)
    _require(info.value.code == "mismatch", "code == 'mismatch'")
    forged_nan = np.array(expected)
    forged_nan[1, 0] = 0.0
    with pytest.raises(EventSectionError):
        verify_section_jacobian(forged_nan, fixed, grad, flow)


@pytest.mark.parametrize(
    "bad_tol", [0.0, -1e-9, math.nan, math.inf, True, "x", 10**400]
)
def test_section_jacobian_verifier_rejects_bad_tolerance(bad_tol: Any) -> None:
    fixed = np.eye(2)
    with pytest.raises(EventSectionError):
        verify_section_jacobian(fixed, fixed, [1.0, 0.0], [0.0, 1.0], rel_tol=bad_tol)


@np.errstate(over="raise", invalid="raise")
def test_section_jacobian_rejects_overflow_to_inf() -> None:
    fixed = np.array([[1e308, 1e308]])
    grad = np.array([1.0, 0.0])
    flow = np.array([1.0, 1e10])
    forged_finite = np.array([[0.0, 0.0]])
    with pytest.raises(EventSectionError) as info:
        section_jacobian(fixed, grad, flow)
    _require(info.value.code == "not_finite", "code == 'not_finite'")
    with pytest.raises(EventSectionError) as verify_info:
        verify_section_jacobian(forged_finite, fixed, grad, flow)
    _require(verify_info.value.code == "not_finite", "code == 'not_finite'")


def test_forged_axis_with_opposite_extreme_origin_is_a_mismatch() -> None:
    """Finite but opposite origins exceed even the largest permitted tolerance."""
    origin = (1e308, 0.0, 0.0)
    guide = plane_axis_guide(0.0, 0.0, 0.0, origin, 1.0)
    forged = dataclasses.replace(guide, origin=-guide.origin)
    with np.errstate(over="raise"), pytest.raises(PlaneAxisError) as info:
        verify_plane_axis_guide(forged, 0.0, 0.0, 0.0, origin, 1.0, rel_tol=1.0)
    _require(info.value.code == "mismatch", "opposite finite origins must disagree")


def test_forged_extreme_jacobian_is_a_mismatch_with_unavailable_rows() -> None:
    """The y component survives projection, and an unavailable row remains NaN."""
    fixed = np.array([[0.0, 1e308], [math.nan, math.nan]])
    grad = flow = [1.0, 0.0]
    with np.errstate(over="raise", invalid="raise"):
        verify_section_jacobian(fixed, fixed, grad, flow)
        with pytest.raises(EventSectionError) as info:
            verify_section_jacobian(-fixed, fixed, grad, flow, rel_tol=1.0)
        _require(info.value.code == "mismatch", "opposite sensitivities must disagree")
        _require(np.geterr()["over"] == "raise", "caller overflow policy changed")


# --- auto-center verifier -------------------------------------------------------


def test_auto_center_verifier_accepts_fresh_and_rejects_forged() -> None:
    model = lambda tilt: 2.0 * tilt - 0.4  # noqa: E731
    result = solve_auto_center_tilt(model, (-1.0, 1.0))
    verify_auto_center_result(result, model, (-1.0, 1.0))
    forged = dataclasses.replace(
        result, lateral_dispersion_m=result.lateral_dispersion_m + 0.5
    )
    with pytest.raises(AutoCenterError) as info:
        verify_auto_center_result(forged, model, (-1.0, 1.0))
    _require(info.value.code == "RESULT_MISMATCH", "code == 'RESULT_MISMATCH'")


def test_auto_center_verifier_rejects_unconverged_and_out_of_bracket() -> None:
    model = lambda tilt: 2.0 * tilt - 0.4  # noqa: E731
    far = AutoCenterResult(optimal_tilt_rad=0.9, lateral_dispersion_m=1.4, iterations=3)
    with pytest.raises(AutoCenterError):
        verify_auto_center_result(far, model, (-1.0, 1.0))
    outside = AutoCenterResult(
        optimal_tilt_rad=2.0, lateral_dispersion_m=model(2.0), iterations=1
    )
    with pytest.raises(AutoCenterError):
        verify_auto_center_result(outside, model, (-1.0, 1.0))
    bad_iters = AutoCenterResult(
        optimal_tilt_rad=0.2,
        lateral_dispersion_m=0.0,
        iterations=True,
    )
    with pytest.raises(AutoCenterError):
        verify_auto_center_result(bad_iters, model, (-1.0, 1.0))


def test_auto_center_verifier_rejects_huge_int_inputs() -> None:
    model = lambda tilt: 2.0 * tilt - 0.4  # noqa: E731
    result = solve_auto_center_tilt(model, (-1.0, 1.0))
    with pytest.raises(AutoCenterError) as info:
        verify_auto_center_result(result, model, (-1.0, 1.0), rel_tol=10**400)
    _require(info.value.code == "BAD_REL_TOL", "code == 'BAD_REL_TOL'")
    with pytest.raises(AutoCenterError) as target_info:
        verify_auto_center_result(result, model, (-1.0, 1.0), target_lateral_m=10**400)
    _require(target_info.value.code == "BAD_TARGET", "code == 'BAD_TARGET'")

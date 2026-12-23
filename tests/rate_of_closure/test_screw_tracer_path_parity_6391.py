"""Shared tracer-path fixture for the Screw Axis Lab (Refs #6391).

``screw_axis_tracer_v1.json`` names the path of a body point under each twist
kind. This suite keeps the stored values equal to the Python reference
``analyze_body_point_path``; ``screwBodyPointPath.test.ts`` holds the web mirror
to the same file, so the two languages cannot name one tracer differently.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rate_of_closure.screw_axis_kernel_ref import (
    CURVE_CURTATE,
    CURVE_CYCLOID,
    CURVE_HELIX,
    CURVE_POINT,
    CURVE_PROLATE,
    CURVE_STRAIGHT_LINE,
    analyze_body_point_path,
    analyze_com_twist_checked,
)

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "src/rate_of_closure/web/src/model/__fixtures__/screw_axis_tracer_v1.json"
)


def _fixture() -> dict[str, Any]:
    assert FIXTURE.is_file(), f"missing shared tracer fixture {FIXTURE.name}"
    payload: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return payload


def _agrees(actual: float | None, expected: float | None, atol: float) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return abs(actual - expected) <= atol


@pytest.mark.unit
def test_shared_tracer_fixture_matches_the_python_reference() -> None:
    fixture = _fixture()
    atol = float(fixture["tolerance"]["absolute"])
    for case in fixture["cases"]:
        twist = analyze_com_twist_checked(case["omega_rad_s"], case["v_cm_m_s"])
        path = analyze_body_point_path(twist, case["tracer_radius_m"])
        expected = case["expected"]
        assert path.curve == expected["curve"], case["id"]
        assert path.instantaneous_motion == expected["instantaneous_motion"], case["id"]
        assert _agrees(path.radial_ratio, expected["radial_ratio"], atol), case["id"]
        assert _agrees(
            path.axial_rise_per_rad_m, expected["axial_rise_per_rad_m"], atol
        ), case["id"]


@pytest.mark.unit
def test_shared_tracer_fixture_covers_every_curve_name() -> None:
    curves = {case["expected"]["curve"] for case in _fixture()["cases"]}
    assert curves == {
        CURVE_POINT,
        CURVE_STRAIGHT_LINE,
        CURVE_HELIX,
        CURVE_CURTATE,
        CURVE_CYCLOID,
        CURVE_PROLATE,
    }

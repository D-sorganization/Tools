"""Headless replay wiring for the Screw Axis Lab (#6393, partial slice).

The v1 Lab panel step needs visual acceptance and stays deferred, but the
wiring between the pointwise COM-frame twist of ``analyze_com_twist_checked``
and the frozen-screw path of ``fixed_screw_point_path`` is pure arithmetic and
can be frozen today. ``screw_axis_replay_v1.json`` is replayed here through the
Python kernel (normal mode and a clean ``python -O`` interpreter) and in the
web mirror ``src/rate_of_closure/web/src/model/screwAxisReplay.ts``; both must
match the one fixture within its tolerance before any GUI consumes it.

No new production math lives on the Python side: the replay composes only the
existing kernel entry points, and the record is a readout contract, not a
measurement -- the frozen screw is one twist held constant in the COM frame.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from rate_of_closure.screw_axis_kernel_contract import (
    ScrewKernelContractError,
    _require_f64,
)
from rate_of_closure.screw_axis_kernel_ref import (
    ThresholdConfig,
    analyze_com_twist_checked,
    fixed_screw_point_path,
    validate_fixture_payload,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/rate_of_closure/web/src/model/__fixtures__/screw_axis_replay_v1.json"
)
SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
ALPHA_ZERO_RAD = 0.0
ALPHA_QUARTER_TURN_RAD = math.pi / 2.0


def replay_case(case: dict[str, Any], cfg: ThresholdConfig) -> dict[str, Any]:
    """Wire one pointwise COM-frame twist to its frozen path and readout.

    A twist that carries no rotation sweeps no angle, so its record holds a
    ``None`` path instead of forcing the swept-path entry point to raise; the
    tracer radius and angles are still validated, so a bad replay input fails
    closed whatever the kind turns out to be.
    """
    twist = analyze_com_twist_checked(case["omega_rad_s"], case["v_cm_m_s"], cfg)
    radius = _require_f64("tracer_radius_m", case["tracer_radius_m"])
    if radius < 0:
        raise ScrewKernelContractError("BAD_TRACER_RADIUS", "radius must be >= 0")
    angles = [
        _require_f64(f"angles_rad[{i}]", a) for i, a in enumerate(case["angles_rad"])
    ]
    path = (
        [list(p) for p in fixed_screw_point_path(twist, radius, angles)]
        if twist.kind == "screw"
        else None
    )
    return {
        "kind": twist.kind,
        "reference_label": twist.reference_label,
        "pitch_m_per_rad": twist.pitch_m_per_rad,
        "lead_m_per_turn": twist.lead_m_per_turn,
        "pitch_unit": twist.pitch_unit,
        "lead_unit": twist.lead_unit,
        "axis_hat": list(twist.axis_hat),
        "offset_from_com_m": list(twist.offset_from_com_m),
        "offset_d_m": twist.offset_d_m,
        "v_parallel_m_s": list(twist.v_parallel_m_s),
        "axis_translation_v_perp_m_s": list(twist.axis_translation_v_perp_m_s),
        "fixed_axode": twist.fixed_axode,
        "moving_axode": twist.moving_axode,
        "moving_axode_radius_m": twist.moving_axode_radius_m,
        "body_point_curve": twist.body_point_curve,
        "path_positions_m": path,
    }


def _load_fixture() -> dict[str, Any]:
    def _reject_constant(tok: str) -> float:
        raise ScrewKernelContractError("NON_FINITE_JSON", tok)

    payload: dict[str, Any] = json.loads(
        FIXTURE_PATH.read_text(encoding="utf-8"), parse_constant=_reject_constant
    )
    validate_fixture_payload(payload)
    return payload


def _assert_close(actual: Any, expected: Any, atol: float, where: str) -> None:
    if isinstance(expected, dict):
        assert set(actual) == set(expected), where
        for key in expected:
            _assert_close(actual[key], expected[key], atol, f"{where}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), where
        for index, item in enumerate(expected):
            _assert_close(actual[index], item, atol, f"{where}[{index}]")
    elif expected is None:
        assert actual is None, where
    elif isinstance(expected, (int, float)):
        assert abs(float(actual) - float(expected)) <= atol, where
    else:
        assert actual == expected, where


def _replay_all(fixture: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], float]:
    cfg = ThresholdConfig(**fixture["thresholds"])
    atol = float(fixture["tolerance"]["absolute"])
    records = {case["id"]: replay_case(case, cfg) for case in fixture["cases"]}
    return records, atol


def test_replay_matches_frozen_fixture_normal_python() -> None:
    fixture = _load_fixture()
    records, atol = _replay_all(fixture)
    for case in fixture["cases"]:
        _assert_close(records[case["id"]], case["expected"], atol, case["id"])


def test_replay_matches_frozen_fixture_under_python_dash_o() -> None:
    # Same wiring, clean interpreter, -O: nothing in the replay path may depend
    # on an assert statement, and the records must match the normal-mode ones.
    env = {
        **os.environ,
        "PYTHONPATH": str(SRC_ROOT),
        "LANE6393_TEST": str(Path(__file__)),
        "LANE6393_FIXTURE": str(FIXTURE_PATH),
    }
    probe = (
        "import importlib.util, json, os, sys\n"
        "spec = importlib.util.spec_from_file_location("
        "'replay6393', os.environ['LANE6393_TEST'])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules['replay6393'] = module\n"
        "spec.loader.exec_module(module)\n"
        "fixture = json.loads(open(os.environ['LANE6393_FIXTURE'], "
        "encoding='utf-8').read())\n"
        "cfg = module.ThresholdConfig(**fixture['thresholds'])\n"
        "print(json.dumps([[case['id'], module.replay_case(case, cfg)] for "
        "case in fixture['cases']]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", probe],
        check=False,
        env=env,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    fixture = _load_fixture()
    _, atol = _replay_all(fixture)
    by_id = {case["id"]: case["expected"] for case in fixture["cases"]}
    records = json.loads(result.stdout.decode())
    assert len(records) == len(by_id)
    for case_id, record in records:
        _assert_close(record, by_id[case_id], atol, case_id)


def test_screw_kinds_carry_path_and_non_screw_kinds_do_not() -> None:
    fixture = _load_fixture()
    records, _ = _replay_all(fixture)
    kinds = {
        record["kind"]: record["path_positions_m"] is not None
        for record in records.values()
    }
    assert kinds == {"screw": True, "pure-translation": False, "at-rest": False}
    for case in fixture["cases"]:
        path = records[case["id"]]["path_positions_m"]
        assert path is None or len(path) == len(case["angles_rad"]), case["id"]


def test_frozen_cases_span_the_panel_alpha_end_points() -> None:
    # The panel spec fixes alpha = 0 and alpha = 90 deg as fixture end points.
    fixture = _load_fixture()
    screws = [c for c in fixture["cases"] if c["expected"]["kind"] == "screw"]
    assert screws, "fixture must carry at least one screw case"
    for case in screws:
        angles = case["angles_rad"]
        assert math.isclose(angles[0], ALPHA_ZERO_RAD, abs_tol=1e-15)
        assert any(
            math.isclose(a, ALPHA_QUARTER_TURN_RAD, abs_tol=1e-12) for a in angles
        ), case["id"]
        assert angles[-1] > angles[0], case["id"]


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda c: c.update(tracer_radius_m=True), "BOOL_NOT_ALLOWED"),
        (lambda c: c.update(tracer_radius_m=math.nan), "NON_FINITE_SCALAR"),
        (lambda c: c.update(tracer_radius_m=math.inf), "NON_FINITE_SCALAR"),
        (lambda c: c.update(tracer_radius_m=-1e-3), "BAD_TRACER_RADIUS"),
        (lambda c: c["angles_rad"].append(math.nan), "NON_FINITE_SCALAR"),
        (lambda c: c["angles_rad"].append("0.1"), "NOT_A_NUMBER"),
    ],
)
def test_replay_refusals_are_typed(mutate: Any, code: str) -> None:
    fixture = _load_fixture()
    cfg = ThresholdConfig(**fixture["thresholds"])
    case = json.loads(json.dumps(fixture["cases"][0]))
    assert case["expected"]["kind"] == "screw"
    mutate(case)
    with pytest.raises(ScrewKernelContractError) as excinfo:
        replay_case(case, cfg)
    assert excinfo.value.code == code


@pytest.mark.parametrize("case_id", ["pure-translation", "at-rest"])
@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda c: c.update(tracer_radius_m=True), "BOOL_NOT_ALLOWED"),
        (lambda c: c.update(tracer_radius_m=math.nan), "NON_FINITE_SCALAR"),
        (lambda c: c.update(tracer_radius_m=-1e-3), "BAD_TRACER_RADIUS"),
        (lambda c: c["angles_rad"].append(math.nan), "NON_FINITE_SCALAR"),
        (lambda c: c["angles_rad"].append("0.1"), "NOT_A_NUMBER"),
    ],
)
def test_replay_refusals_hold_on_kinds_that_carry_no_path(
    case_id: str, mutate: Any, code: str
) -> None:
    # On a screw case the kernel already raises for every one of these inputs, so a
    # refusal test built on one pins nothing about ``replay_case``'s own validation.
    # A non-screw kind never reaches ``fixed_screw_point_path``: the guards in
    # ``replay_case`` are the only thing that can refuse it.
    fixture = _load_fixture()
    cfg = ThresholdConfig(**fixture["thresholds"])
    source = next(c for c in fixture["cases"] if c["id"] == case_id)
    case = json.loads(json.dumps(source))
    assert case["expected"]["kind"] != "screw"
    mutate(case)
    with pytest.raises(ScrewKernelContractError) as excinfo:
        replay_case(case, cfg)
    assert excinfo.value.code == code
    # Control: the unmutated non-screw case still replays with a null path, so the
    # refusal above is attributable to the mutation and not to the case itself.
    assert replay_case(json.loads(json.dumps(source)), cfg)["path_positions_m"] is None

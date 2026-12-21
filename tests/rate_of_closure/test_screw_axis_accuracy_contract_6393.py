"""Seven-point accuracy contract for the Screw Axis Lab kernel (#6393).

Issue #6393 records seven accuracy corrections for the Screw Axis Lab. One test
per correction, each with its own tolerance constant, so a green suite is
evidence for that correction instead of a single blanket tolerance. Every
tolerance comment names the error source it must absorb: recorded precision,
float64 round-off, or grid truncation.
"""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

import pytest

from rate_of_closure import screw_axis_kernel_ref as kernel
from rate_of_closure.screw_axis_kernel_ref import (
    ComTwistResult,
    ThresholdConfig,
    analyze_body_point_path,
    analyze_com_twist_checked,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/rate_of_closure/web/src/model/__fixtures__/screw_axis_kernel_v1.json"
)

# Single closed-form expression per component; float64 round-off is ~1e-16
# relative, so 1e-12 m on metre-scale offsets leaves four decades of margin for
# libm ordering differences between platforms.
COM_OFFSET_ATOL_M = 1e-12

# Uniform twist scaling is exact in real arithmetic (it only reparameterises
# time); one division and one hypot per component cost at most a few ulp, and
# 1e-12 relative absorbs them while still catching a 1e-9 convention drift.
TWIST_SCALING_RTOL = 1e-12

# The tracer path is sampled on 4096 phases, so the extremum can sit up to half
# a step (pi/N ~= 7.7e-4 rad) away. Near the cycloid cusp the planar speed is
# first order in that phase gap, so the truncation bound is w*max(d,r)*pi/N;
# 5e-3 relative absorbs it with a 6x margin and stays an order of magnitude
# below the 0.5*w*d separation that distinguishes the three trochoid branches.
TRACER_MIN_SPEED_RTOL = 5e-3
TRACER_PHASES = 4096
# The tracer starts off the extremum so the sampled minimum is a genuine
# approximation of the analytic one instead of landing on it by construction.
TRACER_START_PHASE = 0.37

# The scripted-throw numbers are recorded to four decimals (h in m/rad, lead in
# m/turn, d in m), so half a unit in the last recorded digit is the honest
# tolerance: 5e-5.
PRESET_RECORD_ATOL = 5e-5
PRESET_FOOTBALL = (0.3154, 1.9817, 0.0443)
PRESET_FRISBEE = (0.0177, 0.1109, 0.2018)

# lead is computed as 2*pi*h from the same float64 pitch: one multiply, so one
# rounding step. 1e-15 relative still fails a caller that reports h as lead
# (a factor of 2*pi apart).
PITCH_LEAD_RTOL = 1e-15

# Degeneracy probes sit a factor of 20 on either side of each scale-aware
# threshold, far outside any rounding of the threshold expression itself.
THRESHOLD_PROBE_FACTOR = 20.0


def _fixture() -> dict[str, Any]:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("screw axis fixture must be a JSON object")
    return payload


def _thresholds() -> ThresholdConfig:
    return ThresholdConfig(**_fixture()["thresholds"])


def _dot(
    a: tuple[float, ...] | list[float], b: tuple[float, ...] | list[float]
) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _cross(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: tuple[float, ...] | list[float]) -> float:
    return math.sqrt(_dot(a, a))


def _unit_perpendicular(axis: tuple[float, float, float]) -> tuple[float, float, float]:
    seed = min(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        key=lambda unit: abs(_dot(axis, unit)),
    )
    raw = _cross(axis, seed)
    scale = _norm(raw)
    return (raw[0] / scale, raw[1] / scale, raw[2] / scale)


def _planar_speed_extremes(
    twist: ComTwistResult,
    omega: tuple[float, ...],
    tracer_radius_m: float,
) -> tuple[float, float]:
    """Return (min planar speed, min forward speed) over one turn of the tracer."""
    rate = _norm(omega)
    side_hat = twist.axis_translation_v_perp_m_s
    side_speed = _norm(side_hat)
    side_hat_unit = tuple(c / side_speed for c in side_hat)
    e1 = _unit_perpendicular(twist.axis_hat)
    e2 = _cross(twist.axis_hat, e1)
    speeds: list[float] = []
    forward: list[float] = []
    for index in range(TRACER_PHASES):
        phase = TRACER_START_PHASE + 2.0 * math.pi * index / TRACER_PHASES
        offset = tuple(
            tracer_radius_m * (math.cos(phase) * e1[k] + math.sin(phase) * e2[k])
            for k in range(3)
        )
        orbital = _cross(twist.axis_hat, offset)
        velocity = tuple(rate * orbital[k] + side_hat[k] for k in range(3))
        speeds.append(_norm(velocity))
        forward.append(_dot(velocity, side_hat_unit))
    return min(speeds), min(forward)


def test_correction_1_the_reference_point_is_the_com_not_the_world_origin() -> None:
    omega = (0.0, 0.0, 50.0)
    v_cm = (2.5, -1.0, 12.0)
    result = analyze_com_twist_checked(omega, v_cm)
    assert result.reference_label == "from the COM"
    # q = P + (omega x v_P)/|omega|^2, evaluated at P = COM.
    assert result.offset_from_com_m == pytest.approx(
        (0.02, 0.05, 0.0), abs=COM_OFFSET_ATOL_M
    )
    assert result.pitch_m_per_rad == pytest.approx(0.24, abs=COM_OFFSET_ATOL_M)
    assert abs(_dot(result.axis_hat, result.offset_from_com_m)) <= COM_OFFSET_ATOL_M
    # A COM-relative offset cannot exist if the kernel accepts a world origin.
    names = tuple(inspect.signature(analyze_com_twist_checked).parameters)
    assert names == ("omega_rad_s", "v_cm_m_s", "thresholds")


def test_correction_2_isa_and_fha_stay_separate_and_fha_values_stay_out_of_v1() -> None:
    omega = (0.3, 0.1, 2.0)
    v_cm = (0.5, -0.2, 1.5)
    base = analyze_com_twist_checked(omega, v_cm)
    assert base.isa_basis == ("velocity", "Mozzi")
    assert base.fha_basis == ("displacement", "Chasles")
    # The ISA is a velocity-domain object: scaling the whole twist only
    # reparameterises time, so axis, pitch and radius must not move.
    for factor in (1e-3, 7.3, 1e3):
        scaled = analyze_com_twist_checked(
            tuple(factor * c for c in omega), tuple(factor * c for c in v_cm)
        )
        assert scaled.kind == base.kind
        for got, want in zip(scaled.axis_hat, base.axis_hat, strict=True):
            assert got == pytest.approx(want, rel=TWIST_SCALING_RTOL, abs=0.0)
        assert scaled.pitch_m_per_rad == pytest.approx(
            base.pitch_m_per_rad, rel=TWIST_SCALING_RTOL, abs=0.0
        )
        assert scaled.offset_d_m == pytest.approx(
            base.offset_d_m, rel=TWIST_SCALING_RTOL, abs=0.0
        )
    # v1 carries the FHA taxonomy only; no displacement-domain number sneaks in.
    fha_fields = {item.name for item in fields(ComTwistResult) if "fha" in item.name}
    assert fha_fields == {"fha_basis"}


def test_correction_3_moving_axis_axodes_and_tracer_trochoids() -> None:
    fixture = _fixture()
    preset = fixture["presets"]["football"]
    omega = tuple(preset["omega_rad_s"])
    v_cm = tuple(preset["v_cm_m_s"])
    rate = _norm(omega)
    twist = analyze_com_twist_checked(omega, v_cm, thresholds=_thresholds())
    assert twist.fixed_axode == "planar"
    assert twist.moving_axode == "cylindrical"
    assert twist.moving_axode_radius_m == twist.offset_d_m
    # The axis slides sideways at v_perp (orthogonal to the axis) while the
    # axial part v_parallel carries the pitch, and the two must reconstruct v_cm.
    assert (
        abs(_dot(twist.axis_hat, twist.axis_translation_v_perp_m_s))
        <= COM_OFFSET_ATOL_M
    )
    assert _norm(twist.axis_translation_v_perp_m_s) == pytest.approx(
        rate * twist.offset_d_m, rel=TWIST_SCALING_RTOL
    )
    assert twist.pitch_m_per_rad == pytest.approx(
        _dot(twist.axis_hat, v_cm) / rate, rel=TWIST_SCALING_RTOL
    )
    assert kernel.TRACER_RADIUS_FACTORS == (0.5, 1.0, 1.5)  # owner default
    for factor, curve in ((0.5, "curtate"), (1.0, "cycloid"), (1.5, "prolate")):
        radius = factor * twist.offset_d_m
        path = analyze_body_point_path(twist, radius, thresholds=_thresholds())
        assert path.curve == curve
        assert path.radial_ratio == pytest.approx(factor, rel=TWIST_SCALING_RTOL)
        assert path.axial_rise_per_rad_m == pytest.approx(
            twist.pitch_m_per_rad, rel=TWIST_SCALING_RTOL
        )
        slowest, least_forward = _planar_speed_extremes(twist, omega, radius)
        speed_atol = TRACER_MIN_SPEED_RTOL * rate * max(twist.offset_d_m, radius)
        separation = rate * abs(twist.offset_d_m - radius)
        assert slowest == pytest.approx(separation, rel=0.0, abs=speed_atol)
        # Curtate rolls forward, cycloid stalls at the cusp, prolate runs back.
        assert least_forward == pytest.approx(
            rate * (twist.offset_d_m - radius), rel=0.0, abs=speed_atol
        )


@pytest.mark.parametrize(
    ("preset_id", "expected"),
    [("football", PRESET_FOOTBALL), ("frisbee", PRESET_FRISBEE)],
)
def test_correction_4_scripted_presets_match_the_approved_numbers(
    preset_id: str, expected: tuple[float, float, float]
) -> None:
    preset = _fixture()["presets"][preset_id]
    result = analyze_com_twist_checked(
        preset["omega_rad_s"], preset["v_cm_m_s"], thresholds=_thresholds()
    )
    pitch, lead, radius = expected
    assert result.kind == "screw"
    assert result.pitch_m_per_rad == pytest.approx(pitch, abs=PRESET_RECORD_ATOL)
    assert result.lead_m_per_turn == pytest.approx(lead, abs=PRESET_RECORD_ATOL)
    assert result.offset_d_m == pytest.approx(radius, abs=PRESET_RECORD_ATOL)
    # Independent tolerances are required: the record rounds h and lead
    # separately, so the frisbee pair cannot reproduce the other at 4 decimals
    # even though the kernel derives lead from pitch exactly.
    assert abs(2.0 * math.pi * 0.0177 - 0.1109) > PRESET_RECORD_ATOL
    assert result.lead_m_per_turn == pytest.approx(
        2.0 * math.pi * result.pitch_m_per_rad, rel=PITCH_LEAD_RTOL
    )


def test_correction_5_pitch_is_m_per_rad_and_lead_is_m_per_turn() -> None:
    omega = (0.0, 0.0, 4.0)
    v_cm = (0.3, -0.1, 2.0)
    twist = analyze_com_twist_checked(omega, v_cm)
    assert twist.pitch_unit == "m/rad"
    assert twist.lead_unit == "m/turn"
    assert twist.lead_m_per_turn == pytest.approx(
        2.0 * math.pi * twist.pitch_m_per_rad, rel=PITCH_LEAD_RTOL
    )
    # One turn of the screw is one revolution of the body, so the lead is the
    # axial distance covered in 2*pi/|omega| seconds: h*|omega|*T = 2*pi*h.
    turn_s = 2.0 * math.pi / _norm(omega)
    axial_per_turn = _norm(twist.v_parallel_m_s) * turn_s
    assert axial_per_turn == pytest.approx(twist.lead_m_per_turn, rel=PITCH_LEAD_RTOL)


def test_correction_6_degeneracy_is_scale_aware_and_never_infinite() -> None:
    rate = 3e-9  # between the thresholds of the two length scales below
    small_scale_m, large_scale_m = 0.01, 10.0
    small = ThresholdConfig(
        length_scale_m=small_scale_m, eps_omega_abs=1e-12, eps_v_abs=1e-12, eps_rel=1e-9
    )
    large = ThresholdConfig(
        length_scale_m=large_scale_m, eps_omega_abs=1e-12, eps_v_abs=1e-12, eps_rel=1e-9
    )
    assert rate * THRESHOLD_PROBE_FACTOR < 1e-9 * 1.0 / small_scale_m
    assert rate > THRESHOLD_PROBE_FACTOR * 1e-9 * 1.0 / large_scale_m
    translated = analyze_com_twist_checked(
        (0.0, 0.0, rate), (1.0, 0.0, 0.0), thresholds=small
    )
    assert translated.kind == "pure-translation"
    screw = analyze_com_twist_checked(
        (0.0, 0.0, rate), (1.0, 0.0, 0.0), thresholds=large
    )
    assert screw.kind == "screw"
    at_rest = analyze_com_twist_checked(
        (0.0, 0.0, 1e-13), (1e-13, 0.0, 0.0), thresholds=large
    )
    assert at_rest.kind == "at-rest"
    for state in (translated, at_rest):
        assert state.pitch_m_per_rad is None and state.lead_m_per_turn is None
        payload = json.dumps(asdict(state), allow_nan=False)
        assert "Infinity" not in payload and "NaN" not in payload
    for value in (screw.pitch_m_per_rad, screw.lead_m_per_turn, screw.offset_d_m):
        assert value is not None and math.isfinite(value)


def test_correction_7_reciprocity_is_out_of_scope_for_v1() -> None:
    twist = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.4, 0.0, 1.0))
    assert twist.reciprocity_in_scope is False
    # Correction 7 removes a computation rather than constraining one, so its
    # executable form is an absence: no wrench, moment or reciprocal-product
    # surface may exist on the v1 kernel, because f.v_P + m_P.omega only means
    # something once a wrench and a shared reference point are paired.
    names = {name.lower() for name in dir(kernel)}
    assert not [name for name in names if "wrench" in name]
    assert not [name for name in names if "reciproc" in name and "scope" not in name]
    moment_fields = {
        item.name for item in fields(ComTwistResult) if "moment" in item.name
    }
    assert moment_fields == set()
    assert _fixture()["contract_metadata"]["reciprocity"] == {
        "in_scope_v1": False,
        "deferred_to": "AffineDrift",
    }


def test_body_point_path_rejects_a_bad_tracer_radius() -> None:
    twist = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.4, 0.0, 1.0))
    for bad in (-1.0, float("nan"), float("inf"), True, "0.2"):
        with pytest.raises(kernel.ScrewKernelContractError):
            analyze_body_point_path(twist, bad)


def test_body_point_path_rejects_a_forged_twist_state() -> None:
    # ComTwistResult is a public frozen dataclass, so a caller can hand-build
    # one that analyze_com_twist_checked would never emit. The classification
    # must recompute from validated inputs instead of trusting those fields:
    # a negative or non-finite axode radius and a non-finite pitch must not
    # leak into a BodyPointPath whose postcondition promises finite numbers.
    twist = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.4, 0.0, 1.0))
    forged_states = (
        {"offset_d_m": -0.2},
        {"offset_d_m": float("inf")},
        {"offset_d_m": float("nan")},
        {"offset_d_m": True},
        {"pitch_m_per_rad": float("inf")},
        {"pitch_m_per_rad": float("nan")},
        {"pitch_m_per_rad": True},
        {"pitch_m_per_rad": "0.5"},
    )
    for overrides in forged_states:
        forged = replace(twist, **overrides)
        with pytest.raises(kernel.ScrewKernelContractError):
            analyze_body_point_path(forged, 0.1)


def test_body_point_path_validates_the_twist_before_any_kind_returns() -> None:
    # The docstring promises that all inputs are validated before a
    # classification branch runs. The at-rest and pure-translation paths used to
    # return ahead of the offset and pitch checks, so a forged twist state of
    # either kind reached a return that looked like an ordinary answer. Each
    # refusal below names the field it is about, and the control at the end
    # requires the honest state to classify, so the guard cannot pass by
    # refusing every twist.
    at_rest = analyze_com_twist_checked((0.0, 0.0, 1e-13), (1e-13, 0.0, 0.0))
    translated = analyze_com_twist_checked((0.0, 0.0, 1e-13), (1.0, 0.0, 0.0))
    assert at_rest.kind == kernel.MOTION_AT_REST
    assert translated.kind == kernel.MOTION_PURE_TRANSLATION
    forged_states: tuple[tuple[dict[str, Any], str], ...] = (
        ({"offset_d_m": -0.25}, "BAD_TWIST_STATE"),
        ({"offset_d_m": math.nan}, "NON_FINITE_SCALAR"),
        ({"offset_d_m": math.inf}, "NON_FINITE_SCALAR"),
        ({"offset_d_m": True}, "BOOL_NOT_ALLOWED"),
        # At rest there is no axis to sit off and no rise along it, and a pure
        # translation has no rotation to offset, so the producer cannot emit a
        # nonzero offset for either kind even when the number is finite.
        ({"offset_d_m": 0.04}, "BAD_TWIST_STATE"),
        ({"pitch_m_per_rad": math.nan}, "NON_FINITE_SCALAR"),
        ({"pitch_m_per_rad": math.inf}, "NON_FINITE_SCALAR"),
        ({"pitch_m_per_rad": True}, "BOOL_NOT_ALLOWED"),
        # Likewise a pitch: only a screw carries one, so a pitch on either of
        # these kinds is a state the kernel can never produce.
        ({"pitch_m_per_rad": 0.4}, "BAD_TWIST_STATE"),
        ({"kind": "reciprocal"}, "BAD_TWIST_STATE"),
    )
    for base in (at_rest, translated):
        for overrides, code in forged_states:
            with pytest.raises(kernel.ScrewKernelContractError) as excinfo:
                analyze_body_point_path(replace(base, **overrides), 0.1)
            assert excinfo.value.code == code, f"{base.kind} {overrides}"
    for twist, curve in (
        (at_rest, kernel.CURVE_POINT),
        (translated, kernel.CURVE_STRAIGHT_LINE),
    ):
        assert analyze_body_point_path(twist, 0.1).curve == curve


def test_a_pitchless_screw_fails_closed_on_every_screw_path() -> None:
    # A pitch is part of the screw contract, so its absence must fail closed
    # rather than read as zero: the fixed-axis path is the one where a defaulted
    # zero pitch would silently turn a climbing line into a stationary point.
    # Guards unchanged behaviour -- this already passed before the ordering fix
    # and is kept because it pins the branch the refusal must precede.
    fixed_axis = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.0, 0.0, 1.0))
    assert fixed_axis.kind == kernel.MOTION_SCREW
    assert fixed_axis.offset_d_m == 0.0
    for radius in (0.0, 0.25):
        with pytest.raises(kernel.ScrewKernelContractError) as excinfo:
            analyze_body_point_path(replace(fixed_axis, pitch_m_per_rad=None), radius)
        assert excinfo.value.code == "BAD_TWIST_STATE"


def test_public_docstrings_separate_the_modelled_path_from_the_measured_twist() -> None:
    # The Lab draws a path from a prescribed construction -- a fixed screw, or the
    # rolling axis of the trochoid illustration -- and either one is a modelled
    # illustration, while the centre-of-mass twist is a single measured sample of a
    # motion that drifts continuously. The audit found the public wording let a
    # reader treat the two as the same object. The blocker is a wording contract, so
    # the phrases it asks for are pinned here.
    path_doc = " ".join((inspect.getdoc(kernel.BodyPointPath) or "").split())
    assert "modelled illustration" in path_doc
    assert "instantaneous centre-of-mass twist" in path_doc
    # The dataclass must also say which field is the path and which the twist.
    assert "curve" in path_doc and "instantaneous_motion" in path_doc
    entry_doc = " ".join((inspect.getdoc(analyze_com_twist_checked) or "").split())
    assert "instantaneous centre-of-mass twist" in entry_doc


def test_fixed_axis_zero_radius_zero_pitch_is_a_stationary_point_not_a_line() -> None:
    # Zero pitch plus zero radius is the one place where the instantaneous
    # twist and the trajectory it traces disagree: the body spins about an
    # axis through the point, so the twist is a pure rotation while the point
    # never moves. Calling that trajectory a straight line would report motion
    # where there is none.
    twist = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.0, 0.0, 0.0))
    assert twist.kind == "screw"
    assert twist.offset_d_m == 0.0
    assert twist.pitch_m_per_rad == 0.0
    path = analyze_body_point_path(twist, 0.0)
    assert path.curve == kernel.CURVE_POINT
    assert path.curve != kernel.CURVE_STRAIGHT_LINE
    assert path.instantaneous_motion == "pure-rotation"
    assert path.moving_axode_radius_m == 0.0
    assert path.axial_rise_per_rad_m == 0.0
    # An off-axis point under the same twist does move: it circles the axis.
    assert analyze_body_point_path(twist, 0.1).curve == kernel.CURVE_HELIX


def test_fixed_axis_on_axis_point_with_pitch_still_traces_an_axial_line() -> None:
    # The stationary-point rule must not swallow the case that really is a
    # line: a zero-radius point on a climbing axis moves along it.
    twist = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.0, 0.0, 1.0))
    assert twist.offset_d_m == 0.0
    assert twist.pitch_m_per_rad == pytest.approx(0.5, rel=TWIST_SCALING_RTOL)
    path = analyze_body_point_path(twist, 0.0)
    assert path.curve == kernel.CURVE_STRAIGHT_LINE
    assert path.instantaneous_motion == "screw"
    assert path.axial_rise_per_rad_m == pytest.approx(0.5, rel=TWIST_SCALING_RTOL)


def test_body_point_path_refusals_are_typed_and_a_valid_screw_still_classifies() -> (
    None
):
    # Every refusal must name the offending field with its own code, and the
    # guard must sit before the classification branches: a guard that rejects
    # everything would pass the refusal half of this test, so the control at
    # the end requires an ordinary screw to classify normally.
    twist = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.4, 0.0, 1.0))
    refusals: tuple[tuple[Any, str], ...] = (
        (lambda: analyze_body_point_path(twist, -1e-3), "BAD_TRACER_RADIUS"),
        (lambda: analyze_body_point_path(twist, float("nan")), "NON_FINITE_SCALAR"),
        (lambda: analyze_body_point_path(twist, float("inf")), "NON_FINITE_SCALAR"),
        (lambda: analyze_body_point_path(twist, True), "BOOL_NOT_ALLOWED"),
        (
            lambda: analyze_body_point_path(replace(twist, offset_d_m=-0.1), 0.1),
            "BAD_TWIST_STATE",
        ),
        (
            lambda: analyze_body_point_path(
                replace(twist, offset_d_m=float("nan")), 0.1
            ),
            "NON_FINITE_SCALAR",
        ),
        (
            lambda: analyze_body_point_path(
                replace(twist, offset_d_m=float("inf")), 0.1
            ),
            "NON_FINITE_SCALAR",
        ),
        (
            lambda: analyze_body_point_path(replace(twist, offset_d_m=True), 0.1),
            "BOOL_NOT_ALLOWED",
        ),
        (
            lambda: analyze_body_point_path(
                replace(twist, pitch_m_per_rad=float("nan")), 0.1
            ),
            "NON_FINITE_SCALAR",
        ),
        (
            lambda: analyze_body_point_path(
                replace(twist, pitch_m_per_rad=float("inf")), 0.1
            ),
            "NON_FINITE_SCALAR",
        ),
        (
            lambda: analyze_body_point_path(replace(twist, pitch_m_per_rad=True), 0.1),
            "BOOL_NOT_ALLOWED",
        ),
        # A screw without a pitch is not a screw: the trajectory cannot be
        # described, so a missing pitch is refused rather than treated as 0.
        (
            lambda: analyze_body_point_path(replace(twist, pitch_m_per_rad=None), 0.1),
            "BAD_TWIST_STATE",
        ),
    )
    for call, code in refusals:
        with pytest.raises(kernel.ScrewKernelContractError) as excinfo:
            call()
        assert excinfo.value.code == code
    control = analyze_body_point_path(twist, twist.offset_d_m)
    assert control.curve == kernel.CURVE_CYCLOID
    assert control.instantaneous_motion == "screw"
    assert control.radial_ratio == pytest.approx(1.0, rel=TWIST_SCALING_RTOL)

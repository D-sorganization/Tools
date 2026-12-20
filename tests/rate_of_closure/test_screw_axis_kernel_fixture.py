"""Python side of the Screw Axis Lab kernel fixture (#6393).

``screw_axis_kernel_v1.json`` holds a non-uniformly sampled three-joint series
from the Python reference. The web kernel ``screwAxisKernel.ts`` must match it
at every sample, endpoints included; this test keeps the stored values equal
to what ``analyze_joint_motion`` produces today.
"""

from __future__ import annotations

import ast
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rate_of_closure.screw_axis_kernel_ref import (
    ScrewKernelContractError,
    ThresholdConfig,
    _cross,
    analyze_com_twist_checked,
    validate_fixture_payload,
)
from rate_of_closure.simulation.screw_analysis import analyze_joint_motion

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/rate_of_closure/web/src/model/__fixtures__/screw_axis_kernel_v1.json"
)
REF_MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "src/rate_of_closure/screw_axis_kernel_ref.py"
)


def test_kernel_fixture_matches_python_reference() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    times = np.array(fixture["times_s"])
    spacing = np.diff(times)
    assert not np.allclose(spacing, spacing[0]), "fixture must be non-uniform"
    series = analyze_joint_motion(
        times, np.array(fixture["joint_positions_m"]), tuple(fixture["joint_ids"])
    )
    atol = float(fixture["tolerance"]["absolute"])
    expected = fixture["expected"]
    pairs = (
        (series.angular_velocity_rad_s, "angular_velocity_rad_s"),
        (series.contribution_velocity_m_s, "contribution_m_s"),
        (series.endpoint_velocity_m_s, "endpoint_velocity_m_s"),
        (series.reconstruction_residual_m_s, "residual_m_s"),
    )
    for actual, key in pairs:
        np.testing.assert_allclose(actual, expected[key], rtol=0, atol=atol)


def _load_strict_fixture() -> dict[str, Any]:
    raw = FIXTURE_PATH.read_text(encoding="utf-8")

    def bad(tok: str) -> None:
        raise ScrewKernelContractError("NON_FINITE_JSON", tok)

    payload: dict[str, Any] = json.loads(raw, parse_constant=bad)
    validate_fixture_payload(payload)
    return payload


def test_fixture_7fix_metadata_isa_fha_and_reciprocity_scope() -> None:
    fx = _load_strict_fixture()
    meta = fx["contract_metadata"]
    assert meta["reference_point_label"] == "from the COM"
    assert meta["taxonomy"]["ISA"] == {"domain": "velocity", "theorem": "Mozzi"}
    assert meta["taxonomy"]["FHA"] == {"domain": "displacement", "theorem": "Chasles"}
    assert meta["units"] == {"pitch": "m/rad", "lead": "m/turn"}
    assert meta["reciprocity"] == {"in_scope_v1": False, "deferred_to": "AffineDrift"}


@pytest.mark.parametrize(
    ("preset_id", "exp_h", "exp_lead", "exp_d_cm"),
    [("football", 0.3154, 1.9815, 4.43), ("frisbee", 0.0177, 0.1109, 20.18)],
)
def test_scripted_throw_presets_units_and_moving_axodes(
    preset_id: str, exp_h: float, exp_lead: float, exp_d_cm: float
) -> None:
    fx = _load_strict_fixture()
    cfg = ThresholdConfig(**fx["thresholds"])
    preset = fx["presets"][preset_id]
    res = analyze_com_twist_checked(
        preset["omega_rad_s"], preset["v_cm_m_s"], thresholds=cfg
    )
    assert res.kind == "screw" and res.reference_label == "from the COM"
    assert res.pitch_unit == "m/rad" and res.lead_unit == "m/turn"
    assert res.pitch_m_per_rad == pytest.approx(exp_h, abs=5e-4)
    assert res.lead_m_per_turn == pytest.approx(exp_lead, abs=5e-4)
    assert abs(res.lead_m_per_turn - 2.0 * math.pi * res.pitch_m_per_rad) <= 1e-12
    assert res.offset_d_m * 100.0 == pytest.approx(exp_d_cm, abs=5e-2)
    assert res.fixed_axode == "planar" and res.moving_axode == "cylindrical"
    assert res.moving_axode_radius_m == pytest.approx(res.offset_d_m, abs=1e-12)
    assert res.body_point_curve == "3d-trochoid"
    for i in range(3):
        assert (
            res.v_parallel_m_s[i] + res.axis_translation_v_perp_m_s[i]
        ) == pytest.approx(preset["v_cm_m_s"][i], abs=1e-12)


def test_com_offset_world_origin_invariance_and_reconstruction() -> None:
    omega = (0.0, 0.0, 50.0)
    v_cm = (2.5, -1.0, 12.0)
    res = analyze_com_twist_checked(omega, v_cm)
    dot = sum(a * b for a, b in zip(res.axis_hat, res.offset_from_com_m, strict=True))
    assert abs(dot) <= 1e-12
    h = res.pitch_m_per_rad
    assert h is not None
    neg_r = tuple(-c for c in res.offset_from_com_m)
    v_rec = tuple(h * w + c for w, c in zip(omega, _cross(omega, neg_r), strict=True))
    resid = math.sqrt(sum((a - b) ** 2 for a, b in zip(v_cm, v_rec, strict=True)))
    assert resid <= 1e-9


def test_three_state_scale_aware_degeneracy_never_emits_inf_or_nan() -> None:
    cfg = ThresholdConfig(
        length_scale_m=0.25, eps_omega_abs=1e-9, eps_v_abs=1e-9, eps_rel=1e-7
    )
    trans = analyze_com_twist_checked(
        (0.0, 0.0, 5e-6), (25.0, 0.0, 0.0), thresholds=cfg
    )
    assert trans.kind == "pure-translation"
    assert trans.pitch_m_per_rad is None and trans.lead_m_per_turn is None
    assert trans.offset_d_m == 0.0 and trans.axis_hat == (1.0, 0.0, 0.0)
    rest = analyze_com_twist_checked(
        (0.0, 0.0, 1e-12), (0.0, -1e-12, 0.0), thresholds=cfg
    )
    assert rest.kind == "at-rest"
    assert rest.pitch_m_per_rad is None and rest.lead_m_per_turn is None
    assert rest.axis_hat == (0.0, 0.0, 0.0)
    enc = [json.dumps(asdict(o), allow_nan=False) for o in (trans, rest)]
    assert all("-0.0" not in e and "Infinity" not in e and "NaN" not in e for e in enc)


@pytest.mark.parametrize(
    ("bad_omega", "bad_v"),
    [
        ((True, 0.0, 1.0), (1.0, 0.0, 0.0)),
        ((0.0, 0.0, 1.0), (False, 1.0, 0.0)),
        ((float("nan"), 0.0, 1.0), (1.0, 0.0, 0.0)),
        ((0.0, float("inf"), 1.0), (1.0, 0.0, 0.0)),
        ((0.0, 0.0, -float("inf")), (1.0, 0.0, 0.0)),
        ((10**400, 0.0, 1.0), (1.0, 0.0, 0.0)),
        ((1.0, 2.0), (1.0, 0.0, 0.0)),
    ],
)
def test_rejects_bool_nan_inf_overflow_and_bad_arity(
    bad_omega: object, bad_v: object
) -> None:
    with pytest.raises(ScrewKernelContractError):
        analyze_com_twist_checked(bad_omega, bad_v)


def test_cyclic_and_overdeep_fixture_guards_and_zero_ast_asserts() -> None:
    cyclic: dict[str, object] = {"presets": []}
    cyclic["self"] = cyclic
    with pytest.raises(ScrewKernelContractError, match="CYCLIC_PAYLOAD"):
        validate_fixture_payload(cyclic)
    deep: object = 1.0
    for _ in range(20):
        deep = [deep]
    with pytest.raises(ScrewKernelContractError, match="MAX_DEPTH_EXCEEDED"):
        validate_fixture_payload(deep, max_depth=16)
    tree = ast.parse(REF_MODULE_PATH.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []


@pytest.mark.parametrize(
    ("bad_omega", "bad_v"),
    [
        (("1.0", 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((None, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((complex(1.0, 0.0), 0.0, 0.0), (1.0, 0.0, 0.0)),
        ("123", (1.0, 0.0, 0.0)),
        (bytearray(b"abc"), (1.0, 0.0, 0.0)),
        (memoryview(b"abc"), (1.0, 0.0, 0.0)),
        ((1.0, 0.0, 0.0), bytearray(b"abc")),
        ((1.0, 0.0, 0.0), (1.0, None, 0.0)),
    ],
)
def test_rejects_wrong_scalar_and_container_types(
    bad_omega: object, bad_v: object
) -> None:
    with pytest.raises(ScrewKernelContractError):
        analyze_com_twist_checked(bad_omega, bad_v)


@pytest.mark.parametrize("bad_cfg", ["x", 123, {"eps_rel": 0.0}, (1.0,)])
def test_rejects_wrong_thresholds_type(bad_cfg: object) -> None:
    with pytest.raises(ScrewKernelContractError):
        analyze_com_twist_checked((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), thresholds=bad_cfg)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"length_scale_m": "1.0"},
        {"eps_rel": None},
        {"eps_omega_abs": complex(1e-9, 0)},
        {"length_scale_m": float("nan")},
        {"eps_rel": True},
    ],
)
def test_rejects_invalid_threshold_config_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ScrewKernelContractError):
        ThresholdConfig(**kwargs)  # type: ignore[arg-type]


def test_output_overflow_lead_fails_closed() -> None:
    cfg = ThresholdConfig(eps_omega_abs=1e-155, eps_rel=0.0)
    with pytest.raises(ScrewKernelContractError):
        analyze_com_twist_checked((1e-154, 0.0, 0.0), (5e153, 0.0, 0.0), thresholds=cfg)


def test_threshold_overflow_eps_w_fails_closed() -> None:
    cfg = ThresholdConfig(length_scale_m=1e-200, eps_rel=0.5)
    with pytest.raises(ScrewKernelContractError):
        analyze_com_twist_checked((1.0, 0.0, 0.0), (1e150, 0.0, 0.0), thresholds=cfg)


def test_threshold_overflow_eps_v_fails_closed() -> None:
    cfg = ThresholdConfig(length_scale_m=1e200, eps_omega_abs=1e160, eps_rel=0.5)
    with pytest.raises(ScrewKernelContractError):
        analyze_com_twist_checked((1e150, 0.0, 0.0), (10.0, 0.0, 0.0), thresholds=cfg)


def test_large_magnitude_never_emits_inf() -> None:
    # Finite correct result or contract error; never inf/nan leakage.
    cfg = ThresholdConfig(eps_omega_abs=1e-101, eps_rel=0.0)
    try:
        res = analyze_com_twist_checked(
            (1e-100, 0.0, 0.0), (0.0, 1e100, 0.0), thresholds=cfg
        )
    except ScrewKernelContractError:
        return
    assert math.isfinite(res.offset_d_m) and math.isfinite(res.moving_axode_radius_m)
    assert all(math.isfinite(c) for c in res.offset_from_com_m)  # type: ignore[arg-type]

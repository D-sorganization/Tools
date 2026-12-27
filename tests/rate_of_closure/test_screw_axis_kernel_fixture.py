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
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rate_of_closure.screw_axis_kernel_contract import _cross, validated_twist_state
from rate_of_closure.screw_axis_kernel_ref import (
    ScrewKernelContractError,
    ThresholdConfig,
    _motion_thresholds,
    analyze_com_twist_checked,
    validate_fixture_payload,
)
from rate_of_closure.simulation.screw_analysis import analyze_joint_motion

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/rate_of_closure/web/src/model/__fixtures__/screw_axis_kernel_v1.json"
)
# The kernel family: the public reference module plus the modules it was split
# into. Every one of them is -O-safe and holds no assert statement, so a contract
# violation raises instead of disappearing under ``python -O``.
KERNEL_MODULE_NAMES: tuple[str, ...] = (
    "screw_axis_kernel_ref.py",
    "screw_axis_kernel_contract.py",
    "screw_axis_kernel_fixed_path.py",
)
SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "rate_of_closure"
# scripts/check_file_size_budget.py enforces this cap on every changed file.
MODULE_FILE_SIZE_BUDGET_LOC = 500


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
    assert res.pitch_m_per_rad is not None and res.lead_m_per_turn is not None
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
    orbital = _cross(omega, res.offset_from_com_m)
    v_rec = tuple(h * w - c for w, c in zip(omega, orbital, strict=True))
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


def test_validated_twist_state_is_where_the_boundary_fields_are_read_together() -> None:
    # ComTwistResult is public and frozen, so every caller-constructed twist reaches
    # a consumer through validated_twist_state. Each refusal below names the boundary
    # item it is about: the scalar offset, the vector axis origin and the unit
    # direction. Nothing is repaired on the way in — a direction is never
    # renormalised and a length is never rounded to agree.
    honest = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.4, 0.0, 1.0))
    state = validated_twist_state(honest)
    assert state.kind == "screw"
    assert state.pitch_m_per_rad == pytest.approx(0.5, rel=1e-12)
    assert state.offset_d_m == pytest.approx(
        math.hypot(*state.offset_from_com_m), abs=1e-12
    )
    assert math.hypot(*state.axis_hat) == pytest.approx(1.0, abs=1e-12)
    forged_cases: tuple[tuple[object, str], ...] = (
        (replace(honest, offset_d_m=0.05), "BAD_TWIST_STATE"),
        (replace(honest, offset_from_com_m=(0.0, 0.4, 0.0)), "BAD_TWIST_STATE"),
        (replace(honest, offset_from_com_m=(0.0, math.nan, 0.0)), "NON_FINITE_SCALAR"),
        (replace(honest, offset_from_com_m="0.2"), "BAD_VEC3"),  # type: ignore[arg-type]
        (replace(honest, axis_hat=(0.0, 0.0, 2.0)), "BAD_TWIST_STATE"),
        (replace(honest, axis_hat=(0.0, 0.0, 0.0)), "BAD_TWIST_STATE"),
        (replace(honest, pitch_m_per_rad=None), "BAD_TWIST_STATE"),
        (replace(honest, kind="reciprocal"), "BAD_TWIST_STATE"),
    )
    for forged, code in forged_cases:
        with pytest.raises(ScrewKernelContractError) as excinfo:
            validated_twist_state(forged)  # type: ignore[arg-type]
        assert excinfo.value.code == code, forged


@pytest.mark.parametrize("module_name", KERNEL_MODULE_NAMES)
def test_every_kernel_module_is_assert_free_and_inside_the_size_budget(
    module_name: str,
) -> None:
    # The kernel is -O-safe by contract, so it refuses bad state with a typed error
    # instead of an assert that -O would strip. The same files are the ones the CI
    # file-size budget scans, and the budget is a hard cap: a module that grows
    # past it fails the check for the whole branch, so the split is pinned here
    # rather than left to the reviewer's eye.
    module_path = SRC_ROOT / module_name
    assert module_path.exists(), module_name
    source = module_path.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= MODULE_FILE_SIZE_BUDGET_LOC, module_name
    tree = ast.parse(source)
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []


def test_kernel_facade_still_exports_the_moved_closed_form() -> None:
    # The closed-form path moved to its own module, but callers import it from the
    # reference kernel, and ADR-003 keeps that surface stable. Identity, not merely
    # a same-named copy, is what proves the facade delegates.
    import importlib

    fixed_path = importlib.import_module("rate_of_closure.screw_axis_kernel_fixed_path")
    ref = importlib.import_module("rate_of_closure.screw_axis_kernel_ref")
    assert ref.fixed_screw_point_path is fixed_path.fixed_screw_point_path
    assert ref.analyze_com_twist_checked.__module__.endswith("screw_axis_kernel_ref"), (
        "the public twist entry stays on the reference kernel"
    )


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
    assert all(math.isfinite(c) for c in res.offset_from_com_m)


@pytest.mark.parametrize(
    "sample",
    json.loads(FIXTURE_PATH.with_name("screw_thresholds_v1.json").read_text("utf-8")),
    ids=lambda case: case["name"],
)
def test_com_threshold_parity(sample: dict[str, Any]) -> None:
    """Exact dyadic cutoffs must survive a tiny intermediate product."""
    from fractions import Fraction

    relative = Fraction(sample["eps_rel"])
    length = Fraction(sample["length_m"])
    speed = sample["speed_m_s"]
    spin = sample["omega_rad_s"]
    floor = sample["abs_floor"]
    assert max(floor, relative * Fraction(speed) / length) == sample["eps_omega_rad_s"]
    assert max(floor, relative * length * Fraction(spin)) == sample["eps_v_m_s"]
    thresholds = ThresholdConfig(sample["length_m"], floor, floor, sample["eps_rel"])
    assert _motion_thresholds(thresholds, spin, speed) == (
        sample["eps_omega_rad_s"],
        sample["eps_v_m_s"],
    )
    result = analyze_com_twist_checked((0, 0, spin), (speed, 0, 0), thresholds)
    assert result.kind == sample["kind"]
    assert result.body_point_curve == sample["curve"]


@pytest.mark.parametrize(
    "sample",
    json.loads(FIXTURE_PATH.with_name("screw_subnormal_v1.json").read_text("utf-8")),
    ids=lambda case: case["name"],
)
def test_subnormal_com_geometry(sample: dict[str, Any]) -> None:
    """A common power of two cancels from both omega·v/omega² and omega×v/omega²."""
    quantum = math.ulp(0.0)
    cfg = ThresholdConfig(eps_omega_abs=quantum, eps_v_abs=quantum, eps_rel=0)
    omega, velocity = sample["omega"], sample["velocity"]
    result = analyze_com_twist_checked(
        [value * quantum for value in omega],
        [value * quantum for value in velocity],
        cfg,
    )
    direction = omega if any(omega) else velocity
    assert result.kind == sample["kind"]
    assert result.pitch_m_per_rad == sample["pitch"]
    assert result.offset_from_com_m == tuple(sample["offset"])
    assert result.axis_hat == tuple(x / math.hypot(*direction) for x in direction)
    assert validated_twist_state(result).axis_hat == result.axis_hat
    assert tuple(
        parallel + transverse
        for parallel, transverse in zip(
            result.v_parallel_m_s, result.axis_translation_v_perp_m_s, strict=True
        )
    ) == tuple(value * quantum for value in velocity)


def test_subnormal_spin_rejects_unrepresentable_geometry() -> None:
    """A finite velocity can still require a pitch or offset outside binary64."""
    quantum = math.ulp(0.0)
    cfg = ThresholdConfig(eps_omega_abs=quantum, eps_rel=0)
    for speed in (1.0, 2.0**300):
        with pytest.raises(ScrewKernelContractError, match="NON_FINITE_SCALAR"):
            analyze_com_twist_checked((2 * quantum, 0, 0), (0, speed, 0), cfg)

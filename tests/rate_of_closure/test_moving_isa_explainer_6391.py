from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

import rate_of_closure.simulation.moving_isa_explainer_contract as mod
from rate_of_closure.screw_axis_kernel_ref import analyze_com_twist_checked
from rate_of_closure.simulation.moving_isa_explainer_contract import (
    AMBER_THREAD_LABEL,
    MovingIsaContractError,
    classify_endpoint_curve,
    evaluate_moving_isa_explainer,
    get_throw_preset,
    sample_explainer_trajectories,
)
from rate_of_closure.simulation.moving_isa_viewport_contract import (
    ViewportAuditSnapshot,
    verify_explainer_ui_contract,
)

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/rate_of_closure/web/src/model/__fixtures__/screw_axis_kernel_v1.json"
)


def _snap(width: int, height: int, **over: object) -> ViewportAuditSnapshot:
    vals: dict[str, object] = {
        "width_px": width,
        "height_px": height,
        "has_horizontal_overflow": False,
        "reference_label": "from the COM",
        "pitch_unit": "m/rad",
        "lead_unit": "m/turn",
        "isa_fha_separated": True,
        "real_tracer_first": True,
        "amber_thread_optional": True,
        "amber_thread_label": AMBER_THREAD_LABEL,
    }
    vals.update(over)
    return ViewportAuditSnapshot(**vals)  # type: ignore[arg-type]


def test_ac01_com_reference_and_isa_fha_taxonomy() -> None:
    res = evaluate_moving_isa_explainer((0.0, 0.0, 10.0), (1.0, 0.0, 2.0))
    assert res.reference_label == "from the COM"
    assert "origin" not in res.reference_label.lower()
    assert (res.taxonomy.isa_quantity, res.taxonomy.isa_attribution) == (
        "velocity",
        "Mozzi",
    )
    assert (res.taxonomy.fha_quantity, res.taxonomy.fha_attribution) == (
        "displacement",
        "Chasles",
    )


def test_ac02_three_state_discriminated_no_infinity() -> None:
    screw = evaluate_moving_isa_explainer((0.0, 0.0, 20.0), (1.0, 0.0, 4.0))
    trans = evaluate_moving_isa_explainer((0.0, 0.0, 0.0), (3.0, 4.0, 0.0))
    rest = evaluate_moving_isa_explainer((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert screw.kind == "screw"
    assert screw.pitch_m_per_rad is not None and math.isfinite(screw.pitch_m_per_rad)
    assert screw.lead_m_per_turn is not None and math.isfinite(screw.lead_m_per_turn)
    assert trans.kind == "pure-translation"
    assert trans.pitch_m_per_rad is None and trans.lead_m_per_turn is None
    assert trans.offset_d_m == 0.0
    assert rest.kind == "at-rest"
    assert rest.pitch_m_per_rad is None and rest.lead_m_per_turn is None


@pytest.mark.parametrize(
    ("name", "exp_h", "exp_lead", "exp_d_cm"),
    [("football", 0.3154, 1.9815, 4.43), ("frisbee", 0.0177, 0.1109, 20.18)],
)
def test_ac03_throw_presets_and_pitch_lead_units(
    name: str, exp_h: float, exp_lead: float, exp_d_cm: float
) -> None:
    preset = get_throw_preset(name)
    res = evaluate_moving_isa_explainer(preset.omega_rad_s, preset.v_cm_m_s)
    assert res.kind == "screw"
    assert res.pitch_unit == "m/rad" and res.lead_unit == "m/turn"
    assert res.pitch_m_per_rad is not None and res.lead_m_per_turn is not None
    assert math.isclose(
        res.lead_m_per_turn, 2.0 * math.pi * res.pitch_m_per_rad, abs_tol=1e-12
    )
    assert math.isclose(res.pitch_m_per_rad, exp_h, abs_tol=5e-4)
    assert math.isclose(res.lead_m_per_turn, exp_lead, abs_tol=5e-4)
    assert math.isclose(res.offset_d_m * 100.0, exp_d_cm, abs_tol=5e-3)


def test_ac04_moving_axis_axodes_and_tracer_precedence() -> None:
    preset = get_throw_preset("football")
    res = evaluate_moving_isa_explainer(preset.omega_rad_s, preset.v_cm_m_s)
    assert res.moving_axis is not None
    assert res.moving_axis.fixed_axode_kind == "planar"
    assert res.moving_axis.moving_axode_kind == "cylindrical"
    assert math.isclose(
        res.moving_axis.moving_axode_radius_m, res.offset_d_m, abs_tol=1e-12
    )
    traj = sample_explainer_trajectories(
        preset.omega_rad_s, preset.v_cm_m_s, (0.08, 0.0, 0.0), dt_s=0.01, n_steps=10
    )
    assert traj.real_tracer_first is True
    assert traj.amber_thread_optional is True
    assert traj.amber_thread_label == AMBER_THREAD_LABEL
    pairs = zip(traj.real_points_m[0], traj.frozen_screw_points_m[0], strict=True)
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in pairs)
    last = zip(traj.real_points_m[-1], traj.frozen_screw_points_m[-1], strict=True)
    assert any(abs(a - b) > 1e-4 for a, b in last)


@pytest.mark.parametrize(
    ("v_cm", "r0", "expected_curve"),
    [
        ((0.0, 0.0, 5.0), (0.1, 0.0, 0.0), "helix"),
        ((2.0, 0.0, 0.0), (0.2, 0.0, 0.0), "cycloid"),
        ((2.0, 0.0, 0.0), (0.1, 0.0, 0.0), "curtate"),
        ((2.0, 0.0, 0.0), (0.3, 0.0, 0.0), "prolate"),
    ],
)
def test_ac05_endpoint_curves_alpha_0_and_90(
    v_cm: tuple[float, float, float],
    r0: tuple[float, float, float],
    expected_curve: str,
) -> None:
    omega = (0.0, 0.0, 10.0)
    assert classify_endpoint_curve(omega, v_cm, r0) == expected_curve
    if expected_curve == "helix":
        traj = sample_explainer_trajectories(omega, v_cm, r0, dt_s=0.01, n_steps=5)
        for p_real, p_frz in zip(
            traj.real_points_m, traj.frozen_screw_points_m, strict=True
        ):
            assert all(
                math.isclose(a, b, abs_tol=1e-11)
                for a, b in zip(p_real, p_frz, strict=True)
            )


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0])
@pytest.mark.parametrize(
    ("ratio", "expected_curve"),
    [(0.5, "curtate"), (1.0, "cycloid"), (1.000001, "prolate")],
)
def test_ac05_trochoid_label_is_scale_invariant(
    scale: float, ratio: float, expected_curve: str
) -> None:
    # The label is the dimensionless r/d, so the same ratio at any physical
    # size must read the same; a metre-absolute band reads "cycloid" for every
    # ratio below the band once d is small.
    omega = (0.0, 0.0, 1.0)
    d = scale
    assert (
        classify_endpoint_curve(omega, (d, 0.0, 0.0), (ratio * d, 0.0, 0.0))
        == expected_curve
    )


def test_ac06_dual_viewport_ui_contract() -> None:
    desktop, mobile = _snap(1280, 800), _snap(390, 844)
    assert verify_explainer_ui_contract(desktop, mobile) is True
    bad = _snap(390, 844, has_horizontal_overflow=True)
    with pytest.raises(MovingIsaContractError):
        verify_explainer_ui_contract(desktop, bad)


def test_ac06_forged_snapshot_rejected() -> None:
    desktop, mobile = _snap(1280, 800), _snap(390, 844)
    forged = _snap(
        390,
        844,
        reference_label="from the origin",
        pitch_unit="m/turn",
        lead_unit="m/rad",
        isa_fha_separated=False,
    )
    with pytest.raises(MovingIsaContractError):
        verify_explainer_ui_contract(forged, mobile)
    with pytest.raises(MovingIsaContractError):
        verify_explainer_ui_contract(desktop, forged)


@pytest.mark.parametrize(
    "bad_val",
    [True, False, float("nan"), float("inf"), float("-inf"), "1.0", None, 10**400],
)
def test_ac07_rejects_bool_nonfinite_wrong_type(bad_val: object) -> None:
    with pytest.raises(MovingIsaContractError):
        evaluate_moving_isa_explainer((bad_val, 0.0, 1.0), (0.0, 0.0, 1.0))  # type: ignore[arg-type]
    with pytest.raises(MovingIsaContractError):
        bad_dt = sample_explainer_trajectories
        bad_dt(
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.1, 0.0, 0.0),
            dt_s=bad_val,  # type: ignore[arg-type]
            n_steps=5,
        )


@pytest.mark.parametrize(
    "bad_tol",
    [
        True,
        float("nan"),
        float("inf"),
        float("-inf"),
        "1e-9",
        None,
        10**400,
        0.0,
        -1.0,
        1.0,
    ],
)
def test_ac07_classify_rejects_invalid_tol(bad_tol: object) -> None:
    with pytest.raises(MovingIsaContractError):
        classify_endpoint_curve(
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
            (0.1, 0.0, 0.0),
            tol=bad_tol,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_steps", [0, -1, True, 1.5, 10_001])
def test_ac07_rejects_out_of_range_steps_and_negative_scale(bad_steps: object) -> None:
    with pytest.raises(MovingIsaContractError):
        sample_explainer_trajectories(
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.1, 0.0, 0.0),
            dt_s=0.01,
            n_steps=bad_steps,  # type: ignore[arg-type]
        )
    with pytest.raises(MovingIsaContractError):
        evaluate_moving_isa_explainer(
            (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), length_scale_m=0.0
        )


def test_ac07_ast_zero_assert_and_zero_print() -> None:
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    assert not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
        for n in ast.walk(tree)
    )


def test_ac08_huge_finite_twist_keeps_a_unit_axis_and_finite_path() -> None:
    # Every component is finite, so the input passes the type guards; squaring
    # them overflows. The axis must still be unit and no raw ValueError
    # (math.cos(inf)) may escape the sampler.
    omega, v_cm = (1e200, 0.0, 0.0), (0.0, 0.0, 1.0)
    res = evaluate_moving_isa_explainer(omega, v_cm)
    assert res.kind == "screw" and res.axis_hat is not None
    assert math.hypot(*res.axis_hat) == pytest.approx(1.0, abs=1e-12)
    traj = sample_explainer_trajectories(
        omega, v_cm, (1.0, 0.0, 0.0), dt_s=1e-3, n_steps=2
    )
    for point in traj.real_points_m + traj.frozen_screw_points_m:
        assert all(math.isfinite(c) for c in point)


def test_ac08_overflowing_magnitude_and_swept_angle_refused() -> None:
    with pytest.raises(MovingIsaContractError):
        evaluate_moving_isa_explainer((1.7e308, 1.7e308, 1.7e308), (0.0, 0.0, 1.0))
    with pytest.raises(MovingIsaContractError):
        sample_explainer_trajectories(
            (1e200, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), dt_s=1e200, n_steps=2
        )


def test_ac04_com_curve_reports_the_kernel_vocabulary() -> None:
    omega, v_cm = (0.0, 0.0, 10.0), (1.0, 0.0, 0.0)
    res = evaluate_moving_isa_explainer(omega, v_cm)
    assert res.moving_axis is not None
    assert (
        res.moving_axis.body_point_curve_kind
        == analyze_com_twist_checked(omega, v_cm).body_point_curve
    )


def test_ac03_presets_agree_with_the_landed_kernel_fixture() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for name, pinned in fixture["presets"].items():
        preset = get_throw_preset(name)
        assert preset.omega_rad_s == tuple(pinned["omega_rad_s"])
        assert preset.v_cm_m_s == tuple(pinned["v_cm_m_s"])

"""Failing-first pytest suite for Tools#6388 WSCG ZTCF/ZVCF decomposition verifier."""

from __future__ import annotations

import ast
import copy
import json
import math
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import Any, cast

import pytest

from scripts.wscg.verify_wscg_ztcf_zvcf_decomposition import (
    WscgDecompositionError,
    main,
    verify_ztcf_zvcf_decomposition,
)

MODULE_PATH = Path("scripts/wscg/verify_wscg_ztcf_zvcf_decomposition.py")


def _make_valid_decomposition_bundle() -> dict[str, object]:
    dt = 0.01
    time_s = [round(i * dt, 6) for i in range(141)]
    v0 = 0.0
    dv_ztcf = 0.0
    dv_zvcf = 0.0
    frames: list[dict[str, object]] = []
    prev_at_ztcf = 0.0
    prev_at_zvcf = 0.0

    for i, t in enumerate(time_s):
        # Frames with ||omega|| <= 1e-12 (frames 0 and 140) have ZVCF == 0
        omega_mag = 0.0 if i == 0 else 12.0 * math.sin(math.pi * i / 140.0)
        is_zero_vel = omega_mag <= 1e-12
        tangent = [1.0, 0.0, 0.0]
        tau_ztcf = [35.0 * math.sin(0.5 + t), 5.0, -2.0]
        tau_zvcf = (
            [0.0, 0.0, 0.0] if is_zero_vel else [0.15 * (omega_mag**2), -1.5, 0.5]
        )
        tau_total = [tau_ztcf[j] + tau_zvcf[j] for j in range(3)]

        control_operator = [
            [0.08 / 0.15, 0.0, 0.0],
            [0.0, 1.0 / 1.5, 0.0],
            [0.0, 0.0, 0.0],
        ]
        acc_ztcf = [22.0 + 8.0 * math.cos(t), 1.0, 0.0]
        acc_zvcf = (
            [0.0, 0.0, 0.0]
            if is_zero_vel
            else [
                control_operator[0][0] * tau_zvcf[0],
                control_operator[1][1] * tau_zvcf[1],
                0.0,
            ]
        )
        acc_total = [acc_ztcf[j] + acc_zvcf[j] for j in range(3)]

        at_ztcf = acc_ztcf[0]
        at_zvcf = acc_zvcf[0]
        at_total = at_ztcf + at_zvcf

        if i > 0:
            step = time_s[i] - time_s[i - 1]
            dv_ztcf += 0.5 * (prev_at_ztcf + at_ztcf) * step
            dv_zvcf += 0.5 * (prev_at_zvcf + at_zvcf) * step
        prev_at_ztcf = at_ztcf
        prev_at_zvcf = at_zvcf

        dv_total = dv_ztcf + dv_zvcf
        frames.append(
            {
                "omega_rad_s": [0.0, 0.0, 0.0 if omega_mag == 0.0 else omega_mag],
                "tangent_unit": tangent,
                "tau_ztcf_nm": tau_ztcf,
                "tau_zvcf_nm": tau_zvcf,
                "tau_control_nm": list(tau_zvcf),
                "control_operator": control_operator,
                "tau_total_nm": tau_total,
                "accel_ztcf_m_s2": acc_ztcf,
                "accel_zvcf_m_s2": acc_zvcf,
                "accel_total_m_s2": acc_total,
                "tangential_accel_m_s2": {
                    "ztcf": at_ztcf,
                    "zvcf": at_zvcf,
                    "total": at_total,
                },
                "speed_contrib_m_s": {
                    "ztcf": 0.0 if dv_ztcf == 0.0 else dv_ztcf,
                    "zvcf": 0.0 if dv_zvcf == 0.0 else dv_zvcf,
                    "total": 0.0 if dv_total == 0.0 else dv_total,
                },
                "clubhead_speed_m_s": 0.0
                if (v0 + dv_total) == 0.0
                else (v0 + dv_total),
            }
        )

    return {
        "panel_id": "th_1f8e40698912",
        "definition_tags": {"ztcf": "ztcf/1", "zvcf": "zvcf/2"},
        "impact_frame_index": 110,
        "targetward_unit": [1.0, 0.0, 0.0],
        "time_s": time_s,
        "frames": frames,
    }


def test_valid_141_decomposition_passes_and_preserves_input() -> None:
    bundle = _make_valid_decomposition_bundle()
    snapshot = copy.deepcopy(bundle)
    report = verify_ztcf_zvcf_decomposition(bundle)
    assert bundle == snapshot
    assert report.frame_count == 141
    assert report.impact_frame_index == 110
    assert report.max_torque_additivity_err_nm <= 1e-12
    assert report.max_accel_additivity_err_m_s2 <= 1e-12
    assert report.max_quadrature_err_m_s <= 1e-11
    assert report.impact_ztcf_speed_m_s + report.impact_zvcf_speed_m_s == pytest.approx(
        report.impact_total_speed_m_s,
        abs=1e-12,
    )


@pytest.mark.parametrize(
    "bad_scalar", [True, False, float("nan"), float("inf"), float("-inf"), -0.0, "1.0"]
)
def test_rejects_bool_nan_inf_and_neg_zero_scalars(bad_scalar: object) -> None:
    bundle = _make_valid_decomposition_bundle()
    bundle["frames"][10]["tau_ztcf_nm"][0] = bad_scalar  # type: ignore[index]
    with pytest.raises(WscgDecompositionError, match="INVALID_SCALAR"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_rejects_wrong_frame_count_and_non_monotonic_time() -> None:
    short = _make_valid_decomposition_bundle()
    short["frames"] = short["frames"][:140]  # type: ignore[index]
    with pytest.raises(WscgDecompositionError, match="FRAME_COUNT_ERROR"):
        verify_ztcf_zvcf_decomposition(short)

    stalled = _make_valid_decomposition_bundle()
    stalled["time_s"][40] = stalled["time_s"][39]  # type: ignore[index]
    with pytest.raises(WscgDecompositionError, match="NON_MONOTONIC_TIME"):
        verify_ztcf_zvcf_decomposition(stalled)


def test_rejects_torque_and_accel_additivity_drift() -> None:
    bad_tau = _make_valid_decomposition_bundle()
    bad_tau["frames"][50]["tau_total_nm"][0] += 1e-9  # type: ignore[index]
    with pytest.raises(WscgDecompositionError, match="ADDITIVITY_RESIDUAL_EXCEEDED"):
        verify_ztcf_zvcf_decomposition(bad_tau)

    bad_acc = _make_valid_decomposition_bundle()
    bad_acc["frames"][50]["accel_total_m_s2"][1] -= 1e-9  # type: ignore[index]
    with pytest.raises(WscgDecompositionError, match="ADDITIVITY_RESIDUAL_EXCEEDED"):
        verify_ztcf_zvcf_decomposition(bad_acc)


def test_rejects_tangential_projection_or_impact_sign_flip() -> None:
    flipped_proj = _make_valid_decomposition_bundle()
    flipped_proj["frames"][30]["tangential_accel_m_s2"]["ztcf"] *= -1.0  # type: ignore[index]
    with pytest.raises(WscgDecompositionError, match="TANGENTIAL_SIGN_MISMATCH"):
        verify_ztcf_zvcf_decomposition(flipped_proj)

    backward_impact = _make_valid_decomposition_bundle()
    backward_impact["targetward_unit"] = [-1.0, 0.0, 0.0]
    with pytest.raises(WscgDecompositionError, match="IMPACT_SIGN_CONVENTION_ERROR"):
        verify_ztcf_zvcf_decomposition(backward_impact)


def test_rejects_speed_contribution_quadrature_or_closure_mismatch() -> None:
    bad_quad = _make_valid_decomposition_bundle()
    bad_quad["frames"][80]["speed_contrib_m_s"]["zvcf"] += 1e-7  # type: ignore[index]
    with pytest.raises(WscgDecompositionError, match="SPEED_CONTRIBUTION_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bad_quad)

    bad_closure = _make_valid_decomposition_bundle()
    bad_closure["frames"][110]["clubhead_speed_m_s"] += 1e-6  # type: ignore[index]
    with pytest.raises(WscgDecompositionError, match="SPEED_CONTRIBUTION_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bad_closure)


def test_accepts_nonzero_zvcf_at_zero_angular_velocity() -> None:
    # ADR-0062: zvcf/2 is the control part H B tau, normally nonzero at rest.
    bundle = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    report = verify_ztcf_zvcf_decomposition(bundle)
    assert report.impact_zvcf_speed_m_s == pytest.approx(10.0, abs=1e-9)
    assert report.impact_ztcf_speed_m_s == 0.0


def _make_counterexample_bundle(initial_omega_rad_s: float) -> dict[str, object]:
    """1 kg point mass on a 1 m rod under constant 50 N m control torque.

    Tangential control accel = tau / (m * L) = 50 m/s^2 (zvcf/2);
    zero-control-torque drift accel is 0 (ztcf/1). Over 0.20 s the
    control part contributes 10 m/s of clubhead speed.
    """
    dt = 0.01
    time_s = [round(i * dt, 6) for i in range(141)]
    frames: list[dict[str, object]] = []
    dv_zvcf = 0.0
    prev_at_zvcf = 50.0
    for i, t in enumerate(time_s):
        at_zvcf = 50.0
        at_ztcf = 0.0
        if i > 0:
            dv_zvcf += 0.5 * (prev_at_zvcf + at_zvcf) * (time_s[i] - time_s[i - 1])
        prev_at_zvcf = at_zvcf
        dv_total = dv_zvcf
        frames.append(
            {
                "omega_rad_s": [0.0, 0.0, initial_omega_rad_s + 50.0 * t],
                "tangent_unit": [1.0, 0.0, 0.0],
                "tau_ztcf_nm": [0.0, 0.0, 0.0],
                "tau_zvcf_nm": [50.0, 0.0, 0.0],
                "tau_control_nm": [50.0, 0.0, 0.0],
                "control_operator": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "tau_total_nm": [50.0, 0.0, 0.0],
                "accel_ztcf_m_s2": [0.0, 0.0, 0.0],
                "accel_zvcf_m_s2": [50.0, 0.0, 0.0],
                "accel_total_m_s2": [50.0, 0.0, 0.0],
                "tangential_accel_m_s2": {
                    "ztcf": at_ztcf,
                    "zvcf": at_zvcf,
                    "total": at_ztcf + at_zvcf,
                },
                "speed_contrib_m_s": {
                    "ztcf": 0.0,
                    "zvcf": 0.0 if dv_zvcf == 0.0 else dv_zvcf,
                    "total": 0.0 if dv_total == 0.0 else dv_total,
                },
                "clubhead_speed_m_s": 0.0 if dv_total == 0.0 else dv_total,
            }
        )
    return {
        "definition_tags": {"ztcf": "ztcf/1", "zvcf": "zvcf/2"},
        "impact_frame_index": 20,
        "targetward_unit": [1.0, 0.0, 0.0],
        "time_s": time_s,
        "frames": frames,
    }


def test_counterexample_correct_booking_at_one_rad_s_passes() -> None:
    bundle = _make_counterexample_bundle(initial_omega_rad_s=1.0)
    report = verify_ztcf_zvcf_decomposition(bundle)
    assert report.impact_zvcf_speed_m_s == pytest.approx(10.0, abs=1e-9)
    assert report.impact_ztcf_speed_m_s == 0.0


def test_counterexample_swapped_labels_from_rest_rejected() -> None:
    bundle = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    frames = cast("list[dict[str, Any]]", bundle["frames"])
    for frame in frames:
        frame["tau_ztcf_nm"], frame["tau_zvcf_nm"] = (
            frame["tau_zvcf_nm"],
            frame["tau_ztcf_nm"],
        )
        frame["accel_ztcf_m_s2"], frame["accel_zvcf_m_s2"] = (
            frame["accel_zvcf_m_s2"],
            frame["accel_ztcf_m_s2"],
        )
        triad = cast("dict[str, Any]", frame["tangential_accel_m_s2"])
        triad["ztcf"], triad["zvcf"] = triad["zvcf"], triad["ztcf"]
        contrib = cast("dict[str, Any]", frame["speed_contrib_m_s"])
        contrib["ztcf"], contrib["zvcf"] = contrib["zvcf"], contrib["ztcf"]
    with pytest.raises(WscgDecompositionError, match="ZVCF_DEFINITION_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_forged_record_recomputed_from_inputs_rejected() -> None:
    # Forged claimed decomposition: torque booking contradicts tau_control_nm input.
    forged_tau = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    tau_frames = cast("list[dict[str, Any]]", forged_tau["frames"])
    tau_frames[3]["tau_zvcf_nm"] = [0.0, 0.0, 0.0]
    tau_frames[3]["tau_ztcf_nm"] = [50.0, 0.0, 0.0]
    with pytest.raises(WscgDecompositionError, match="ZVCF_DEFINITION_MISMATCH"):
        verify_ztcf_zvcf_decomposition(forged_tau)
    # Forged claimed speed contribution contradicts quadrature of tangential inputs.
    forged_speed = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    speed_frames = cast("list[dict[str, Any]]", forged_speed["frames"])
    speed_contrib = cast("dict[str, float]", speed_frames[20]["speed_contrib_m_s"])
    speed_contrib["zvcf"] += 1.0
    speed_contrib["total"] += 1.0
    with pytest.raises(WscgDecompositionError, match="SPEED_CONTRIBUTION_MISMATCH"):
        verify_ztcf_zvcf_decomposition(forged_speed)


def test_rejects_missing_tau_control_nm_on_all_or_some_frames() -> None:
    # Blocking (1): omitting tau_control_nm on all frames must fail closed even
    # when ztcf/zvcf labels are swapped from rest.
    missing_all = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    all_frames = cast("list[dict[str, Any]]", missing_all["frames"])
    for frame in all_frames:
        frame["tau_ztcf_nm"], frame["tau_zvcf_nm"] = (
            frame["tau_zvcf_nm"],
            frame["tau_ztcf_nm"],
        )
        frame["accel_ztcf_m_s2"], frame["accel_zvcf_m_s2"] = (
            frame["accel_zvcf_m_s2"],
            frame["accel_ztcf_m_s2"],
        )
        triad = cast("dict[str, Any]", frame["tangential_accel_m_s2"])
        triad["ztcf"], triad["zvcf"] = triad["zvcf"], triad["ztcf"]
        contrib = cast("dict[str, Any]", frame["speed_contrib_m_s"])
        contrib["ztcf"], contrib["zvcf"] = contrib["zvcf"], contrib["ztcf"]
        del frame["tau_control_nm"]
    with pytest.raises(WscgDecompositionError, match="INVALID_STRUCTURE"):
        verify_ztcf_zvcf_decomposition(missing_all)

    # Blocking (1): keeping tau_control_nm on frame 0 only (set to forged value)
    # and omitting it on remaining frames must fail closed.
    only_frame_zero = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    zero_frames = cast("list[dict[str, Any]]", only_frame_zero["frames"])
    for idx, frame in enumerate(zero_frames):
        frame["tau_ztcf_nm"], frame["tau_zvcf_nm"] = (
            frame["tau_zvcf_nm"],
            frame["tau_ztcf_nm"],
        )
        frame["accel_ztcf_m_s2"], frame["accel_zvcf_m_s2"] = (
            frame["accel_zvcf_m_s2"],
            frame["accel_ztcf_m_s2"],
        )
        triad = cast("dict[str, Any]", frame["tangential_accel_m_s2"])
        triad["ztcf"], triad["zvcf"] = triad["zvcf"], triad["ztcf"]
        contrib = cast("dict[str, Any]", frame["speed_contrib_m_s"])
        contrib["ztcf"], contrib["zvcf"] = contrib["zvcf"], contrib["ztcf"]
        if idx == 0:
            frame["tau_control_nm"] = list(cast("list[float]", frame["tau_zvcf_nm"]))
        else:
            del frame["tau_control_nm"]
    with pytest.raises(WscgDecompositionError, match="INVALID_STRUCTURE"):
        verify_ztcf_zvcf_decomposition(only_frame_zero)


def test_rejects_kinematic_only_label_swap_with_correct_torques() -> None:
    # Blocking (2): torques and tau_control_nm are correct, but accel, tangential
    # accel, and speed labels are swapped; must reject via H B tau recomputation.
    bundle = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    frames = cast("list[dict[str, Any]]", bundle["frames"])
    for frame in frames:
        frame["accel_ztcf_m_s2"], frame["accel_zvcf_m_s2"] = (
            frame["accel_zvcf_m_s2"],
            frame["accel_ztcf_m_s2"],
        )
        triad = cast("dict[str, Any]", frame["tangential_accel_m_s2"])
        triad["ztcf"], triad["zvcf"] = triad["zvcf"], triad["ztcf"]
        contrib = cast("dict[str, Any]", frame["speed_contrib_m_s"])
        contrib["ztcf"], contrib["zvcf"] = contrib["zvcf"], contrib["ztcf"]
    with pytest.raises(WscgDecompositionError, match="ZVCF_DEFINITION_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_rejects_missing_control_operator_on_all_or_some_frames() -> None:
    missing_all = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    for frame in cast("list[dict[str, Any]]", missing_all["frames"]):
        del frame["control_operator"]
    with pytest.raises(WscgDecompositionError, match="INVALID_STRUCTURE"):
        verify_ztcf_zvcf_decomposition(missing_all)

    missing_one = _make_counterexample_bundle(initial_omega_rad_s=0.0)
    del cast("list[dict[str, Any]]", missing_one["frames"])[5]["control_operator"]
    with pytest.raises(WscgDecompositionError, match="INVALID_STRUCTURE"):
        verify_ztcf_zvcf_decomposition(missing_one)


def test_accepts_and_validates_top_level_definition_tag_fallbacks() -> None:
    bundle = _make_valid_decomposition_bundle()
    del bundle["definition_tags"]
    bundle["ztcf_definition"] = "ztcf/1"
    bundle["zvcf_definition"] = "zvcf/2"
    report = verify_ztcf_zvcf_decomposition(bundle)
    assert report.frame_count == 141

    bundle["zvcf_definition"] = "zvcf/1"
    with pytest.raises(WscgDecompositionError, match="DEFINITION_TAG_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bundle)


@pytest.mark.parametrize(
    "tags",
    [
        None,
        {},
        {"ztcf": "ztcf/1"},
        {"zvcf": "zvcf/2"},
        {"ztcf": "ztcf/2", "zvcf": "zvcf/2"},
        {"ztcf": "ztcf/1", "zvcf": "zvcf/1"},
        {"ztcf": "ztcf/1", "zvcf": "zvcp/1"},
    ],
)
def test_rejects_missing_or_wrong_definition_tags(tags: object) -> None:
    bundle = _make_valid_decomposition_bundle()
    if tags is None:
        del bundle["definition_tags"]
    else:
        bundle["definition_tags"] = tags
    with pytest.raises(WscgDecompositionError, match="DEFINITION_TAG_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_wscg_explorer_readme_settles_drift_control_label_as_zvcp_1() -> None:
    readme = Path("src/web/wscg_explorer/README.md").read_text(encoding="utf-8")
    expected_line = (
        "- The pointwise DRIFT + CONTROL display is zvcp/1, distinct from "
        "canonical zvcf/2 (the control part H B tau); it has no integrated "
        "trajectory; quivers share one fixed MATLAB scale across frames."
    )
    assert expected_line in readme.splitlines()


def test_ast_hygiene_and_cli_exit_codes_under_python_o(tmp_path: Path) -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    prints = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
    ]
    assert prints == []

    good_path = tmp_path / "valid_decomp.json"
    good_path.write_text(
        json.dumps(_make_valid_decomposition_bundle()), encoding="utf-8"
    )
    assert main([str(good_path)]) == 0
    proc_ok = subprocess.run(
        [sys.executable, "-O", str(MODULE_PATH), str(good_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0

    bad_path = tmp_path / "nan_decomp.json"
    bad_path.write_text('{"time_s": [NaN]}', encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, "-O", str(MODULE_PATH), str(bad_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
    assert "INVALID_JSON" in proc_bad.stderr


def test_rejects_out_of_float_range_integer_as_contract_error() -> None:
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    bundle["frames"][10]["tau_ztcf_nm"][0] = 10**400
    with pytest.raises(WscgDecompositionError, match="INVALID_SCALAR"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_cli_exits_2_for_out_of_float_range_integer(tmp_path: Path) -> None:
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    bundle["frames"][10]["tau_ztcf_nm"][0] = 10**400
    path = tmp_path / "huge_int_decomp.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    assert main([str(path)]) == 2
    proc = subprocess.run(
        [sys.executable, "-O", str(MODULE_PATH), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr


def test_vec3_norm_stays_finite_for_huge_finite_components() -> None:
    from scripts.wscg.verify_wscg_ztcf_zvcf_decomposition import _vec3_norm

    norm = _vec3_norm((1e200, 1e200, 1e200))
    assert math.isfinite(norm)
    assert norm == pytest.approx(math.sqrt(3.0) * 1e200, rel=1e-12)


def test_exceeds_fails_closed_on_nonfinite_residual() -> None:
    from scripts.wscg.verify_wscg_ztcf_zvcf_decomposition import _exceeds

    assert _exceeds(float("nan"), 1e-12)
    assert _exceeds(float("inf"), 1e-12)
    assert _exceeds(-float("inf"), 1e-12)
    assert not _exceeds(0.5e-12, 1e-12)
    assert not _exceeds(1e-12, 1e-12)
    assert _exceeds(2e-12, 1e-12)


@pytest.mark.parametrize("bad_index", [True, False, 0, -1, 141, 1.5, "110", None])
def test_rejects_invalid_or_out_of_range_impact_frame_index(
    bad_index: object,
) -> None:
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    bundle["impact_frame_index"] = bad_index
    with pytest.raises(WscgDecompositionError, match="INVALID_STRUCTURE"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_rejects_wrong_container_types() -> None:
    with pytest.raises(WscgDecompositionError, match="INVALID_STRUCTURE"):
        verify_ztcf_zvcf_decomposition(cast(Any, ["not", "a", "mapping"]))

    bad_vec: dict[str, Any] = _make_valid_decomposition_bundle()
    bad_vec["frames"][5]["tau_ztcf_nm"] = "abc"
    with pytest.raises(WscgDecompositionError, match="INVALID_STRUCTURE"):
        verify_ztcf_zvcf_decomposition(bad_vec)


def test_additivity_tolerance_does_not_scale_with_vector_norm() -> None:
    """ADR-0062: tolerances are absolute and never widened by operand magnitude."""
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    frame = bundle["frames"][20]
    scale = 1e6
    frame["tau_ztcf_nm"] = [scale, 0.0, 0.0]
    frame["tau_zvcf_nm"] = [0.0, 0.0, 0.0]
    frame["tau_total_nm"] = [scale + 5e-7, 0.0, 0.0]
    with pytest.raises(WscgDecompositionError, match="ADDITIVITY_RESIDUAL_EXCEEDED"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_cancellation_cannot_hide_a_torque_residual() -> None:
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    frame = bundle["frames"][5]
    frame["tau_ztcf_nm"][0] += 1e12
    frame["tau_zvcf_nm"][0] -= 1e12 - 0.5
    with pytest.raises(WscgDecompositionError, match="ADDITIVITY_RESIDUAL_EXCEEDED"):
        verify_ztcf_zvcf_decomposition(bundle)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tau_ztcf_nm", [1e200, 0.0, 0.0]),
        ("tau_total_nm", [1e200, 1e200, 1e200]),
        ("accel_ztcf_m_s2", [1e200, 1e200, 1e200]),
    ],
)
def test_overflowing_vector_norms_fail_closed(field: str, value: list[float]) -> None:
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    bundle["frames"][5][field] = value
    with pytest.raises(WscgDecompositionError):
        verify_ztcf_zvcf_decomposition(bundle)


def test_huge_targetward_unit_is_not_a_unit_vector() -> None:
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    bundle["targetward_unit"] = [1e200, 0.0, 0.0]
    with pytest.raises(WscgDecompositionError, match="UNIT_TANGENT_ERROR"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_huge_frame_tangent_unit_is_not_a_unit_vector() -> None:
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    bundle["frames"][7]["tangent_unit"] = [1e200, 0.0, 0.0]
    with pytest.raises(WscgDecompositionError, match="UNIT_TANGENT_ERROR"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_test_suite_adds_no_type_ignore_beyond_the_main_baseline() -> None:
    """Review 6415912684: hostile inputs use cast(Any, ...), not new ignores."""
    with Path(__file__).open(encoding="utf-8") as handle:
        comments = [
            tok.string
            for tok in tokenize.generate_tokens(handle.readline)
            if tok.type == tokenize.COMMENT and "type: ignore" in tok.string
        ]
    # The 8 suppressions inherited from main; this change adds none.
    assert len(comments) <= 8, comments

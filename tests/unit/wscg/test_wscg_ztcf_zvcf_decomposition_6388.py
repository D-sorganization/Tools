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
        # ADR-0062: zvcf/2 is the zero-velocity counterfactual, so its
        # velocity-independent term (6.0) is non-zero at rest (omega == 0).
        omega_mag = 0.0 if i == 0 else 12.0 * math.sin(math.pi * i / 140.0)
        tangent = [1.0, 0.0, 0.0]
        tau_ztcf = [35.0 * math.sin(0.5 + t), 5.0, -2.0]
        tau_zvcf = [0.15 * (omega_mag**2), -1.5, 0.5]
        tau_total = [tau_ztcf[j] + tau_zvcf[j] for j in range(3)]

        acc_ztcf = [22.0 + 8.0 * math.cos(t), 1.0, 0.0]
        acc_zvcf = [6.0 + 0.08 * (omega_mag**2), -1.0, 0.0]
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
        "ztcf_tag": "ztcf/1",
        "zvcf_tag": "zvcf/2",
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


def test_probe1_valid_zvcf2_from_rest_passes() -> None:
    """ADR-0062 probe: zvcf/2 at rest is valid (no zero-velocity rejection)."""
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    assert bundle["frames"][0]["omega_rad_s"] == [0.0, 0.0, 0.0]
    assert bundle["frames"][0]["accel_zvcf_m_s2"][0] > 1.0
    report = verify_ztcf_zvcf_decomposition(bundle)
    assert report.frame_count == 141


def test_probe2_swapped_ztcf_zvcf_tags_rejected() -> None:
    """ADR-0062 probe: swapped ztcf/1 and zvcf/2 labels must be rejected."""
    bundle = _make_valid_decomposition_bundle()
    bundle["ztcf_tag"], bundle["zvcf_tag"] = bundle["zvcf_tag"], bundle["ztcf_tag"]
    with pytest.raises(WscgDecompositionError, match="LABEL_TAG_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bundle)


def test_probe3_forged_record_rejected_by_recomputation() -> None:
    """Forged frame keeps additivity/tags but fails recomputed projection."""
    bundle: dict[str, Any] = _make_valid_decomposition_bundle()
    bundle["frames"][60]["accel_zvcf_m_s2"][0] += 0.5
    bundle["frames"][60]["accel_total_m_s2"][0] += 0.5
    with pytest.raises(WscgDecompositionError, match="TANGENTIAL_SIGN_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bundle)


@pytest.mark.parametrize(
    "field,bad_tag",
    [
        ("ztcf_tag", "ztcf/2"),
        ("ztcf_tag", "zvcf/1"),
        ("zvcf_tag", "zvcf/1"),
        ("zvcf_tag", "ztcf/2"),
        ("ztcf_tag", ""),
        ("ztcf_tag", 1),
        ("zvcf_tag", True),
        ("zvcf_tag", None),
    ],
)
def test_rejects_wrong_or_nonstring_label_tags(field: str, bad_tag: object) -> None:
    bundle = _make_valid_decomposition_bundle()
    bundle[field] = bad_tag
    with pytest.raises(WscgDecompositionError, match="LABEL_TAG_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bundle)


@pytest.mark.parametrize("field", ["ztcf_tag", "zvcf_tag"])
def test_rejects_missing_label_tags(field: str) -> None:
    bundle = _make_valid_decomposition_bundle()
    del bundle[field]
    with pytest.raises(WscgDecompositionError, match="LABEL_TAG_MISMATCH"):
        verify_ztcf_zvcf_decomposition(bundle)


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

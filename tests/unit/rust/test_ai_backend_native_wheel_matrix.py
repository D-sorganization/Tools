"""TDD contract tests for the 3x4 ai_backend native wheel matrix validator (#5684)."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.ci.verify_ai_backend_native_wheel_matrix import (
    MatrixEvaluation,
    MatrixValidationError,
    main,
    verify_native_wheel_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = REPO_ROOT / "scripts" / "ci" / "verify_ai_backend_native_wheel_matrix.py"
SHA = "a" * 64
PY_TAGS = {"3.10": "cp310", "3.11": "cp311", "3.12": "cp312", "3.13": "cp313"}


def _qualified_cell(os_name: str, py_ver: str) -> dict[str, Any]:
    cp = PY_TAGS[py_ver]
    tag_map = {
        "linux": ("linux", f"{cp}-{cp}-manylinux_2_17_x86_64", "d-sorg-fleet"),
        "windows": ("win32", f"{cp}-{cp}-win_amd64", "d-sorg-win-native"),
        "macos": ("darwin", f"{cp}-{cp}-macosx_11_0_arm64", "d-sorg-mac-native"),
    }
    sys_plat, wtag, runner = tag_map[os_name]
    return {
        "os": os_name,
        "python_version": py_ver,
        "status": "QUALIFIED",
        "sys_platform": sys_plat,
        "wheel_tag": wtag,
        "runner_label": runner,
        "sha256": SHA,
        "size_bytes": 4096,
        "parity_max_abs_diff": 1e-6,
        "blocker": None,
    }


def _blocked_cell(os_name: str, py_ver: str) -> dict[str, Any]:
    return {
        "os": os_name,
        "python_version": py_ver,
        "status": "BLOCKED",
        "sys_platform": None,
        "wheel_tag": None,
        "runner_label": None,
        "sha256": None,
        "size_bytes": None,
        "parity_max_abs_diff": None,
        "blocker": {
            "code": "MISSING_NATIVE_RUNNER_CAPACITY",
            "reason": f"No {os_name} runner",
        },
    }


def _make_payload(
    *, blocked_oses: set[str] | frozenset[str] = frozenset({"macos"})
) -> dict[str, Any]:
    cells = [
        _blocked_cell(o, py) if o in blocked_oses else _qualified_cell(o, py)
        for o in ("linux", "windows", "macos")
        for py in ("3.10", "3.11", "3.12", "3.13")
    ]
    return {
        "schema_version": 1,
        "governance": {
            "matlab_runner_repurposed": False,
            "hosted_runners_enabled": False,
        },
        "cells": cells,
    }


def test_ac1_ac3_valid_matrix_reports_structured_macos_blocker() -> None:
    payload = _make_payload(blocked_oses={"macos"})
    snapshot = copy.deepcopy(payload)
    report = verify_native_wheel_matrix(payload)
    assert payload == snapshot and isinstance(report, MatrixEvaluation)
    assert (report.qualified_count, report.blocked_count, report.ready_to_close) == (
        8,
        4,
        False,
    )
    assert {b.os for b in report.blockers} == {"macos"}
    assert {b.code for b in report.blockers} == {"MISSING_NATIVE_RUNNER_CAPACITY"}

    full = verify_native_wheel_matrix(_make_payload(blocked_oses=set()))
    assert (full.qualified_count, full.blocked_count, full.ready_to_close) == (
        12,
        0,
        True,
    )


def test_ac1_rejects_missing_duplicate_or_unknown_cell() -> None:
    missing = _make_payload()
    missing["cells"].pop()
    with pytest.raises(MatrixValidationError) as exc1:
        verify_native_wheel_matrix(missing)
    assert exc1.value.code == "INCOMPLETE_MATRIX"

    dup = _make_payload()
    dup["cells"][-1] = copy.deepcopy(dup["cells"][0])
    with pytest.raises(MatrixValidationError) as exc2:
        verify_native_wheel_matrix(dup)
    assert exc2.value.code == "INCOMPLETE_MATRIX"

    unknown = _make_payload()
    unknown["cells"][0]["os"] = "freebsd"
    with pytest.raises(MatrixValidationError) as exc3:
        verify_native_wheel_matrix(unknown)
    assert exc3.value.code == "INCOMPLETE_MATRIX"


@pytest.mark.parametrize(
    ("target_os", "field", "bad_val"),
    [
        ("windows", "wheel_tag", "cp312-cp312-manylinux_2_17_x86_64"),
        ("macos", "wheel_tag", "cp312-cp312-linux_x86_64"),
        ("windows", "wheel_tag", "py3-none-any"),
        ("windows", "wheel_tag", "cp312-none-win_amd64"),
        ("windows", "sys_platform", "linux"),
        ("macos", "sys_platform", "win32"),
        ("linux", "wheel_tag", "cp311-cp311-manylinux_2_17_x86_64"),
        ("windows", "sha256", "not-a-sha256"),
    ],
)
def test_ac2_rejects_spoofed_tags_and_mismatched_sys_platform(
    target_os: str, field: str, bad_val: str
) -> None:
    payload = _make_payload(blocked_oses=set())
    cell = next(
        c
        for c in payload["cells"]
        if c["os"] == target_os and c["python_version"] == "3.12"
    )
    cell[field] = bad_val
    with pytest.raises(MatrixValidationError) as exc:
        verify_native_wheel_matrix(payload)
    assert exc.value.code == "SPOOFED_NATIVE_PROVENANCE"


@pytest.mark.parametrize(
    "patch",
    [
        {"blocker": {"code": "WRONG_CODE", "reason": "nope"}},
        {"blocker": {"code": "MISSING_NATIVE_RUNNER_CAPACITY", "reason": "   "}},
        {"blocker": None},
        {"wheel_tag": "cp310-cp310-macosx_11_0_arm64"},
        {"sys_platform": "darwin"},
        {"size_bytes": 4096},
    ],
)
def test_ac3_rejects_malformed_blocker_records(patch: dict[str, Any]) -> None:
    payload = _make_payload(blocked_oses={"macos"})
    blocked = next(
        c
        for c in payload["cells"]
        if c["os"] == "macos" and c["python_version"] == "3.10"
    )
    blocked.update(patch)
    with pytest.raises(MatrixValidationError) as exc:
        verify_native_wheel_matrix(payload)
    assert exc.value.code == "INVALID_BLOCKER_RECORD"


def test_ac3_rejects_qualified_blocker_and_recomputes_forged_verdicts() -> None:
    forged_cell = _make_payload(blocked_oses=set())
    forged_cell["cells"][0]["blocker"] = {
        "code": "MISSING_NATIVE_RUNNER_CAPACITY",
        "reason": "stale",
    }
    with pytest.raises(MatrixValidationError) as exc:
        verify_native_wheel_matrix(forged_cell)
    assert exc.value.code == "INVALID_BLOCKER_RECORD"

    forged = _make_payload(blocked_oses={"macos"})
    forged.update(
        {
            "ready_to_close": True,
            "qualified_count": 12,
            "blocked_count": 0,
            "blockers": [],
        }
    )
    report = verify_native_wheel_matrix(forged)
    assert (report.ready_to_close, report.qualified_count, report.blocked_count) == (
        False,
        8,
        4,
    )


@pytest.mark.parametrize(
    "bad_runner",
    ["matlab-win", "MATLAB_RUNNER", "windows-latest", "macos-14", "ubuntu-22.04"],
)
def test_ac4_rejects_matlab_and_hosted_runners(bad_runner: str) -> None:
    payload = _make_payload()
    payload["cells"][0]["runner_label"] = bad_runner
    with pytest.raises(MatrixValidationError) as exc:
        verify_native_wheel_matrix(payload)
    assert exc.value.code == "FORBIDDEN_RUNNER_POLICY"


@pytest.mark.parametrize(
    ("gov_field", "bad_val"),
    [
        ("matlab_runner_repurposed", True),
        ("hosted_runners_enabled", True),
        ("matlab_runner_repurposed", 0),
    ],
)
def test_ac4_rejects_governance_policy_violations(gov_field: str, bad_val: Any) -> None:
    payload = _make_payload()
    payload["governance"][gov_field] = bad_val
    with pytest.raises(MatrixValidationError) as exc:
        verify_native_wheel_matrix(payload)
    assert exc.value.code == "FORBIDDEN_RUNNER_POLICY"


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("size_bytes", True),
        ("size_bytes", False),
        ("size_bytes", 512),
        ("size_bytes", "4096"),
        ("size_bytes", float("inf")),
        ("parity_max_abs_diff", True),
        ("parity_max_abs_diff", float("nan")),
        ("parity_max_abs_diff", float("inf")),
        ("parity_max_abs_diff", float("-inf")),
        ("parity_max_abs_diff", -1e-9),
        ("parity_max_abs_diff", 1.0001e-5),
        ("parity_max_abs_diff", 10**400),
        ("parity_max_abs_diff", "0.0"),
        ("parity_max_abs_diff", None),
    ],
)
def test_ac5_rejects_bool_nan_inf_out_of_range_and_wrong_type(
    field: str, bad_val: Any
) -> None:
    payload = _make_payload()
    payload["cells"][0][field] = bad_val
    with pytest.raises(MatrixValidationError) as exc:
        verify_native_wheel_matrix(payload)
    assert exc.value.code == "INVALID_NUMERIC_FIELD"


@pytest.mark.parametrize("bad_version", [True, False, 0, 2, "1", 1.0, None])
def test_ac5_rejects_invalid_schema_version(bad_version: Any) -> None:
    payload = _make_payload()
    payload["schema_version"] = bad_version
    with pytest.raises(MatrixValidationError) as exc:
        verify_native_wheel_matrix(payload)
    assert exc.value.code == "INVALID_NUMERIC_FIELD"


def test_ac6_ast_no_assert_and_python_o_cli_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))
    blocked_file = tmp_path / "matrix.json"
    blocked_file.write_text(
        json.dumps(_make_payload(blocked_oses={"macos"})), encoding="utf-8"
    )
    proc = subprocess.run(
        [sys.executable, "-O", str(MODULE_PATH), "--input", str(blocked_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    out = json.loads(proc.stdout)
    assert out["ready_to_close"] is False and out["blocked_count"] == 4
    assert main(["--input", str(blocked_file), "--require-complete"]) == 2
    capsys.readouterr()

    complete_file = tmp_path / "complete.json"
    complete_file.write_text(
        json.dumps(_make_payload(blocked_oses=set())), encoding="utf-8"
    )
    assert main(["--input", str(complete_file), "--require-complete"]) == 0
    capsys.readouterr()

    nan_file = tmp_path / "nan.json"
    nan_file.write_text(
        json.dumps(_make_payload(blocked_oses=set())).replace("1e-06", "NaN", 1),
        encoding="utf-8",
    )
    assert main(["--input", str(nan_file)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and len(captured.err.strip().splitlines()) == 1
    assert json.loads(captured.err)["code"] == "INVALID_NUMERIC_FIELD"


def test_ac3_ac6_rejects_invalid_status_and_unreadable_or_non_object_cli_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_status = _make_payload()
    bad_status["cells"][0]["status"] = "SKIPPED"
    with pytest.raises(MatrixValidationError) as exc:
        verify_native_wheel_matrix(bad_status)
    assert exc.value.code == "INVALID_BLOCKER_RECORD"

    assert main(["--input", str(tmp_path / "missing.json")]) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "INVALID_INPUT"

    list_file = tmp_path / "list.json"
    list_file.write_text("[]", encoding="utf-8")
    assert main(["--input", str(list_file)]) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "INCOMPLETE_MATRIX"

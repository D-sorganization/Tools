"""TDD contract tests for the 3x4 ai_backend native wheel matrix validator (#5684)."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.ci.validate_ai_backend_native_matrix import (
    MatrixEvaluation,
    MatrixValidationError,
    main,
    platform_tag_is_supported,
    runner_label_is_native,
    validate_native_matrix_evidence,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = REPO_ROOT / "scripts" / "ci" / "ai_backend_native_matrix_schema.py"
PY_TAGS = {"3.10": "cp310", "3.11": "cp311", "3.12": "cp312", "3.13": "cp313"}
# sys_platform, runner arch, runner label, and platform tag per target OS. The
# labels and tags are ones the canonical gate accepts, so the differential
# tests below compare like with like.
OS_SPECS = {
    "linux": ("linux", "x86_64", "fleet-linux-01", "manylinux_2_17_x86_64"),
    "windows": ("win32", "AMD64", "fleet-win-native-01", "win_amd64"),
    "macos": ("darwin", "arm64", "fleet-mac-native-01", "macosx_11_0_arm64"),
}


def _digest(os_name: str, py_ver: str) -> str:
    """Distinct 64-hex digest per cell; reuse across cells is a spoof class."""
    return hashlib.sha256(f"{os_name}-{py_ver}".encode()).hexdigest()


def _qualified_cell(os_name: str, py_ver: str) -> dict[str, Any]:
    cp = PY_TAGS[py_ver]
    sys_plat, runner_arch, runner, plat = OS_SPECS[os_name]
    return {
        "os": os_name,
        "python_version": py_ver,
        "status": "QUALIFIED",
        "sys_platform": sys_plat,
        "wheel_tag": f"{cp}-{cp}-{plat}",
        "runner_label": runner,
        "runner_arch": runner_arch,
        "sha256": _digest(os_name, py_ver),
        "size_bytes": 4096,
        "parity_max_abs_diff": 1e-6,
        "parity_max_rel_diff": 1e-12,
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
        "runner_arch": None,
        "sha256": None,
        "size_bytes": None,
        "parity_max_abs_diff": None,
        "parity_max_rel_diff": None,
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
    report = validate_native_matrix_evidence(payload)
    assert payload == snapshot and isinstance(report, MatrixEvaluation)
    assert (
        report.qualified_count,
        report.blocked_count,
        report.all_cells_qualified,
        report.is_closure,
    ) == (8, 4, False, False)
    assert {b.os for b in report.blockers} == {"macos"}
    assert {b.code for b in report.blockers} == {"MISSING_NATIVE_RUNNER_CAPACITY"}

    full = validate_native_matrix_evidence(_make_payload(blocked_oses=set()))
    assert (
        full.qualified_count,
        full.blocked_count,
        full.all_cells_qualified,
        full.is_closure,
    ) == (12, 0, True, False)


def test_ac1_rejects_missing_duplicate_or_unknown_cell() -> None:
    missing = _make_payload()
    missing["cells"].pop()
    with pytest.raises(MatrixValidationError) as exc1:
        validate_native_matrix_evidence(missing)
    assert exc1.value.code == "INCOMPLETE_MATRIX"

    dup = _make_payload()
    dup["cells"][-1] = copy.deepcopy(dup["cells"][0])
    with pytest.raises(MatrixValidationError) as exc2:
        validate_native_matrix_evidence(dup)
    assert exc2.value.code == "INCOMPLETE_MATRIX"

    unknown = _make_payload()
    unknown["cells"][0]["os"] = "freebsd"
    with pytest.raises(MatrixValidationError) as exc3:
        validate_native_matrix_evidence(unknown)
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
        validate_native_matrix_evidence(payload)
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
        validate_native_matrix_evidence(payload)
    assert exc.value.code == "INVALID_BLOCKER_RECORD"


def test_ac3_rejects_qualified_blocker_and_recomputes_forged_verdicts() -> None:
    forged_cell = _make_payload(blocked_oses=set())
    forged_cell["cells"][0]["blocker"] = {
        "code": "MISSING_NATIVE_RUNNER_CAPACITY",
        "reason": "stale",
    }
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(forged_cell)
    assert exc.value.code == "INVALID_BLOCKER_RECORD"

    forged = _make_payload(blocked_oses={"macos"})
    forged.update(
        {
            "is_closure": True,
            "ready_to_close": True,
            "all_cells_qualified": True,
            "qualified_count": 12,
            "blocked_count": 0,
            "blockers": [],
        }
    )
    report = validate_native_matrix_evidence(forged)
    assert (
        report.is_closure,
        report.all_cells_qualified,
        report.qualified_count,
        report.blocked_count,
    ) == (False, False, 8, 4)


@pytest.mark.parametrize(
    "bad_runner",
    ["matlab-win", "MATLAB_RUNNER", "windows-latest", "macos-14", "ubuntu-22.04"],
)
def test_ac4_rejects_matlab_and_hosted_runners(bad_runner: str) -> None:
    payload = _make_payload()
    payload["cells"][0]["runner_label"] = bad_runner
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(payload)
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
        validate_native_matrix_evidence(payload)
    assert exc.value.code == "FORBIDDEN_RUNNER_POLICY"


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("size_bytes", True),
        ("size_bytes", False),
        ("size_bytes", 512),
        ("size_bytes", "4096"),
        ("size_bytes", float("inf")),
        ("size_bytes", 2**31),
        ("size_bytes", 10**400),
        ("parity_max_abs_diff", True),
        ("parity_max_abs_diff", float("nan")),
        ("parity_max_abs_diff", float("inf")),
        ("parity_max_abs_diff", float("-inf")),
        ("parity_max_abs_diff", -1e-9),
        ("parity_max_abs_diff", 1.0001e-5),
        ("parity_max_abs_diff", 10**400),
        ("parity_max_abs_diff", "0.0"),
        ("parity_max_abs_diff", None),
        ("parity_max_rel_diff", True),
        ("parity_max_rel_diff", float("nan")),
        ("parity_max_rel_diff", float("inf")),
        ("parity_max_rel_diff", float("-inf")),
        ("parity_max_rel_diff", -1e-9),
        ("parity_max_rel_diff", 1.0001e-9),
        ("parity_max_rel_diff", 1e-8),
        ("parity_max_rel_diff", 10**400),
        ("parity_max_rel_diff", "0.0"),
        ("parity_max_rel_diff", None),
    ],
)
def test_ac5_rejects_bool_nan_inf_out_of_range_and_wrong_type(
    field: str, bad_val: Any
) -> None:
    payload = _make_payload()
    payload["cells"][0][field] = bad_val
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(payload)
    assert exc.value.code == "INVALID_NUMERIC_FIELD"


@pytest.mark.parametrize("bad_version", [True, False, 0, 2, "1", 1.0, None])
def test_ac5_rejects_invalid_schema_version(bad_version: Any) -> None:
    payload = _make_payload()
    payload["schema_version"] = bad_version
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(payload)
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
        [
            sys.executable,
            "-O",
            "-m",
            "scripts.ci.validate_ai_backend_native_matrix",
            "--evidence-doc",
            str(blocked_file),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0
    out = json.loads(proc.stdout)
    assert (
        out["is_closure"] is False
        and out["all_cells_qualified"] is False
        and out["blocked_count"] == 4
    )

    complete_file = tmp_path / "complete.json"
    complete_file.write_text(
        json.dumps(_make_payload(blocked_oses=set())), encoding="utf-8"
    )
    assert main(["--evidence-doc", str(complete_file)]) == 0
    complete_out = json.loads(capsys.readouterr().out)
    assert (
        complete_out["is_closure"] is False
        and complete_out["all_cells_qualified"] is True
    )

    nan_file = tmp_path / "nan.json"
    nan_file.write_text(
        json.dumps(_make_payload(blocked_oses=set())).replace("1e-06", "NaN", 1),
        encoding="utf-8",
    )
    assert main(["--evidence-doc", str(nan_file)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and len(captured.err.strip().splitlines()) == 1
    assert json.loads(captured.err)["code"] == "INVALID_NUMERIC_FIELD"


def test_ac3_ac6_rejects_invalid_status_and_unreadable_or_non_object_cli_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_status = _make_payload()
    bad_status["cells"][0]["status"] = "SKIPPED"
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(bad_status)
    assert exc.value.code == "INVALID_BLOCKER_RECORD"

    assert main(["--evidence-doc", str(tmp_path / "missing.json")]) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "INVALID_INPUT"

    list_file = tmp_path / "list.json"
    list_file.write_text("[]", encoding="utf-8")
    assert main(["--evidence-doc", str(list_file)]) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "INCOMPLETE_MATRIX"


@pytest.mark.parametrize(
    ("target_os", "plat_tag"),
    [
        ("linux", "manylinux_bogus"),
        ("linux", "manylinux1_x86_64"),
        ("linux", "manylinux_2_5_x86_64"),
        ("linux", "linux_x86_64"),
        ("macos", "macosx_10_9_arm64"),
        ("windows", "win_arm64"),
    ],
)
def test_ac2_platform_tag_policy_matches_canonical_gate(
    target_os: str, plat_tag: str
) -> None:
    runner_arch = OS_SPECS[target_os][1]
    assert not platform_tag_is_supported(target_os, plat_tag, runner_arch)
    payload = _make_payload(blocked_oses=set())
    cell = next(
        c
        for c in payload["cells"]
        if c["os"] == target_os and c["python_version"] == "3.12"
    )
    cell["wheel_tag"] = f"cp312-cp312-{plat_tag}"
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(payload)
    assert exc.value.code == "SPOOFED_NATIVE_PROVENANCE"


@pytest.mark.parametrize(
    ("target_os", "label"),
    [
        ("windows", "windows"),
        ("linux", "ubuntu"),
        ("macos", "macos"),
        ("windows", "windows-latest"),
        ("linux", "matlab-runner"),
        ("linux", "d-sorg-fleet"),
        ("linux", "self-hosted-ubuntu-linux"),
    ],
)
def test_ac4_runner_label_policy_matches_canonical_gate(
    target_os: str, label: str
) -> None:
    assert not runner_label_is_native(target_os, label)
    payload = _make_payload(blocked_oses=set())
    cell = next(
        c
        for c in payload["cells"]
        if c["os"] == target_os and c["python_version"] == "3.12"
    )
    cell["runner_label"] = label
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(payload)
    assert exc.value.code == "FORBIDDEN_RUNNER_POLICY"


def test_ac2_rejects_reused_sha256_across_cells() -> None:
    payload = _make_payload(blocked_oses=set())
    digest = payload["cells"][0]["sha256"]
    for cell in payload["cells"][1:]:
        cell["sha256"] = digest
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(payload)
    assert exc.value.code == "SPOOFED_NATIVE_PROVENANCE"


@pytest.mark.parametrize("bad_arch", [None, 123, "sparc"])
def test_ac2_rejects_invalid_runner_arch(bad_arch: Any) -> None:
    payload = _make_payload(blocked_oses=set())
    payload["cells"][0]["runner_arch"] = bad_arch
    with pytest.raises(MatrixValidationError) as exc:
        validate_native_matrix_evidence(payload)
    assert exc.value.code == "SPOOFED_NATIVE_PROVENANCE"

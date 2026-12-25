"""Failing-first contract tests for the offline wheel retention/staleness gate.

Refs #5684. Offline only: no network and no repository mutation. Real
``python -O`` subprocesses exercise the CLI so the contracts are proven to hold
with ``assert`` statements stripped from the interpreter.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.ci.check_ai_backend_wheel_retention_expiry import (
    RetentionGateContractError,
    RetentionPolicy,
    evaluate_retention_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_ai_backend_wheel_retention_expiry.py"
NOW = dt.datetime(2026, 12, 19, tzinfo=dt.UTC)
PY_TAGS = ("cp310", "cp311", "cp312", "cp313")
OPEN_BLOCKER = "MISSING_NATIVE_RUNNER_CAPACITY"


def _span(created: str, expires: str) -> dict[str, Any]:
    return {"created_at": created, "expires_at": expires}


def _artifact(
    py: str = "cp312",
    *,
    meta_tag: str | None = None,
    runner_label: str = "d-sorg-win-native",
    created_at: str | None = "2026-11-19T00:00:00Z",
    expires_at: str | None = "2027-02-17T00:00:00Z",
    retention_days: Any = 90,
    artifact_id: Any = 1001,
    cross_compiled: bool = False,
    expired: bool = False,
    platform: str = "win_amd64",
    os_name: str = "Windows",
) -> dict[str, Any]:
    tag = f"{py}-{py}-{platform}"
    return {
        "artifact_id": artifact_id,
        "name": f"ai-backend-wheel-{os_name.lower()}-{platform}-{py}",
        "wheel_filename": f"ai_backend-0.1.0-{tag}.whl",
        "wheel_metadata_tag": meta_tag or tag,
        "os_family": os_name,
        "arch": platform,
        "python_tag": py,
        "runner_label": runner_label,
        "created_at": created_at,
        "expires_at": expires_at,
        "retention_days": retention_days,
        "cross_compiled": cross_compiled,
        "expired": expired,
    }


def _cell(target_id: str, status: str, **fields: Any) -> dict[str, Any]:
    return {
        "target_id": target_id,
        "status": status,
        "artifact": fields.get("artifact"),
        "blocker_code": fields.get("blocker"),
    }


def _payload(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {"schema_version": 1, "cells": cells}


def _snapshot(win_overrides: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    overrides = win_overrides or {}
    cells: list[dict[str, Any]] = []
    for index, py in enumerate(PY_TAGS, start=1):
        art = _artifact(py, artifact_id=1000 + index, **overrides.get(py, {}))
        cells.append(_cell(f"windows-win_amd64-{py}", "RETAINED", artifact=art))
        cells.append(_cell(f"macos-arm64-{py}", "OPEN", blocker=OPEN_BLOCKER))
    return _payload(cells)


def _codes(report: Any) -> set[str]:
    return {finding.code for finding in report.findings}


def _retained_pair(
    win_label: str = "d-sorg-win-native", mac_label: str = "fleet-mac-native-01"
) -> dict[str, Any]:
    """Both declared families fully RETAINED, so only the label under test bites."""
    cells: list[dict[str, Any]] = []
    for index, py in enumerate(PY_TAGS, start=1):
        cells.append(
            _cell(
                f"windows-win_amd64-{py}",
                "RETAINED",
                artifact=_artifact(
                    py, artifact_id=1000 + index, runner_label=win_label
                ),
            )
        )
        cells.append(
            _cell(
                f"macos-arm64-{py}",
                "RETAINED",
                artifact=_artifact(
                    py,
                    artifact_id=3000 + index,
                    runner_label=mac_label,
                    platform="macosx_11_0_arm64",
                    os_name="Darwin",
                ),
            )
        )
    return _payload(cells)


def _drop_family(family: str) -> dict[str, Any]:
    cells = [
        cell
        for cell in _snapshot()["cells"]
        if not cell["target_id"].startswith(f"{family}-")
    ]
    return _payload(cells)


def test_healthy_windows_retention_and_honest_open_macos_passes() -> None:
    report = evaluate_retention_snapshot(_snapshot(), now_utc=NOW)
    assert report.passed is True
    assert report.retained_count == 4
    assert report.open_count == 4
    assert report.expiring_soon_count == 0
    assert report.findings == ()


def test_flags_expiring_expired_stale_short_and_missing_retention() -> None:
    snap = _snapshot(
        {
            "cp310": _span("2026-09-25T00:00:00Z", "2026-12-24T00:00:00Z"),
            "cp311": _span("2026-09-20T00:00:00Z", "2026-12-19T00:00:00Z"),
            "cp312": {"expires_at": "2026-12-29T00:00:00Z", "retention_days": 40},
            "cp313": {"expires_at": None},
        }
    )
    report = evaluate_retention_snapshot(snap, now_utc=NOW)
    codes = _codes(report)
    assert report.passed is False
    assert {"ARTIFACT_EXPIRED", "ARTIFACT_STALE", "EXPIRING_SOON"} <= codes
    assert {"MISSING_RETENTION_METADATA", "RETENTION_WINDOW_TOO_SHORT"} <= codes
    assert report.expiring_soon_count == 1


def test_verdicts_are_recomputed_not_trusted_from_self_reported_flags() -> None:
    # Both records self-report a clean bill of health (expired=False,
    # cross_compiled=False, an honest 90-day window). The gate must fail them on
    # recomputed evidence: cp310 is past expires_at, cp311 ships a manylinux
    # dist-info tag under a win_amd64 filename.
    snap = _snapshot(
        {
            "cp310": _span("2026-09-10T00:00:00Z", "2026-12-09T00:00:00Z"),
            "cp311": {
                "cross_compiled": False,
                "meta_tag": "cp311-cp311-manylinux_2_17_x86_64",
            },
        }
    )
    report = evaluate_retention_snapshot(snap, now_utc=NOW)
    codes = _codes(report)
    assert report.passed is False
    assert {"ARTIFACT_EXPIRED", "WHEEL_METADATA_TAG_MISMATCH"} <= codes
    assert "CROSS_COMPILED_OR_LINUX_RENAMED" in codes
    targets = {finding.target_id for finding in report.findings}
    assert {"windows-win_amd64-cp310", "windows-win_amd64-cp311"} <= targets


def test_rejects_cross_compiled_linux_renamed_and_forbidden_runners() -> None:
    snap = _snapshot(
        {
            "cp310": {"meta_tag": "cp310-cp310-manylinux_2_17_x86_64"},
            "cp311": {"cross_compiled": True},
            "cp312": {"runner_label": "self-hosted-MATLAB-win"},
            "cp313": {"runner_label": "windows-latest"},
        }
    )
    report = evaluate_retention_snapshot(snap, now_utc=NOW)
    codes = _codes(report)
    assert report.passed is False
    assert {"FORBIDDEN_MATLAB_RUNNER", "FORBIDDEN_HOSTED_RUNNER"} <= codes
    assert "CROSS_COMPILED_OR_LINUX_RENAMED" in codes


def test_matrix_must_cover_all_interpreters_per_declared_family() -> None:
    # Dropping cp313 leaves both declared families short of the four
    # interpreters, and is the only defect present in the snapshot.
    snap = _snapshot()
    kept = [cell for cell in snap["cells"] if not cell["target_id"].endswith("cp313")]
    report = evaluate_retention_snapshot(_payload(kept), now_utc=NOW)
    assert report.passed is False
    assert _codes(report) == {"INCOMPLETE_INTERPRETER_MATRIX"}


@pytest.mark.parametrize("family", ["windows", "macos"])
def test_every_declared_os_family_must_be_present_in_the_snapshot(
    family: str,
) -> None:
    # Dropping a whole OS family is the fail-open hole this gate exists to
    # close: the surviving cells are individually clean, so only a
    # family-completeness rule can refuse the snapshot.
    report = evaluate_retention_snapshot(_drop_family(family), now_utc=NOW)
    assert report.passed is False
    assert _codes(report) == {"MISSING_OS_FAMILY"}
    assert [f.target_id for f in report.findings] == [family]


def test_a_missing_os_family_exits_non_zero_from_the_cli(tmp_path: Path) -> None:
    snapshot = tmp_path / "no-windows.json"
    snapshot.write_text(json.dumps(_drop_family("windows")), encoding="utf-8")
    result = _run_cli(snapshot)
    assert result.returncode == 1
    assert json.loads(result.stdout)["passed"] is False


@pytest.mark.parametrize(
    "label",
    [
        "unknown-runner-xyz",
        "d-sorg-fleet",
        "self-hosted-linux-x64",
        "fleet-mac-native-01",
        "d-sorg-win-docker-01",
        "D-SORG-WIN-NATIVE",
        "d-sorg-win-Linux",
        "d-sorg-win-Docker-01",
        "d-sorg-win-WSL",
        "d-sorg-win-VM",
        "d-sorg-win-NATIVE",
        "d-sorg-win-linux/1",
        "d-sorg-win- docker",
        "d-sorg-win-",
    ],
)
def test_runner_labels_outside_the_authorized_native_policy_are_refused(
    label: str,
) -> None:
    report = evaluate_retention_snapshot(_retained_pair(win_label=label), now_utc=NOW)
    refused = [f for f in report.findings if f.code == "UNAUTHORIZED_RUNNER_LABEL"]
    assert report.passed is False
    assert {f.target_id for f in refused} == {
        f"windows-win_amd64-{py}" for py in PY_TAGS
    }
    assert all(label in f.detail for f in refused)


@pytest.mark.parametrize(
    "label",
    ["fleet-mac-Docker", "fleet-mac-wsl", "fleet-mac-vm/1", "fleet-mac-"],
)
def test_mac_runner_labels_with_a_refused_token_or_empty_suffix_are_refused(
    label: str,
) -> None:
    report = evaluate_retention_snapshot(_retained_pair(mac_label=label), now_utc=NOW)
    refused = [f for f in report.findings if f.code == "UNAUTHORIZED_RUNNER_LABEL"]
    assert report.passed is False
    assert {f.target_id for f in refused} == {f"macos-arm64-{py}" for py in PY_TAGS}
    assert all(label in f.detail for f in refused)


def test_authorized_native_labels_are_accepted_for_both_os_families() -> None:
    report = evaluate_retention_snapshot(_retained_pair(), now_utc=NOW)
    assert report.findings == ()
    assert report.passed is True
    assert report.retained_count == 8


def test_open_cell_must_be_artifactless_with_the_honest_blocker() -> None:
    lying = _cell(
        "macos-arm64-cp310", "OPEN", artifact=_artifact("cp310", artifact_id=2001)
    )
    unexplained = _cell("macos-arm64-cp311", "OPEN", blocker="SOMETHING_ELSE")
    report = evaluate_retention_snapshot(_payload([lying, unexplained]), now_utc=NOW)
    bad = [
        finding for finding in report.findings if finding.code == "INVALID_OPEN_CELL"
    ]
    assert report.passed is False
    assert len(bad) == 2
    assert report.open_count == 2
    assert report.retained_count == 0


def test_thresholds_are_read_from_the_policy_not_literals() -> None:
    policy = RetentionPolicy(
        min_retention_days=90, warn_before_expiry_days=75.0, max_age_days=10
    )
    report = evaluate_retention_snapshot(_snapshot(), now_utc=NOW, policy=policy)
    assert {"ARTIFACT_STALE", "EXPIRING_SOON"} <= _codes(report)
    tighter = RetentionPolicy(min_retention_days=91)
    short = evaluate_retention_snapshot(_snapshot(), now_utc=NOW, policy=tighter)
    assert "RETENTION_WINDOW_TOO_SHORT" in _codes(short)
    late = _span("2026-11-19T00:00:00Z", "2027-02-18T00:00:00Z")
    skew = _snapshot({"cp313": late})
    strict = RetentionPolicy(window_consistency_tol_days=0.5)
    drift = evaluate_retention_snapshot(skew, now_utc=NOW, policy=strict)
    assert "RETENTION_WINDOW_INCONSISTENT" in _codes(drift)


@pytest.mark.parametrize(
    "bad_val", [True, False, math.nan, math.inf, -math.inf, -1, 0, "90"]
)
def test_numeric_contract_rejects_bool_nan_inf_out_of_range_and_wrong_type(
    bad_val: Any,
) -> None:
    with pytest.raises(RetentionGateContractError) as pol_exc:
        RetentionPolicy(min_retention_days=bad_val)  # type: ignore[arg-type]
    assert pol_exc.value.code == "INVALID_NUMERIC_FIELD"
    snap = _snapshot({"cp312": {"retention_days": bad_val}})
    with pytest.raises(RetentionGateContractError) as art_exc:
        evaluate_retention_snapshot(snap, now_utc=NOW)
    assert art_exc.value.code == "INVALID_NUMERIC_FIELD"


@pytest.mark.parametrize("bad_warn", [True, math.nan, math.inf, -0.5, 90.0, "14"])
def test_warn_window_and_naive_timestamp_contracts_fail_closed(bad_warn: Any) -> None:
    with pytest.raises(RetentionGateContractError):
        RetentionPolicy(min_retention_days=90, warn_before_expiry_days=bad_warn)
    naive_now = dt.datetime(2026, 12, 19)
    with pytest.raises(RetentionGateContractError) as ts_exc:
        evaluate_retention_snapshot(_snapshot(), now_utc=naive_now)
    assert ts_exc.value.code == "INVALID_TIMESTAMP"


def test_naive_reordered_or_absent_timestamps_fail_closed() -> None:
    naive = _snapshot({"cp312": {"created_at": "2026-11-19T00:00:00"}})
    with pytest.raises(RetentionGateContractError) as naive_exc:
        evaluate_retention_snapshot(naive, now_utc=NOW)
    assert naive_exc.value.code == "INVALID_TIMESTAMP"
    flipped = _snapshot({"cp312": {"created_at": "2027-03-01T00:00:00Z"}})
    with pytest.raises(RetentionGateContractError) as flip_exc:
        evaluate_retention_snapshot(flipped, now_utc=NOW)
    assert flip_exc.value.code == "INVALID_TIMESTAMP"


def test_payload_shell_must_be_a_versioned_snapshot() -> None:
    with pytest.raises(RetentionGateContractError) as empty_exc:
        evaluate_retention_snapshot({"schema_version": 1, "cells": []}, now_utc=NOW)
    assert empty_exc.value.code == "INVALID_SCHEMA"
    with pytest.raises(RetentionGateContractError) as ver_exc:
        evaluate_retention_snapshot({"schema_version": 2, "cells": [{}]}, now_utc=NOW)
    assert ver_exc.value.code == "INVALID_SCHEMA"


def _run_cli(input_file: Path) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-O", str(SCRIPT), "--input", str(input_file)]
    return subprocess.run(
        command + ["--now-utc", "2026-12-19T00:00:00Z"],
        capture_output=True,
        text=True,
        check=False,
    )


def test_python_o_cli_exit_codes_and_zero_bare_asserts(tmp_path: Path) -> None:
    source = Path(SCRIPT).read_text(encoding="utf-8")
    assert not [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Assert)]
    ok_file = tmp_path / "ok.json"
    ok_file.write_text(json.dumps(_snapshot()), encoding="utf-8")
    passed = _run_cli(ok_file)
    assert passed.returncode == 0 and json.loads(passed.stdout)["passed"] is True
    spending = _snapshot({"cp312": {"runner_label": "macos-14"}})
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps(spending), encoding="utf-8")
    flagged = _run_cli(bad_file)
    assert flagged.returncode == 1 and json.loads(flagged.stdout)["passed"] is False
    broken_file = tmp_path / "broken.json"
    broken_file.write_text('{"schema_version": 1}', encoding="utf-8")
    assert _run_cli(broken_file).returncode == 2


@pytest.mark.parametrize("target_id", ["windows-win_amd64-cp310", "macos-arm64-cp312"])
def test_artifact_must_match_the_cell_interpreter_and_os_family(
    target_id: str,
) -> None:
    clone = _cell(target_id, "RETAINED", artifact=_artifact("cp312"))
    report = evaluate_retention_snapshot(_payload([clone]), now_utc=NOW)
    assert "CELL_ARTIFACT_IDENTITY_MISMATCH" in _codes(report)


def test_future_created_at_and_duplicate_targets_fail_closed() -> None:
    future = _snapshot({"cp312": _span("2027-01-01T00:00:00Z", "2027-04-01T00:00:00Z")})
    with pytest.raises(RetentionGateContractError) as ts_exc:
        evaluate_retention_snapshot(future, now_utc=NOW)
    assert ts_exc.value.code == "INVALID_TIMESTAMP"
    cells = _snapshot()["cells"]
    with pytest.raises(RetentionGateContractError) as dup_exc:
        evaluate_retention_snapshot(_payload(cells + cells[:1]), now_utc=NOW)
    assert dup_exc.value.code == "INVALID_SCHEMA"


def test_oversized_integers_are_contract_errors_not_tracebacks(
    tmp_path: Path,
) -> None:
    huge = 10**400
    for field in ("min_retention_days", "max_age_days"):
        with pytest.raises(RetentionGateContractError) as pol_exc:
            RetentionPolicy(**{field: huge})  # type: ignore[arg-type]
        assert pol_exc.value.code == "INVALID_NUMERIC_FIELD"
    huge_file = tmp_path / "huge.json"
    snap = _snapshot({"cp312": {"retention_days": huge}})
    huge_file.write_text(json.dumps(snap), encoding="utf-8")
    result = _run_cli(huge_file)
    assert result.returncode == 2
    assert json.loads(result.stdout)["code"] == "INVALID_NUMERIC_FIELD"

"""Failing-first contract tests for the ai_backend native smoke matrix producer.

Refs #5684. No mocks: real ``CellSmokeInput`` values, the merged verifier as the
consumer, and a real ``python -O`` subprocess exercise every guard.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from scripts.ai_backend_smoke_matrix import (
    CellSmokeInput,
    SmokeMatrixError,
    build_smoke_matrix_manifest,
    merge_smoke_manifests,
)
from scripts.verify_ai_backend_wheel_manifest import verify_manifest_payload

GIT_SHA = "a" * 40
SHA256_OK = "b" * 64
UTC_TS = "2026-12-16T12:00:00Z"
SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ai_backend_smoke_matrix.py"
LINUX = {
    "expected_os": "Linux",
    "expected_arch": "x86_64",
    "runner_label": "d-sorg-fleet",
    "observed_os": "Linux",
    "observed_arch": "x86_64",
    "sysconfig_platform": "linux-x86_64",
    "wheel_filename": "ai_backend-0.1.0-cp312-cp312-manylinux_2_17_x86_64.whl",
    "wheel_tag": "cp312-cp312-manylinux_2_17_x86_64",
    "local_embeddings_max_abs_diff": 0.0,
}
MAC = {
    "expected_os": "Darwin",
    "expected_arch": "arm64",
    "runner_label": "d-sorg-mac-arm64-01",
    "observed_os": "Darwin",
    "observed_arch": "arm64",
    "sysconfig_platform": "macosx-14.0-arm64",
    "wheel_filename": "ai_backend-0.1.0-cp312-cp312-macosx_11_0_arm64.whl",
    "wheel_tag": "cp312-cp312-macosx_11_0_arm64",
}


def _make_cell(**overrides: Any) -> CellSmokeInput:
    base: dict[str, Any] = {
        "expected_os": "Windows",
        "expected_arch": "AMD64",
        "python_tag": "cp312",
        "runner_label": "d-sorg-win-native-01",
        "observed_os": "Windows",
        "observed_arch": "AMD64",
        "sysconfig_platform": "win-amd64",
        "python_version": "3.12.8",
        "wheel_filename": "ai_backend-0.1.0-cp312-cp312-win_amd64.whl",
        "wheel_tag": "cp312-cp312-win_amd64",
        "sha256": SHA256_OK,
        "size_bytes": 4096,
        "qualified_at_utc": UTC_TS,
        "tag_congruence": True,
        "ai_backend_exports": True,
        "rust_adapter_consumption": True,
        "local_embeddings_parity": True,
        "local_embeddings_max_abs_diff": 1.0e-5,
    }
    base.update(overrides)
    return CellSmokeInput(**base)


def _build(cells: list[CellSmokeInput]) -> dict[str, Any]:
    return build_smoke_matrix_manifest(
        cells, git_sha=GIT_SHA, crate_version="0.1.0", generated_at_utc=UTC_TS
    )


def _expect_code(code: str, cells: list[CellSmokeInput]) -> None:
    with pytest.raises(SmokeMatrixError) as exc:
        _build(cells)
    assert exc.value.code == code


def test_emits_12_cell_schema_v2_with_honest_open_blockers() -> None:
    manifest = _build([_make_cell(**LINUX)])
    assert manifest["schema_version"] == 2
    assert manifest["governance"]["matlab_runner_repurposed"] is False
    assert manifest["governance"]["hosted_runners_enabled"] is False
    ids = [t["target_id"] for t in manifest["targets"]]
    assert len(ids) == 12 and ids == sorted(ids)
    by_id = {t["target_id"]: t for t in manifest["targets"]}
    assert by_id["linux-x86_64-cp312"]["status"] == "QUALIFIED"
    for tid in ("windows-win_amd64-cp312", "macos-arm64-cp313"):
        assert by_id[tid]["status"] == "OPEN"
        assert by_id[tid]["observed"] is None
        assert by_id[tid]["runner_label"] is None
        assert by_id[tid]["blocker"]["code"] == "MISSING_NATIVE_RUNNER_CAPACITY"
    report = verify_manifest_payload(manifest)
    assert (report.qualified_count, report.open_count) == (1, 11)


@pytest.mark.parametrize(
    "overrides",
    [
        {"observed_os": "Linux"},
        {"observed_arch": "x86_64"},
        {"wheel_tag": "cp312-cp312-manylinux_2_17_x86_64"},
        {"wheel_tag": "cp311-cp311-win_amd64"},
        {"wheel_tag": "py3-none-any"},
        {"wheel_filename": "ai_backend-0.1.0-cp312-cp312-macosx_11_0_arm64.whl"},
    ],
)
def test_rejects_spoofed_os_arch_or_wheel_tag(overrides: dict[str, Any]) -> None:
    _expect_code("SPOOFED_PLATFORM_OR_TAG", [_make_cell(**overrides)])


@pytest.mark.parametrize(
    "bad_label",
    ["matlab-win-01", "MATLAB_RUNNER", "windows-latest", "macos-14", "ubuntu-22.04"],
)
def test_rejects_forbidden_matlab_and_hosted_runner_labels(bad_label: str) -> None:
    _expect_code("FORBIDDEN_RUNNER_LABEL", [_make_cell(runner_label=bad_label)])


@pytest.mark.parametrize("name", ["../evil.whl", "sub/x.whl", "ai_backend.tar.gz"])
def test_rejects_path_unsafe_wheel_filenames(name: str) -> None:
    _expect_code("INVALID_WHEEL_FILENAME", [_make_cell(wheel_filename=name)])


@pytest.mark.parametrize(
    "overrides",
    [
        {"local_embeddings_max_abs_diff": 1.0001e-5},
        {"local_embeddings_max_abs_diff": -1e-9},
        {"local_embeddings_max_abs_diff": float("nan")},
        {"local_embeddings_max_abs_diff": float("inf")},
        {"local_embeddings_max_abs_diff": True},
        {"rust_adapter_consumption": False},
        {"tag_congruence": 1},
        {"size_bytes": True},
        {"size_bytes": 512},
        {"sha256": "B" * 64},
    ],
)
def test_rejects_parity_drift_and_non_strict_types(overrides: dict[str, Any]) -> None:
    _expect_code("SMOKE_PARITY_VIOLATION", [_make_cell(**overrides)])


def test_rejects_duplicate_cell_results_and_bad_envelope() -> None:
    _expect_code("DUPLICATE_CELL_RESULT", [_make_cell(), _make_cell()])
    with pytest.raises(SmokeMatrixError) as exc:
        build_smoke_matrix_manifest([], git_sha="A" * 40, crate_version="0.1.0")
    assert exc.value.code == "INVALID_ENVELOPE"


def test_merge_upgrades_open_preserves_qualified_and_rejects_sha_mismatch() -> None:
    base = _build([_make_cell()])
    snapshot = json.dumps(base, sort_keys=True)
    merged = merge_smoke_manifests(base, [_make_cell(**MAC)], generated_at_utc=UTC_TS)
    assert json.dumps(base, sort_keys=True) == snapshot
    by_id = {t["target_id"]: t for t in merged["targets"]}
    assert by_id["windows-win_amd64-cp312"]["status"] == "QUALIFIED"
    assert by_id["macos-arm64-cp312"]["status"] == "QUALIFIED"
    assert by_id["macos-arm64-cp313"]["status"] == "OPEN"
    assert verify_manifest_payload(merged).qualified_count == 2
    assert merge_smoke_manifests(merged, [], generated_at_utc=UTC_TS) == merged

    with pytest.raises(SmokeMatrixError) as exc:
        merge_smoke_manifests(merged, [_make_cell(sha256="c" * 64)])
    assert exc.value.code == "DUPLICATE_CELL_RESULT"
    with pytest.raises(SmokeMatrixError) as exc:
        merge_smoke_manifests(
            {**base, "git_sha": "c" * 40}, [_make_cell(**MAC)], expected_git_sha=GIT_SHA
        )
    assert exc.value.code == "GIT_SHA_MISMATCH"


def _run_cli(in_file: Path, out_file: Path) -> subprocess.CompletedProcess[str]:
    args = ["--git-sha", GIT_SHA, "--crate-version", "0.1.0"]
    args += ["--input", str(in_file), "--output", str(out_file)]
    return subprocess.run(
        [sys.executable, "-O", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_python_dash_O_emits_manifest_and_fails_closed(tmp_path: Path) -> None:
    in_file = tmp_path / "win_cp312.json"
    out_file = tmp_path / "manifest.json"
    in_file.write_text(json.dumps(asdict(_make_cell())), encoding="utf-8")
    ok = _run_cli(in_file, out_file)
    assert ok.returncode == 0, ok.stderr
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert verify_manifest_payload(written).qualified_count == 1

    bad_file = tmp_path / "spoofed.json"
    bad_cell = asdict(_make_cell(runner_label="windows-latest"))
    bad_file.write_text(json.dumps(bad_cell), encoding="utf-8")
    fail = _run_cli(bad_file, tmp_path / "never.json")
    assert fail.returncode == 1
    assert json.loads(fail.stderr)["code"] == "FORBIDDEN_RUNNER_LABEL"
    assert not (tmp_path / "never.json").exists()

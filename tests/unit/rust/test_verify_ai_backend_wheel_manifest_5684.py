"""Failing-first contract tests for the ai_backend wheelhouse manifest verifier.

Refs #5684: a wheelhouse manifest may only call a cell QUALIFIED when native
provenance, smoke parity and on-disk bytes all agree; unprovisioned cells stay
honestly OPEN. No mocks: real files in ``tmp_path`` and a real ``python -O``
subprocess exercise the guards.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from scripts.verify_ai_backend_wheel_manifest import (
    ManifestVerificationError,
    ManifestVerificationReport,
    verify_manifest_file,
    verify_manifest_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "verify_ai_backend_wheel_manifest.py"
GIT_SHA = "0123456789abcdef0123456789abcdef01234567"
WHEEL_BYTES = b"PK\x03\x04" + b"\x00" * 2044  # deterministic 2048-byte fixture
WHEEL_SHA256 = hashlib.sha256(WHEEL_BYTES).hexdigest()
PY_TAGS = ("cp310", "cp311", "cp312", "cp313")
PLATFORMS = (
    ("linux-x86_64", "Linux", "x86_64", True),
    ("windows-win_amd64", "Windows", "AMD64", False),
    ("macos-arm64", "Darwin", "arm64", False),
)
LINUX_PLATFORM_TAG = "manylinux_2_17_x86_64"


def _qualified_cell(target_id: str, os_name: str, arch: str, py: str) -> dict:
    wheel = f"ai_backend-0.1.0-{py}-{py}-{LINUX_PLATFORM_TAG}.whl"
    return {
        "target_id": target_id,
        "status": "QUALIFIED",
        "expected_os": os_name,
        "expected_arch": arch,
        "python_tag": py,
        "runner_label": "d-sorg-fleet",
        "blocker": None,
        "observed": {
            "os": os_name,
            "arch": arch,
            "wheel_filename": wheel,
            "wheel_tag": f"{py}-{py}-{LINUX_PLATFORM_TAG}",
            "sha256": WHEEL_SHA256,
            "size_bytes": len(WHEEL_BYTES),
            "smoke_checks": {
                "tag_congruence": True,
                "ai_backend_exports": True,
                "rust_adapter_consumption": True,
                "local_embeddings_parity": True,
            },
        },
    }


def _open_cell(target_id: str, os_name: str, arch: str, py: str) -> dict:
    return {
        "target_id": target_id,
        "status": "OPEN",
        "expected_os": os_name,
        "expected_arch": arch,
        "python_tag": py,
        "runner_label": None,
        "observed": None,
        "blocker": {"code": "MISSING_NATIVE_RUNNER_CAPACITY"},
    }


def _build_valid_manifest() -> dict[str, Any]:
    targets = []
    for slug, os_name, arch, is_qualified in PLATFORMS:
        for py in PY_TAGS:
            build = _qualified_cell if is_qualified else _open_cell
            targets.append(build(f"{slug}-{py}", os_name, arch, py))
    return {
        "schema_version": 2,
        "package_name": "ai-backend",
        "crate_version": "0.1.0",
        "git_sha": GIT_SHA,
        "governance": {
            "matlab_runner_repurposed": False,
            "hosted_runners_enabled": False,
        },
        "targets": targets,
    }


def _populate_wheelhouse(tmp_path: Path, payload: dict) -> tuple[Path, Path]:
    manifest_path = tmp_path / "wheel-manifest.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    for target in payload["targets"]:
        if target["status"] == "QUALIFIED":
            wheel = target["observed"]["wheel_filename"]
            (wheelhouse / wheel).write_bytes(WHEEL_BYTES)
            (wheelhouse / f"{wheel}.sha256").write_text(
                f"{WHEEL_SHA256}  {wheel}\n", encoding="utf-8"
            )
    return manifest_path, wheelhouse


def _assert_code(payload: dict, expected_code: str) -> None:
    with pytest.raises(ManifestVerificationError) as exc:
        verify_manifest_payload(payload)
    assert exc.value.code == expected_code


def test_valid_v2_manifest_and_wheelhouse_passes(tmp_path: Path) -> None:
    manifest_path, wheelhouse = _populate_wheelhouse(tmp_path, _build_valid_manifest())
    report = verify_manifest_file(manifest_path, wheelhouse_dir=wheelhouse)
    assert report == ManifestVerificationReport(
        qualified_count=4, open_count=8, verified_wheel_count=4, git_sha=GIT_SHA
    )


def test_manifest_without_wheelhouse_reports_zero_verified() -> None:
    report = verify_manifest_payload(_build_valid_manifest())
    assert report.verified_wheel_count == 0
    assert report.qualified_count + report.open_count == 12


@pytest.mark.parametrize(
    ("mutator", "expected_code"),
    [
        (lambda p: p.__setitem__("schema_version", True), "INVALID_SCHEMA"),
        (lambda p: p.__setitem__("schema_version", 1), "INVALID_SCHEMA"),
        (lambda p: p.__setitem__("git_sha", "ABC"), "INVALID_SCHEMA"),
        (
            lambda p: p["governance"].__setitem__("matlab_runner_repurposed", True),
            "GOVERNANCE_VIOLATION",
        ),
        (
            lambda p: p["governance"].__setitem__("hosted_runners_enabled", True),
            "GOVERNANCE_VIOLATION",
        ),
    ],
)
def test_rejects_schema_and_governance_violations(
    mutator: Callable[[dict], None], expected_code: str
) -> None:
    payload = _build_valid_manifest()
    mutator(payload)
    _assert_code(payload, expected_code)


def test_rejects_non_dict_payload() -> None:
    with pytest.raises(ManifestVerificationError) as exc:
        verify_manifest_payload([])  # type: ignore[arg-type]
    assert exc.value.code == "INVALID_SCHEMA"


@pytest.mark.parametrize(
    "bad_label",
    ["self-hosted-MATLAB-win", "windows-latest", "macos-14", "ubuntu-latest"],
)
def test_rejects_forbidden_runner_labels(bad_label: str) -> None:
    payload = _build_valid_manifest()
    payload["targets"][0]["runner_label"] = bad_label
    _assert_code(payload, "FORBIDDEN_RUNNER_LABEL")


def test_rejects_duplicate_target() -> None:
    payload = _build_valid_manifest()
    payload["targets"][-1] = dict(payload["targets"][0])
    _assert_code(payload, "DUPLICATE_TARGET")


def test_rejects_cross_os_spoof_and_failed_smoke_check() -> None:
    spoof = _build_valid_manifest()
    win_cell = next(
        t for t in spoof["targets"] if t["target_id"] == "windows-win_amd64-cp312"
    )
    win_cell.update(
        status="QUALIFIED",
        runner_label="d-sorg-win",
        blocker=None,
        observed=dict(spoof["targets"][2]["observed"]),  # Linux evidence
    )
    _assert_code(spoof, "QUALIFIED_CONTRACT_VIOLATION")

    bad_smoke = _build_valid_manifest()
    smoke = bad_smoke["targets"][0]["observed"]["smoke_checks"]
    smoke["local_embeddings_parity"] = False
    _assert_code(bad_smoke, "QUALIFIED_CONTRACT_VIOLATION")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("wheel_filename", "../ai_backend-0.1.0-cp310-cp310-x.whl"),
        ("wheel_filename", "ai_backend-0.1.0-cp310.tar.gz"),
        ("size_bytes", True),
        ("size_bytes", 1023),
        ("sha256", "A" * 64),
    ],
)
def test_rejects_unsafe_qualified_provenance(field: str, value: object) -> None:
    payload = _build_valid_manifest()
    payload["targets"][0]["observed"][field] = value
    _assert_code(payload, "QUALIFIED_CONTRACT_VIOLATION")


def test_rejects_open_cell_without_canonical_blocker() -> None:
    payload = _build_valid_manifest()
    open_cell = next(t for t in payload["targets"] if t["status"] == "OPEN")
    open_cell["blocker"] = {"code": "UNKNOWN_SKIP"}
    _assert_code(payload, "OPEN_CONTRACT_VIOLATION")


def test_rejects_wheel_digest_drift_sidecar_drift_and_extra_wheel(
    tmp_path: Path,
) -> None:
    payload = _build_valid_manifest()
    manifest_path, wheelhouse = _populate_wheelhouse(tmp_path, payload)
    wheel = payload["targets"][0]["observed"]["wheel_filename"]

    (wheelhouse / wheel).write_bytes(WHEEL_BYTES[:-1] + b"\xff")
    with pytest.raises(ManifestVerificationError) as exc1:
        verify_manifest_file(manifest_path, wheelhouse_dir=wheelhouse)
    assert exc1.value.code == "WHEEL_DIGEST_MISMATCH"

    (wheelhouse / wheel).write_bytes(WHEEL_BYTES)
    sidecar = wheelhouse / f"{wheel}.sha256"
    sidecar.write_text(f"{'0' * 64}  {wheel}\n", encoding="utf-8")
    with pytest.raises(ManifestVerificationError) as exc2:
        verify_manifest_file(manifest_path, wheelhouse_dir=wheelhouse)
    assert exc2.value.code == "WHEEL_DIGEST_MISMATCH"

    sidecar.write_text(f"{WHEEL_SHA256}  {wheel}\n", encoding="utf-8")
    (wheelhouse / "stray_unverified-0.1.0-py3-none-any.whl").write_bytes(WHEEL_BYTES)
    with pytest.raises(ManifestVerificationError) as exc3:
        verify_manifest_file(manifest_path, wheelhouse_dir=wheelhouse)
    assert exc3.value.code == "WHEELHOUSE_BIJECTION_ERROR"


def test_rejects_missing_wheelhouse_dir(tmp_path: Path) -> None:
    manifest_path, _ = _populate_wheelhouse(tmp_path, _build_valid_manifest())
    with pytest.raises(ManifestVerificationError) as exc:
        verify_manifest_file(manifest_path, wheelhouse_dir=tmp_path / "absent")
    assert exc.value.code == "MISSING_WHEELHOUSE_DIR"


def _run_cli_optimized(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-O", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )


def test_rejects_incomplete_matrix_and_cli_enforces_under_python_o(
    tmp_path: Path,
) -> None:
    payload = _build_valid_manifest()
    payload["targets"].pop()  # drop macos-arm64-cp313
    manifest_path = tmp_path / "incomplete.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    proc = _run_cli_optimized("--manifest", str(manifest_path))
    assert proc.returncode == 1
    assert json.loads(proc.stderr)["code"] == "INCOMPLETE_MATRIX"


def test_cli_reports_valid_manifest_under_python_o(tmp_path: Path) -> None:
    manifest_path, wheelhouse = _populate_wheelhouse(tmp_path, _build_valid_manifest())
    proc = _run_cli_optimized(
        "--manifest", str(manifest_path), "--wheelhouse-dir", str(wheelhouse)
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {
        "qualified_count": 4,
        "open_count": 8,
        "verified_wheel_count": 4,
        "git_sha": GIT_SHA,
    }

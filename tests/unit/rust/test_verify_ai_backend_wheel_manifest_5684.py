"""Failing-first contract tests for the ai_backend wheelhouse manifest verifier.

Refs #5684. No mocks: real files in ``tmp_path`` and a real ``python -O``
subprocess exercise the guards.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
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
GIT_SHA = "0123456789abcdef0123456789abcdef01234567"  # pragma: allowlist secret
WHEEL_BYTES = b"PK\x03\x04" + b"\x00" * 2044  # deterministic 2048-byte fixture
WHEEL_SHA256 = hashlib.sha256(WHEEL_BYTES).hexdigest()
PY_TAGS = ("cp310", "cp311", "cp312", "cp313")
PLATFORMS = (
    ("linux-x86_64", "Linux", "x86_64", True),
    ("windows-win_amd64", "Windows", "AMD64", False),
    ("macos-arm64", "Darwin", "arm64", False),
)
SMOKE = ("tag_congruence", "ai_backend_exports", "rust_adapter_consumption")
GOVERNANCE = {"matlab_runner_repurposed": False, "hosted_runners_enabled": False}
SMOKE_CHECKS = {name: True for name in (*SMOKE, "local_embeddings_parity")}


def _cell(slug: str, os_name: str, arch: str, py: str, qualified: bool) -> dict:
    tag = f"{py}-{py}-manylinux_2_17_x86_64"
    observed = {
        "os": os_name,
        "arch": arch,
        "wheel_filename": f"ai_backend-0.1.0-{tag}.whl",
        "wheel_tag": tag,
        "sha256": WHEEL_SHA256,
        "size_bytes": len(WHEEL_BYTES),
        "smoke_checks": dict(SMOKE_CHECKS),
    }
    return {
        "target_id": f"{slug}-{py}",
        "status": "QUALIFIED" if qualified else "OPEN",
        "expected_os": os_name,
        "expected_arch": arch,
        "python_tag": py,
        "runner_label": "d-sorg-fleet" if qualified else None,
        "observed": observed if qualified else None,
        "blocker": None if qualified else {"code": "MISSING_NATIVE_RUNNER_CAPACITY"},
    }


def _build_valid_manifest() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "git_sha": GIT_SHA,
        "governance": dict(GOVERNANCE),
        "targets": [
            _cell(slug, os_name, arch, py, qualified)
            for slug, os_name, arch, qualified in PLATFORMS
            for py in PY_TAGS
        ],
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
            sidecar = wheelhouse / f"{wheel}.sha256"
            sidecar.write_text(f"{WHEEL_SHA256}  {wheel}\n", encoding="utf-8")
    return manifest_path, wheelhouse


def _first(payload: dict, status: str) -> dict:
    return next(t for t in payload["targets"] if t["status"] == status)


def _spoof_windows(payload: dict) -> None:
    linux_evidence = dict(_first(payload, "QUALIFIED")["observed"])
    cell = _first(payload, "OPEN")  # windows-win_amd64-cp310
    cell.update(status="QUALIFIED", runner_label="d-sorg-win", blocker=None)
    cell["observed"] = linux_evidence


def _mutate(payload: dict, path: str, value: object) -> None:
    """Set ``value`` at a dotted ``path``; ``Q``/``O`` = first QUALIFIED/OPEN cell."""
    *parents, leaf = path.split(".")
    node: Any = payload
    for key in parents:
        node = (
            _first(payload, {"Q": "QUALIFIED", "O": "OPEN"}[key])
            if key in "QO"
            else node[key]
        )
    node[leaf] = value


QCV = "QUALIFIED_CONTRACT_VIOLATION"
PAYLOAD_VIOLATIONS = [
    ("schema_version", True, "INVALID_SCHEMA"),
    ("schema_version", 1, "INVALID_SCHEMA"),
    ("git_sha", "ABC", "INVALID_SCHEMA"),
    ("governance.matlab_runner_repurposed", True, "GOVERNANCE_VIOLATION"),
    ("governance.hosted_runners_enabled", True, "GOVERNANCE_VIOLATION"),
    ("Q.runner_label", "self-hosted-MATLAB-win", "FORBIDDEN_RUNNER_LABEL"),
    ("Q.runner_label", "windows-latest", "FORBIDDEN_RUNNER_LABEL"),
    ("Q.runner_label", "macos-14", "FORBIDDEN_RUNNER_LABEL"),
    ("Q.runner_label", "ubuntu-latest", "FORBIDDEN_RUNNER_LABEL"),
    ("Q.observed.smoke_checks.local_embeddings_parity", False, QCV),
    ("Q.observed.wheel_filename", "../x-cp310.whl", QCV),
    ("Q.observed.wheel_filename", "x-cp310.tar.gz", QCV),
    ("Q.observed.size_bytes", True, QCV),
    ("Q.observed.size_bytes", 1023, QCV),
    ("Q.observed.sha256", "A" * 64, QCV),
    ("O.blocker", {"code": "UNKNOWN_SKIP"}, "OPEN_CONTRACT_VIOLATION"),
]


def _assert_code(payload: object, expected_code: str) -> None:
    with pytest.raises(ManifestVerificationError) as exc:
        verify_manifest_payload(payload)  # type: ignore[arg-type]
    assert exc.value.code == expected_code


def test_valid_v2_manifest_and_wheelhouse_passes(tmp_path: Path) -> None:
    manifest_path, wheelhouse = _populate_wheelhouse(tmp_path, _build_valid_manifest())
    report = verify_manifest_file(manifest_path, wheelhouse_dir=wheelhouse)
    assert report == ManifestVerificationReport(
        qualified_count=4, open_count=8, verified_wheel_count=4, git_sha=GIT_SHA
    )
    assert verify_manifest_payload(_build_valid_manifest()).verified_wheel_count == 0


@pytest.mark.parametrize(("path", "value", "expected_code"), PAYLOAD_VIOLATIONS)
def test_rejects_payload_contract_violations(
    path: str, value: object, expected_code: str
) -> None:
    payload = _build_valid_manifest()
    _mutate(payload, path, value)
    _assert_code(payload, expected_code)


def test_rejects_matrix_shape_spoof_and_non_dict() -> None:
    duplicate, incomplete, spoof = (_build_valid_manifest() for _ in range(3))
    duplicate["targets"][-1] = dict(duplicate["targets"][0])
    _assert_code(duplicate, "DUPLICATE_TARGET")
    incomplete["targets"].pop()
    _assert_code(incomplete, "INCOMPLETE_MATRIX")
    _spoof_windows(spoof)
    _assert_code(spoof, QCV)
    _assert_code([], "INVALID_SCHEMA")


def _assert_file_code(manifest: Path, wheelhouse: Path, expected_code: str) -> None:
    with pytest.raises(ManifestVerificationError) as exc:
        verify_manifest_file(manifest, wheelhouse_dir=wheelhouse)
    assert exc.value.code == expected_code


def test_rejects_wheel_digest_drift_sidecar_drift_and_extra_wheel(
    tmp_path: Path,
) -> None:
    payload = _build_valid_manifest()
    manifest_path, wheelhouse = _populate_wheelhouse(tmp_path, payload)
    wheel = wheelhouse / _first(payload, "QUALIFIED")["observed"]["wheel_filename"]
    sidecar = wheel.with_name(wheel.name + ".sha256")

    wheel.write_bytes(WHEEL_BYTES[:-1] + b"\xff")
    _assert_file_code(manifest_path, wheelhouse, "WHEEL_DIGEST_MISMATCH")

    wheel.write_bytes(WHEEL_BYTES)
    sidecar.write_text(f"{'0' * 64}  {wheel.name}\n", encoding="utf-8")
    _assert_file_code(manifest_path, wheelhouse, "WHEEL_DIGEST_MISMATCH")

    sidecar.write_text(f"{WHEEL_SHA256}  {wheel.name}\n", encoding="utf-8")
    (wheelhouse / "stray_unverified-0.1.0-py3-none-any.whl").write_bytes(WHEEL_BYTES)
    _assert_file_code(manifest_path, wheelhouse, "WHEELHOUSE_BIJECTION_ERROR")

    _assert_file_code(manifest_path, tmp_path / "absent", "MISSING_WHEELHOUSE_DIR")


def _run_cli_optimized(*args: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-O", str(SCRIPT), *args]
    return subprocess.run(
        command, capture_output=True, text=True, check=False, cwd=REPO_ROOT
    )


def test_cli_enforces_contract_under_python_o(tmp_path: Path) -> None:
    payload = _build_valid_manifest()
    manifest_path, wheelhouse = _populate_wheelhouse(tmp_path, payload)
    ok = _run_cli_optimized(
        "--manifest", str(manifest_path), "--wheelhouse-dir", str(wheelhouse)
    )
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["verified_wheel_count"] == 4

    payload["targets"].pop()  # drop macos-arm64-cp313
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    bad = _run_cli_optimized("--manifest", str(manifest_path))
    assert bad.returncode == 1
    assert json.loads(bad.stderr)["code"] == "INCOMPLETE_MATRIX"

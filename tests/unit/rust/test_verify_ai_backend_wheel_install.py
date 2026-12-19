from __future__ import annotations

import ast
import json
import subprocess
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts.verify_ai_backend_wheel_install import (
    DEFAULT_REQUIRED_EXPORTS,
    HostEnvironment,
    InstallReceipt,
    WheelInstallGateError,
    verify_wheel_install,
)

MODULE_PATH = Path("scripts/verify_ai_backend_wheel_install.py")


def _make_wheel(tmp_path: Path, filename: str, wheel_tag: str) -> Path:
    whl = tmp_path / filename
    meta = (
        "Wheel-Version: 1.0\nGenerator: maturin\n"
        f"Root-Is-Purelib: false\nTag: {wheel_tag}\n"
    )
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr("ai_backend-0.1.0.dist-info/WHEEL", meta)
        zf.writestr("ai_backend/_native.bin", b"\x00" * 1024)
    return whl


def _fake_runner_factory(
    *,
    pip_rc: int = 0,
    probe_rc: int = 0,
    probe_stdout: str | None = None,
) -> tuple[list[list[str]], object]:
    calls: list[list[str]] = []

    def _run(
        cmd: Sequence[str], *, env: dict[str, str], timeout: float
    ) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        if "-m" in cmd and "pip" in cmd:
            return subprocess.CompletedProcess(
                cmd, pip_rc, stdout="installed", stderr="pip err" if pip_rc else ""
            )
        payload = probe_stdout or json.dumps(
            {
                "import_origin": "/opt/venv/lib/site-packages/ai_backend/__init__.py",
                "version": "0.1.0",
                "verified_exports": sorted(DEFAULT_REQUIRED_EXPORTS),
                "in_venv_site_packages": True,
            }
        )
        return subprocess.CompletedProcess(
            cmd, probe_rc, stdout=payload, stderr="probe err" if probe_rc else ""
        )

    return calls, _run


def test_ac1_ac3_ac4_ac5_valid_native_install_emits_qualified_receipt(
    tmp_path: Path,
) -> None:
    whl = _make_wheel(
        tmp_path, "ai_backend-0.1.0-cp312-cp312-win_amd64.whl", "cp312-cp312-win_amd64"
    )
    host = HostEnvironment(
        os_name="Windows", arch="AMD64", python_tag="cp312", runner_label="d-sorg-win"
    )
    calls, runner = _fake_runner_factory()
    receipt_path = tmp_path / "receipt.json"

    receipt = verify_wheel_install(
        whl, host_env=host, runner=runner, receipt_path=receipt_path
    )
    assert isinstance(receipt, InstallReceipt)
    assert receipt.status == "QUALIFIED"
    assert receipt.compatible_tag == "cp312-cp312-win_amd64"
    assert receipt.verified_exports == tuple(sorted(DEFAULT_REQUIRED_EXPORTS))
    assert len(calls) == 2
    assert "--no-index" in calls[0] and "--no-deps" in calls[0]
    written = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert (
        written["status"] == "QUALIFIED"
        and written["governance"]["matlab_runner_repurposed"] is False
    )


@pytest.mark.parametrize(
    ("filename", "meta_tag", "os_name", "arch", "py_tag", "expected_code"),
    [
        (
            "ai_backend-0.1.0-py3-none-any.whl",
            "py3-none-any",
            "Windows",
            "AMD64",
            "cp312",
            "NON_NATIVE_WHEEL_TAG",
        ),
        (
            "ai_backend-0.1.0-cp312-abi3-win_amd64.whl",
            "cp312-abi3-win_amd64",
            "Windows",
            "AMD64",
            "cp312",
            "NON_NATIVE_WHEEL_TAG",
        ),
        (
            "ai_backend-0.1.0-cp312-cp312-win_amd64.whl",
            "cp312-cp312-manylinux_2_17_x86_64",
            "Windows",
            "AMD64",
            "cp312",
            "SPOOFED_WHEEL_TAG",
        ),
        (
            "ai_backend-0.1.0-cp312-cp312-manylinux_2_17_x86_64.whl",
            "cp312-cp312-manylinux_2_17_x86_64",
            "Darwin",
            "arm64",
            "cp312",
            "CROSS_OS_WHEEL_REJECTED",
        ),
        (
            "ai_backend-0.1.0-cp311-cp311-macosx_14_0_arm64.whl",
            "cp311-cp311-macosx_14_0_arm64",
            "Darwin",
            "arm64",
            "cp312",
            "INTERPRETER_TAG_MISMATCH",
        ),
        (
            "ai_backend-0.1.0-cp312-cp312-macosx_14_0_universal2.whl",
            "cp312-cp312-macosx_14_0_universal2",
            "Linux",
            "x86_64",
            "cp312",
            "INCOMPATIBLE_PLATFORM_TAG",
        ),
    ],
)
def test_ac1_rejects_spoofed_pure_cross_os_and_abi_mismatch_before_install(
    tmp_path: Path,
    filename: str,
    meta_tag: str,
    os_name: str,
    arch: str,
    py_tag: str,
    expected_code: str,
) -> None:
    whl = _make_wheel(tmp_path, filename, meta_tag)
    host = HostEnvironment(
        os_name=os_name, arch=arch, python_tag=py_tag, runner_label="d-sorg-native"
    )
    calls, runner = _fake_runner_factory()
    with pytest.raises(WheelInstallGateError) as exc:
        verify_wheel_install(whl, host_env=host, runner=runner)
    assert exc.value.code == expected_code
    assert calls == []


@pytest.mark.parametrize(
    "bad_label", ["self-hosted-MATLAB", "macos-latest", "windows-2022", "ubuntu-latest"]
)
def test_ac2_rejects_matlab_and_hosted_runners_and_handles_missing_capacity(
    tmp_path: Path, bad_label: str
) -> None:
    whl = _make_wheel(
        tmp_path,
        "ai_backend-0.1.0-cp312-cp312-macosx_14_0_arm64.whl",
        "cp312-cp312-macosx_14_0_arm64",
    )
    bad_host = HostEnvironment(
        os_name="Darwin", arch="arm64", python_tag="cp312", runner_label=bad_label
    )
    calls, runner = _fake_runner_factory()
    with pytest.raises(WheelInstallGateError) as exc:
        verify_wheel_install(whl, host_env=bad_host, runner=runner)
    assert exc.value.code == "FORBIDDEN_RUNNER_LABEL"
    assert calls == []

    open_host = HostEnvironment(
        os_name="Darwin", arch="arm64", python_tag="cp312", runner_label=None
    )
    receipt = verify_wheel_install(whl, host_env=open_host, runner=runner)
    assert (
        receipt.status == "OPEN"
        and receipt.blocker_code == "MISSING_NATIVE_RUNNER_CAPACITY"
    )
    assert calls == []


def test_ac3_rejects_failed_pip_install(tmp_path: Path) -> None:
    whl = _make_wheel(
        tmp_path, "ai_backend-0.1.0-cp312-cp312-win_amd64.whl", "cp312-cp312-win_amd64"
    )
    host = HostEnvironment(
        os_name="Windows", arch="AMD64", python_tag="cp312", runner_label="d-sorg-win"
    )
    calls, runner = _fake_runner_factory(pip_rc=1)
    with pytest.raises(WheelInstallGateError) as exc:
        verify_wheel_install(whl, host_env=host, runner=runner)
    assert exc.value.code == "WHEEL_INSTALL_FAILED"
    assert len(calls) == 1


def test_ac4_rejects_non_wheel_origin_and_missing_required_export(
    tmp_path: Path,
) -> None:
    whl = _make_wheel(
        tmp_path, "ai_backend-0.1.0-cp312-cp312-win_amd64.whl", "cp312-cp312-win_amd64"
    )
    host = HostEnvironment(
        os_name="Windows", arch="AMD64", python_tag="cp312", runner_label="d-sorg-win"
    )

    _, runner_origin = _fake_runner_factory(
        probe_stdout=json.dumps(
            {
                "import_origin": "/repo/rust_core/ai_backend/__init__.py",
                "version": "0.1.0",
                "verified_exports": sorted(DEFAULT_REQUIRED_EXPORTS),
                "in_venv_site_packages": False,
            }
        )
    )
    with pytest.raises(WheelInstallGateError) as exc1:
        verify_wheel_install(whl, host_env=host, runner=runner_origin)
    assert exc1.value.code == "NON_WHEEL_IMPORT_ORIGIN"

    _, runner_missing = _fake_runner_factory(
        probe_stdout=json.dumps(
            {
                "import_origin": "/opt/venv/lib/site-packages/ai_backend/__init__.py",
                "version": "0.1.0",
                "verified_exports": [],
                "in_venv_site_packages": True,
            }
        )
    )
    with pytest.raises(WheelInstallGateError) as exc2:
        verify_wheel_install(whl, host_env=host, runner=runner_missing)
    assert exc2.value.code == "MISSING_REQUIRED_EXPORT"


def test_ac6_ast_hygiene_and_python_o_cli_exit_code_for_open_capacity(
    tmp_path: Path,
) -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    assert not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
        for n in ast.walk(tree)
    )
    whl = _make_wheel(
        tmp_path,
        "ai_backend-0.1.0-cp312-cp312-macosx_14_0_arm64.whl",
        "cp312-cp312-macosx_14_0_arm64",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            str(MODULE_PATH),
            "--wheel",
            str(whl),
            "--host-os",
            "Darwin",
            "--host-arch",
            "arm64",
            "--python-tag",
            "cp312",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["blocker_code"] == "MISSING_NATIVE_RUNNER_CAPACITY"


def test_corrupt_wheel_archive_raises_coded_error_not_raw_zipfile(
    tmp_path: Path,
) -> None:
    whl = tmp_path / "ai_backend-0.1.0-cp312-cp312-win_amd64.whl"
    whl.write_bytes(b"this is not a zip container")
    host = HostEnvironment(
        os_name="Windows", arch="AMD64", python_tag="cp312", runner_label="d-sorg-win"
    )
    calls, runner = _fake_runner_factory()
    with pytest.raises(WheelInstallGateError) as exc:
        verify_wheel_install(whl, host_env=host, runner=runner)
    assert exc.value.code == "CORRUPT_WHEEL"
    assert calls == []


def test_cli_reports_corrupt_wheel_as_structured_json(tmp_path: Path) -> None:
    whl = tmp_path / "ai_backend-0.1.0-cp312-cp312-win_amd64.whl"
    whl.write_bytes(b"\x00" * 64)
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            str(MODULE_PATH),
            "--wheel",
            str(whl),
            "--host-os",
            "Windows",
            "--host-arch",
            "AMD64",
            "--python-tag",
            "cp312",
            "--runner-label",
            "d-sorg-win",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stderr)["code"] == "CORRUPT_WHEEL"


def test_required_exports_iterable_is_materialized_and_rejects_non_iterables(
    tmp_path: Path,
) -> None:
    whl = _make_wheel(
        tmp_path, "ai_backend-0.1.0-cp312-cp312-win_amd64.whl", "cp312-cp312-win_amd64"
    )
    host = HostEnvironment(
        os_name="Windows", arch="AMD64", python_tag="cp312", runner_label="d-sorg-win"
    )
    _, runner = _fake_runner_factory()
    receipt = verify_wheel_install(
        whl,
        host_env=host,
        required_exports=(name for name in DEFAULT_REQUIRED_EXPORTS),
        runner=runner,
    )
    assert receipt.status == "QUALIFIED"

    for bad_exports in (42, None, "version", (symbol for symbol in ()), ("",)):
        with pytest.raises(WheelInstallGateError) as exc:
            verify_wheel_install(
                whl, host_env=host, required_exports=bad_exports, runner=runner
            )
        assert exc.value.code == "INVALID_REQUIRED_EXPORTS"


def test_preconditions_validate_wheel_host_and_timeout(tmp_path: Path) -> None:
    missing_whl = tmp_path / "missing.whl"
    host = HostEnvironment(
        os_name="Linux", arch="x86_64", python_tag="cp312", runner_label="d-sorg-fleet"
    )
    with pytest.raises(WheelInstallGateError) as exc_missing:
        verify_wheel_install(missing_whl, host_env=host)
    assert exc_missing.value.code == "MISSING_WHEEL_FILE"

    whl = _make_wheel(
        tmp_path,
        "ai_backend-0.1.0-cp312-cp312-manylinux_2_17_x86_64.whl",
        "cp312-cp312-manylinux_2_17_x86_64",
    )
    bad_host = HostEnvironment(
        os_name="FreeBSD",
        arch="x86_64",
        python_tag="cp312",
        runner_label="d-sorg-fleet",
    )
    with pytest.raises(WheelInstallGateError) as exc_host:
        verify_wheel_install(whl, host_env=bad_host)
    assert exc_host.value.code == "INVALID_HOST_ENVIRONMENT"

    for bad_timeout in (True, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(WheelInstallGateError) as exc_to:
            verify_wheel_install(whl, host_env=host, timeout_sec=bad_timeout)
        assert exc_to.value.code == "INVALID_TIMEOUT"

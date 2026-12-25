"""Hermetic tests for bounded transient-network retry in CI Chromium setup (#6533)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci_retry_transient_network.py"
CI_STANDARD = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"
FULL_SUITE_NIGHTLY = REPO_ROOT / ".github" / "workflows" / "full-suite-nightly.yml"
CHROMIUM_STEP_NAME = "Provision bundled Chromium for unit-converter regressions"

RUN_51712292396_APT_MIRROR_OUTPUT = """\
Installing dependencies...
Hit:2 http://azure.archive.ubuntu.com/ubuntu resolute InRelease
Ign:6 https://packages.microsoft.com/ubuntu/26.04/prod resolute InRelease
Err:7 https://packages.microsoft.com/ubuntu/26.04/prod resolute Release
  Cannot initiate the connection to packages.microsoft.com:443 (2620:1ec:46::69). - connect (101: Network is unreachable) Cannot initiate the connection to packages.microsoft.com:443 (2620:1ec:bdf::69). - connect (101: Network is unreachable)
Reading package lists...
E: The repository 'https://packages.microsoft.com/ubuntu/26.04/prod resolute Release' no longer has a Release file.
Failed to install browser dependencies
Error: Installation process exited with code: 100
"""

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _load_module() -> Any:
    assert SCRIPT_PATH.is_file(), f"Missing helper script: {SCRIPT_PATH}"
    spec = importlib.util.spec_from_file_location(
        "ci_retry_transient_network", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _completed(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["cmd"], returncode=returncode, stdout=stdout, stderr=stderr
    )


class ScriptedRunner:
    """Replay canned subprocess outcomes in sequence."""

    def __init__(self, outcomes: Sequence[subprocess.CompletedProcess[str]]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        if not self._outcomes:
            raise AssertionError(f"Unexpected invocation: {cmd}")
        return self._outcomes.pop(0)


def test_retries_once_on_run_51712292396_apt_mirror_network_failure() -> None:
    """Exact run 51712292396 apt-mirror connectivity drop recovers on retry."""
    mod = _load_module()
    runner = ScriptedRunner(
        [
            _completed(returncode=1, stderr=RUN_51712292396_APT_MIRROR_OUTPUT),
            _completed(returncode=0, stdout="Dependencies installed\n"),
        ]
    )
    sleeps: list[float] = []

    outcome = mod.run_with_retry(
        ["python", "-m", "playwright", "install-deps", "chromium"],
        mod.RetryConfig(max_attempts=2, backoff_sec=5.0),
        runner=runner,
        sleep=sleeps.append,
    )

    assert outcome.returncode == 0
    assert outcome.attempts == 2
    assert outcome.transient_failures == 1
    assert sleeps == [5.0]
    assert len(runner.calls) == 2


@pytest.mark.parametrize(
    "error_text",
    [
        "E: Unable to locate package libnonexistent",
        "E: Could not open lock file /var/lib/dpkg/lock - open (13: Permission denied)",
        "E: The repository 'https://example.invalid/repo release' no longer has a Release file.",
        "No space left on device",
        "error: unrecognized arguments: --bogus",
    ],
)
def test_fails_fast_without_retry_on_non_network_errors(error_text: str) -> None:
    """Deterministic failures must never be masked or delayed by retries."""
    mod = _load_module()
    runner = ScriptedRunner([_completed(returncode=100, stderr=error_text)])
    sleeps: list[float] = []

    outcome = mod.run_with_retry(
        ["python", "-m", "playwright", "install-deps", "chromium"],
        mod.RetryConfig(max_attempts=3, backoff_sec=5.0),
        runner=runner,
        sleep=sleeps.append,
    )

    assert outcome.returncode == 100
    assert outcome.attempts == 1
    assert outcome.transient_failures == 0
    assert sleeps == []


def test_exhausted_transient_retries_stop_bounded_and_do_not_sleep_after_final() -> None:
    """Persistent outage stops at max_attempts and preserves the failing exit code."""
    mod = _load_module()
    runner = ScriptedRunner(
        [
            _completed(returncode=100, stderr="Temporary failure resolving 'deb.debian.org'"),
            _completed(returncode=100, stderr="ECONNRESET while downloading chromium"),
        ]
    )
    sleeps: list[float] = []

    outcome = mod.run_with_retry(
        ["python", "-m", "playwright", "install", "chromium"],
        mod.RetryConfig(max_attempts=2, backoff_sec=3.0),
        runner=runner,
        sleep=sleeps.append,
    )

    assert outcome.returncode == 100
    assert outcome.attempts == 2
    assert outcome.transient_failures == 2
    assert sleeps == [3.0]


@pytest.mark.parametrize(
    ("kwargs", "expected_msg"),
    [
        ({"max_attempts": 0}, "max_attempts"),
        ({"max_attempts": 99}, "max_attempts"),
        ({"max_attempts": True}, "max_attempts"),
        ({"backoff_sec": -1.0}, "backoff_sec"),
        ({"backoff_sec": float("nan")}, "backoff_sec"),
        ({"backoff_sec": float("inf")}, "backoff_sec"),
        ({"backoff_sec": 300.0}, "backoff_sec"),
        ({"backoff_sec": False}, "backoff_sec"),
    ],
)
def test_retry_config_enforces_dbc_preconditions(
    kwargs: dict[str, Any], expected_msg: str
) -> None:
    """RetryConfig must reject unbounded, negative, boolean, or non-finite values."""
    mod = _load_module()
    with pytest.raises(ValueError, match=expected_msg):
        mod.RetryConfig(**kwargs)


def test_run_with_retry_rejects_empty_command() -> None:
    """Empty command violates the DbC precondition."""
    mod = _load_module()
    with pytest.raises(ValueError, match="command"):
        mod.run_with_retry([], mod.RetryConfig())


def test_cli_parses_double_dash_command_with_flags_and_retries(tmp_path: Path) -> None:
    """CLI passes child flags like -c cleanly and retries transient network stderr."""
    mod = _load_module()
    marker = tmp_path / "attempt.txt"
    child_code = (
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(marker)!r})\n"
        "if not p.exists():\n"
        "    p.write_text('1', encoding='utf-8')\n"
        "    sys.stderr.write('connect (101: Network is unreachable)\\n')\n"
        "    raise SystemExit(100)\n"
        "sys.stdout.write('ok\\n')\n"
    )
    rc = mod.main(
        [
            "--max-attempts",
            "2",
            "--backoff-sec",
            "0",
            "--",
            sys.executable,
            "-c",
            child_code,
        ]
    )
    assert rc == 0
    assert marker.read_text(encoding="utf-8") == "1"


def test_cli_returns_127_on_missing_executable_without_retry() -> None:
    """Missing command executable fails fast with exit 127."""
    mod = _load_module()
    rc = mod.main(
        [
            "--max-attempts",
            "2",
            "--backoff-sec",
            "0",
            "--",
            "nonexistent-executable-6533-sentinel",
        ]
    )
    assert rc == 127


def _chromium_step_run(workflow_path: Path, job_name: str) -> str:
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    steps = workflow["jobs"][job_name]["steps"]
    return str(
        next(step["run"] for step in steps if step.get("name") == CHROMIUM_STEP_NAME)
    )


@pytest.mark.parametrize(
    ("workflow_path", "job_name"),
    [
        (CI_STANDARD, "tests"),
        (FULL_SUITE_NIGHTLY, "full-suite"),
    ],
)
def test_chromium_provisioning_wraps_install_steps_with_bounded_network_retry(
    workflow_path: Path, job_name: str
) -> None:
    """Both CI Standard and Nightly guard Chromium setup against transient apt drops."""
    script = _chromium_step_run(workflow_path, job_name)
    assert "scripts/ci_retry_transient_network.py" in script
    assert "--max-attempts 2" in script
    assert "--backoff-sec 5" in script
    assert '"${retry_cmd[@]}" "$playwright_python" -m playwright install-deps chromium' in script
    assert '"${retry_cmd[@]}" "$playwright_python" -m playwright install chromium' in script

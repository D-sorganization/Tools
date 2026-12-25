"""Hermetic tests for bounded transient-network retry in CI Chromium setup (#6533)."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts import ci_retry_transient_network as retry_net

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_STANDARD = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"
NIGHTLY = REPO_ROOT / ".github" / "workflows" / "full-suite-nightly.yml"
CHROMIUM_STEP = "Provision bundled Chromium for unit-converter regressions"

RUN_51712292396_ERR = (
    "Err:7 https://packages.microsoft.com/ubuntu/26.04/prod resolute Release\n"
    "  Cannot initiate the connection to packages.microsoft.com:443 "
    "(2620:1ec:46::69). - connect (101: Network is unreachable)\n"
    "E: The repository 'https://packages.microsoft.com/ubuntu/26.04/prod "
    "resolute Release' no longer has a Release file.\n"
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _proc(
    rc: int = 0, out: str = "", err: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["c"], returncode=rc, stdout=out, stderr=err
    )


def _run(
    outcomes: Sequence[subprocess.CompletedProcess[str]],
    max_attempts: int = 2,
    backoff: float = 5.0,
) -> tuple[retry_net.RetryOutcome, list[float], int]:
    queue, sleeps, calls = list(outcomes), [], 0

    def runner(_cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        return queue.pop(0)

    res = retry_net.run_with_retry(
        ["python", "-m", "playwright", "install-deps", "chromium"],
        retry_net.RetryConfig(max_attempts=max_attempts, backoff_sec=backoff),
        runner=runner,
        sleep=sleeps.append,
    )
    return res, sleeps, calls


def test_retries_once_on_run_51712292396_apt_mirror_network_failure() -> None:
    """Exact run 51712292396 apt-mirror connectivity drop recovers on retry."""
    res, sleeps, calls = _run([_proc(1, err=RUN_51712292396_ERR), _proc(0, out="ok\n")])
    assert (res.returncode, res.attempts, res.transient_failures) == (0, 2, 1)
    assert sleeps == [5.0] and calls == 2


@pytest.mark.parametrize(
    "err",
    [
        "E: Unable to locate package libnonexistent",
        "E: Could not open lock file /var/lib/dpkg/lock - open (13: Permission denied)",
        "E: The repository 'https://example.invalid/r' no longer has a Release file.",
        "No space left on device",
        "error: unrecognized arguments: --bogus",
    ],
)
def test_fails_fast_without_retry_on_non_network_errors(err: str) -> None:
    """Deterministic failures must never be masked or delayed by retries."""
    res, sleeps, calls = _run([_proc(100, err=err)], max_attempts=3)
    assert (res.returncode, res.attempts, res.transient_failures) == (100, 1, 0)
    assert sleeps == [] and calls == 1


def test_exhausted_transient_retries_stop_bounded_without_trailing_sleep() -> None:
    """Persistent outage stops at max_attempts and preserves the failing exit code."""
    res, sleeps, calls = _run(
        [
            _proc(100, out="Temporary failure resolving 'deb.debian.org'"),
            _proc(100, err="ECONNRESET while downloading chromium"),
        ],
        max_attempts=2,
        backoff=3.0,
    )
    assert (res.returncode, res.attempts, res.transient_failures) == (100, 2, 2)
    assert sleeps == [3.0] and calls == 2


@pytest.mark.parametrize(
    ("kwargs", "msg"),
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
    kwargs: dict[str, Any], msg: str
) -> None:
    """RetryConfig rejects unbounded, negative, boolean, or non-finite values."""
    with pytest.raises(ValueError, match=msg):
        retry_net.RetryConfig(**kwargs)


def test_run_with_retry_rejects_empty_command() -> None:
    """Empty command violates the DbC precondition."""
    with pytest.raises(ValueError, match="command"):
        retry_net.run_with_retry([], retry_net.RetryConfig())


def test_cli_retries_transient_error_and_reports_cli_error_codes(
    tmp_path: Path,
) -> None:
    """CLI parses -- with child flags, retries transient stderr, and maps errors."""
    marker = tmp_path / "attempt.txt"
    child = (
        f"import pathlib, sys; p = pathlib.Path({str(marker)!r})\n"
        "if not p.exists():\n"
        " p.write_text('1', encoding='utf-8')\n"
        " sys.stderr.write('connect (101: Network is unreachable)\\n')\n"
        " raise SystemExit(100)\n"
        "sys.stdout.write('ok\\n')\n"
    )
    ok_argv = [
        "--max-attempts",
        "2",
        "--backoff-sec",
        "0",
        "--",
        sys.executable,
        "-c",
        child,
    ]
    assert retry_net.main(ok_argv) == 0 and marker.read_text(encoding="utf-8") == "1"
    bad_exe = ["--max-attempts", "2", "--backoff-sec", "0", "--", "missing-6533"]
    assert retry_net.main(bad_exe) == 127
    assert (
        retry_net.main(["--max-attempts", "0", "--", sys.executable, "-c", "pass"]) == 2
    )


@pytest.mark.parametrize(
    ("wf", "job"), [(CI_STANDARD, "tests"), (NIGHTLY, "full-suite")]
)
def test_chromium_provisioning_wraps_install_steps_with_bounded_network_retry(
    wf: Path, job: str
) -> None:
    """Both CI Standard and Nightly guard Chromium setup against transient apt drops."""
    steps = yaml.safe_load(wf.read_text(encoding="utf-8"))["jobs"][job]["steps"]
    script = str(next(s["run"] for s in steps if s.get("name") == CHROMIUM_STEP))
    assert "scripts/ci_retry_transient_network.py" in script
    assert "--max-attempts 2" in script and "--backoff-sec 5" in script
    assert (
        '"${retry_cmd[@]}" "$playwright_python" -m playwright install-deps chromium'
        in script
    )
    assert (
        '"${retry_cmd[@]}" "$playwright_python" -m playwright install chromium'
        in script
    )

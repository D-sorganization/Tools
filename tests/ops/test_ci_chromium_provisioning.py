"""Execute CI Standard's Chromium step with local stand-ins for apt and Playwright."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/ci-standard.yml"
STEP = "Provision bundled Chromium for unit-converter regressions"
NETWORK_ERROR = (
    "Cannot initiate the connection to packages.microsoft.com:443 "
    "(101: Network is unreachable)"
)
pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"), reason="Linux runner step"
)

# Keep the privilege boundary and lock in the trace without touching the host.
STUBS = """
id() { echo "$TEST_UID"; }
sudo() {
  [[ "$1" == -n ]] || return 77
  shift
  echo "sudo $1" >> "$TRACE"
  "$@"
}
flock() {
  [[ "$1" == /tmp/d-sorg-apt-install.lock ]] || return 78
  shift
  echo lock >> "$TRACE"
  "$@"
}
sleep() { echo "wait $1" >> "$TRACE"; }
"""
PLAYWRIGHT = """#!/bin/bash
echo "$*" >> "$TRACE"
case "$*" in
  "-m playwright install-deps chromium")
    if [[ "$FAILURE" == once && -f "$RUNNER_TEMP/attempted" ]]; then exit 0; fi
    touch "$RUNNER_TEMP/attempted"
    echo "$DIAGNOSTIC" >&2
    exit 100 ;;
  "-m playwright install chromium") exit 0 ;;
  *) exit 79 ;;
esac
"""


def _run_step(
    root: Path, uid: str, failure: str, diagnostic: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["tests"][
        "steps"
    ]
    script = next(step["run"] for step in steps if step.get("name") == STEP)
    interpreter = root / "ci-venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(PLAYWRIGHT, encoding="utf-8")
    interpreter.chmod(0o700)
    trace = root / "trace"
    result = subprocess.run(
        ["bash", "-c", STUBS + script],
        env={
            "RUNNER_TEMP": str(root),
            "GITHUB_ENV": str(root / "job.env"),
            "TRACE": str(trace),
            "TEST_UID": uid,
            "FAILURE": failure,
            "DIAGNOSTIC": diagnostic,
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return result, trace.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("uid", ["0", "1000"])
def test_transient_network_failure_releases_lock_and_recovers(
    tmp_path: Path, uid: str
) -> None:
    """Retry the failed dependency step once before installing the real browser."""
    result, trace = _run_step(tmp_path, uid, "once", NETWORK_ERROR)
    assert result.returncode == 0, result.stderr
    assert NETWORK_ERROR in result.stdout + result.stderr
    locked = ["lock", "-m playwright install-deps chromium"]
    prefix = [] if uid == "0" else ["sudo true"]
    attempt = locked if uid == "0" else ["sudo flock", *locked]
    assert trace == [
        *prefix,
        *attempt,
        "wait 10",
        *attempt,
        "-m playwright install chromium",
    ]


@pytest.mark.parametrize(
    "diagnostic,attempts",
    [
        (NETWORK_ERROR, 2),
        ("Temporary failure resolving mirror", 2),
        ("Connection timed out", 2),
        ("Invalid signature", 1),
        ("The repository no longer has a Release file.", 1),
    ],
)
def test_failed_provisioning_stops_before_browser_install(
    tmp_path: Path, diagnostic: str, attempts: int
) -> None:
    """Persistent or non-network failures must still fail the shard."""
    result, trace = _run_step(tmp_path, "0", "always", diagnostic)
    assert result.returncode == 100
    assert diagnostic in result.stdout + result.stderr
    assert trace.count("lock") == attempts
    assert "-m playwright install chromium" not in trace

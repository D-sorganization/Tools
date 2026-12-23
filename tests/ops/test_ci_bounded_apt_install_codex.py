"""Regression tests for Codex findings on scripts/ci_bounded_apt_install.py."""

from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "ci_bounded_apt_install.py"
)
_SPEC = importlib.util.spec_from_file_location("ci_bounded_apt_install", _MODULE_PATH)
assert _SPEC and _SPEC.loader
ci_apt = importlib.util.module_from_spec(_SPEC)
sys.modules["ci_bounded_apt_install"] = ci_apt
_SPEC.loader.exec_module(ci_apt)


def test_passwordless_sudo_returns_false_when_sudo_missing() -> None:
    def missing_sudo(_cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("sudo")

    assert ci_apt._passwordless_sudo(missing_sudo) is False


def _wait_until_process_exits(pid: int, *, deadline_sec: float = 5.0) -> bool:
    deadline = time.monotonic() + deadline_sec
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_sigterm_cleans_up_command_process_group(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    parent_script = (
        "import subprocess, sys, time, pathlib\n"
        "cmd = [sys.executable, '-c', 'import time; time.sleep(60)']\n"
        "child = subprocess.Popen(cmd)\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))\n"
        "time.sleep(60)\n"
    )

    def deliver_sigterm() -> None:
        time.sleep(0.25)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=deliver_sigterm, daemon=True).start()
    with pytest.raises(SystemExit):
        ci_apt.run_bounded_command(
            [sys.executable, "-c", parent_script],
            timeout_sec=30.0,
            kill_grace_sec=0.2,
        )

    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    assert _wait_until_process_exits(child_pid), f"child {child_pid} survived SIGTERM"


_SIGTERM_DURING_SPAWN_DRIVER = """\
import importlib.util
import pathlib
import subprocess
import sys
import time

module_path = pathlib.Path(sys.argv[1])
marker_file = pathlib.Path(sys.argv[2])
child_pid_file = pathlib.Path(sys.argv[3])
spec = importlib.util.spec_from_file_location("ci_bounded_apt_install", module_path)
module = importlib.util.module_from_spec(spec)
sys.modules["ci_bounded_apt_install"] = module
spec.loader.exec_module(module)

real_popen = subprocess.Popen


def stalled_popen(*args, **kwargs):
    marker_file.write_text("spawning", encoding="utf-8")
    time.sleep(0.6)
    proc = real_popen(*args, **kwargs)
    child_pid_file.write_text(str(proc.pid), encoding="utf-8")
    return proc


subprocess.Popen = stalled_popen
module.run_bounded_command(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    timeout_sec=30.0,
    kill_grace_sec=0.2,
)
print("helper survived SIGTERM")
"""


def _send_sigterm_mid_spawn(driver: subprocess.Popen[str], marker: Path) -> None:
    deadline = time.monotonic() + 30.0
    while not marker.exists():
        if driver.poll() is not None or time.monotonic() > deadline:
            raise AssertionError("driver never entered the stalled spawn")
        time.sleep(0.01)
    time.sleep(0.1)
    driver.send_signal(signal.SIGTERM)


def test_sigterm_arriving_during_spawn_is_handled_and_reaps_the_child(
    tmp_path: Path,
) -> None:
    """A loaded runner can take longer to spawn than the caller's patience.

    A SIGTERM that lands while ``subprocess.Popen`` is still running must reach
    the installed guard, so the helper exits via ``SystemExit`` after reaping
    the child group instead of dying of the default SIGTERM disposition and
    leaving an apt child behind (which also crashed the xdist worker in CI).
    """
    marker_file = tmp_path / "spawn-started"
    child_pid_file = tmp_path / "stalled-spawn-child.pid"
    driver = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _SIGTERM_DURING_SPAWN_DRIVER,
            str(_MODULE_PATH),
            str(marker_file),
            str(child_pid_file),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _send_sigterm_mid_spawn(driver, marker_file)
        stdout, stderr = driver.communicate(timeout=60)
    finally:
        if driver.poll() is None:
            driver.kill()
    assert driver.returncode == 128 + signal.SIGTERM, (
        f"helper exited {driver.returncode} instead of SystemExit(143); "
        f"stdout={stdout[-200:]!r} stderr tail: {stderr[-400:]}"
    )
    assert "survived" not in stdout
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
    assert _wait_until_process_exits(child_pid), f"child {child_pid} survived SIGTERM"

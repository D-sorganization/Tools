"""``faulthandler_timeout`` must never fire inside a legitimately long test (#5440).

pytest's faulthandler watchdog dumps every thread's stack once a test runs
longer than ``faulthandler_timeout``. It does so from a C thread, without the
GIL, so a dump taken while the main thread is busy in native code is not safe.
In CI the ``tests-shared`` shard crashed (exit 249) seconds after such a dump,
during a numerical test marked ``timeout(180)``. So the watchdog may be set
only at or above the longest per-test ``timeout`` marker, or be disabled
(omitted, or a non-positive value, which pytest treats as off).
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
_TIMEOUT_MARK = re.compile(r"mark\.timeout\(\s*(\d+)")
# Every tree whose tests run under the root pytest config: tests/ plus the
# src-shared and src-rest shards (scripts/ci_test_shards.py). Scanning a suite
# that has its own config as well only makes the contract stricter.
_SCANNED_TREES = ("tests", "src")


def _longest_timeout_marker() -> int:
    longest = 0
    for tree in _SCANNED_TREES:
        for path in (REPO_ROOT / tree).rglob("*.py"):
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in _TIMEOUT_MARK.finditer(text):
                longest = max(longest, int(match.group(1)))
    return longest


def test_faulthandler_watchdog_never_interrupts_a_marked_long_test() -> None:
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    options = config["tool"]["pytest"]["ini_options"]
    watchdog = options.get("faulthandler_timeout")
    if watchdog is None or float(watchdog) <= 0:
        return  # disabled: pytest never arms the watchdog
    longest = _longest_timeout_marker()
    assert longest > 0, "expected at least one @pytest.mark.timeout in tests/"
    assert float(watchdog) >= longest, (
        f"faulthandler_timeout={watchdog} fires inside tests marked "
        f"timeout({longest}); dumping stacks mid-test crashed CI (#5440)"
    )


def test_capture_window_sweep_carries_an_explicit_long_timeout() -> None:
    """The 160-putt capture sweep must not die by the default 60s deadline.

    ``test_capture_window_is_nested_within_the_threshold_window`` runs 160
    full RK4 putts (about 32s alone under coverage on a fast host, slower
    still on a contended CI runner). When it exceeded the default 60s
    pytest-timeout deadline in the PR #6334 merge group, the thread-method
    timeout ``os._exit``-ed the xdist worker ("node down: Not properly
    terminated"), and ``--max-worker-restart=0`` failed the whole
    ``tests-shard (3.12, src-shared)`` shard, evicting the PR.
    """
    surface = (
        REPO_ROOT / "src/shared/python/swing_sim/putting/tests/test_surface.py"
    ).read_text(encoding="utf-8")
    match = re.search(
        r"@pytest\.mark\.timeout\((\d+)\)\s*\n"
        r"(\s+)def test_capture_window_is_nested_within_the_threshold_window\b",
        surface,
    )
    assert match is not None, (
        "capture-window sweep needs an explicit @pytest.mark.timeout "
        "(long numerical sweep; see golf_club timeout(180) precedent)"
    )
    assert int(match.group(1)) >= 180

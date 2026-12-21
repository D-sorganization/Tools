"""Wait-loop clock seam and slicing policy for the CLI subprocess runner (#3271).

The seam here exists so tests can drive the wait loop in fake time. It is a
supported *test* interface and deliberately **not** a supported runtime
control: production never injects a clock. When no seam is passed, the runner
uses ``DEFAULT_WAIT_CLOCK`` (the real monotonic clock and the real process
wait). Anything outside a test that reaches for ``TestOnlyWaitClock`` is
wiring a fake clock into a live process wait, which can make the deadline
fire while the child is still running.
"""

from __future__ import annotations

import contextlib
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from shared.python.ai.adapters.cli_turn_lifecycle import (
    CliCancelToken,
    CliSubprocessCancelledError,
    CliSubprocessIdleTimeoutError,
)

__all__ = [
    "DEFAULT_WAIT_CLOCK",
    "MIN_WAIT_SLICE_SECONDS",
    "TestOnlyWaitClock",
    "WAIT_SLICE_SECONDS",
    "WaitSliceClock",
    "wait_on_process",
]

WAIT_SLICE_SECONDS = 0.05
MIN_WAIT_SLICE_SECONDS = 0.005


def wait_on_process(proc: subprocess.Popen[bytes], seconds: float) -> None:
    """Block on ``proc`` for at most ``seconds`` (the production sleep seam)."""
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=max(seconds, MIN_WAIT_SLICE_SECONDS))


@dataclass(frozen=True)
class TestOnlyWaitClock:
    """Test-only clock and sleep seam for the CLI wait loop.

    ``now`` must be a monotonic time source: deadlines are computed from it
    and are never compared against wall-clock time. ``wait`` blocks the
    calling thread for (at most) ``seconds`` or until ``proc`` exits.

    Only tests construct instances (to advance a fake clock); production
    passes nothing and inherits ``DEFAULT_WAIT_CLOCK``. A fake instance
    injected into a live run replaces the real process wait, so idle and
    deadline arithmetic would run against a child that is still alive.
    """

    now: Callable[[], float] = time.monotonic
    wait: Callable[[subprocess.Popen[bytes], float], None] = wait_on_process

    __test__ = False  # not a pytest test class despite the ``Test`` prefix


# The real-time instance the runner falls back to; not injectable by design.
DEFAULT_WAIT_CLOCK = TestOnlyWaitClock()

# Deprecated alias of the name this seam carried earlier on PR #6477. Kept so
# ``from shared.python.ai.adapters.cli_subprocess_runner import WaitSliceClock``
# keeps resolving; new callers must use the test-only name.
WaitSliceClock = TestOnlyWaitClock


class _IdleActivitySource(Protocol):
    """The only reader state the wait loop reads: last output activity."""

    @property
    def last_activity(self) -> float: ...


def _wait_for_process(
    proc: subprocess.Popen[bytes],
    deadline: float,
    *,
    readers: _IdleActivitySource | None = None,
    idle_timeout: float | None = None,
    cancel_token: CliCancelToken | None = None,
    clock: TestOnlyWaitClock = DEFAULT_WAIT_CLOCK,
) -> None:
    """Slice-wait on ``proc`` until it exits, raising the first boundary hit.

    Priority when boundaries coincide on one iteration (pinned by
    ``test_deadline_cancellation_and_final_data_coincide_cancellation_wins``
    and ``test_deadline_and_cancel_coincide_while_the_child_stays_alive``):
    cancellation beats a clean exit, a clean exit beats the deadline, and the
    deadline beats the idle stall — so cancellation wins every tie.
    """
    while proc.poll() is None:
        if cancel_token is not None and cancel_token.is_cancelled:
            raise CliSubprocessCancelledError("CLI subprocess cancelled", pid=proc.pid)
        now = clock.now()
        remaining = deadline - now
        if remaining <= 0:
            raise subprocess.TimeoutExpired(proc.args, 0)
        slice_wait = min(remaining, WAIT_SLICE_SECONDS)
        if idle_timeout is not None and readers is not None:
            idle_remaining = (readers.last_activity + idle_timeout) - now
            if idle_remaining <= 0:
                raise CliSubprocessIdleTimeoutError(
                    proc.args, idle_timeout, pid=proc.pid
                )
            slice_wait = min(slice_wait, idle_remaining)
        clock.wait(proc, slice_wait)
    if cancel_token is not None and cancel_token.is_cancelled:
        raise CliSubprocessCancelledError("CLI subprocess cancelled", pid=proc.pid)

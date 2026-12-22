"""Deterministic wait-loop clock tests for the CLI subprocess runner (#3271).

Every test here runs in fake time: ``FakeClock.wait`` advances the clock
without sleeping, so the whole module is cheap enough for the pre-push hook.
Real-time repetition stays in CI only (``test_oracle_08`` is timing marked).
"""

from __future__ import annotations

import ast
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from shared.python.ai.adapters import cli_subprocess_runner, cli_wait_clock
from shared.python.ai.adapters.cli_subprocess_runner import (
    CliSubprocessIdleTimeoutError,
    _BoundedReaders,
    _wait_for_process,
    run_cli_subprocess,
)
from shared.python.ai.adapters.cli_turn_lifecycle import (
    CliCancelToken,
    CliSubprocessCancelledError,
)
from shared.python.ai.adapters.cli_wait_clock import TestOnlyWaitClock

pytestmark = pytest.mark.unit

_IDLE_TIMEOUT = 1.0
_SLICE = 0.05
_BASE_IDLE = 0.5
_IDLE_STEP = 0.1
_LONG_DEADLINE = 100.0
_COINCIDENT_DEADLINE = 10.0
_FINAL_PAYLOAD = b"partial\nfinal line\n"

# Guarded by ``test_timeout_path_never_reads_wall_clock``: the only ``time``
# binding the wait path may reach for is the monotonic seam default.
_TIME_MODULE = "time"
_STAR_IMPORT = "*"
_ALLOWED_CLOCK_READS = frozenset({"monotonic"})


class FakeClock:
    """Pure fake monotonic clock: waits advance time without sleeping."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start
        self.waits = 0

    def now(self) -> float:
        return self._now

    def wait(self, proc: _FakeProc, seconds: float) -> None:
        self.waits += 1
        self._now += seconds
        proc.on_wait(self._now)

    def as_seam(self) -> TestOnlyWaitClock:
        return TestOnlyWaitClock(now=self.now, wait=self.wait)


class _FakeProc:
    """Minimal ``Popen`` stand-in whose exit is scheduled in fake time."""

    def __init__(self, clock: FakeClock, exit_at: float | None = None) -> None:
        self._clock, self._exit_at = clock, exit_at
        self.args: list[str] = ["fake-cli"]
        self.pid = 4242
        self.returncode: int | None = None
        self.stdin = None
        self.on_wait: Callable[[float], None] = lambda now: None

    def poll(self) -> int | None:
        if self._exit_at is not None and self._clock.now() >= self._exit_at:
            self.returncode = 0
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self._clock.wait(self, timeout or 0.0)
        if self.poll() is None:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode or 0


class _DoneReader:
    """Finished reader handle returning a fixed partial payload."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.thread = threading.Thread(target=lambda: None)
        self.thread.start()
        self.thread.join()

    def snapshot(self) -> tuple[bytes, int]:
        return self._payload, 0


def test_no_idle_fire_just_before_the_deadline() -> None:
    clock = FakeClock()
    readers = _BoundedReaders(clock=clock.as_seam())
    proc = _FakeProc(clock, exit_at=_IDLE_TIMEOUT - 2 * _SLICE)
    _wait_for_process(
        proc,
        _LONG_DEADLINE,
        readers=readers,
        idle_timeout=_IDLE_TIMEOUT,
        clock=clock.as_seam(),
    )
    assert clock.now() <= _IDLE_TIMEOUT


def test_idle_fires_exactly_at_the_deadline() -> None:
    clock = FakeClock()
    readers = _BoundedReaders(clock=clock.as_seam())
    proc = _FakeProc(clock)
    with pytest.raises(CliSubprocessIdleTimeoutError) as exc_info:
        _wait_for_process(
            proc,
            _LONG_DEADLINE,
            readers=readers,
            idle_timeout=_IDLE_TIMEOUT,
            clock=clock.as_seam(),
        )
    assert exc_info.value.timeout == _IDLE_TIMEOUT
    assert clock.now() == pytest.approx(_IDLE_TIMEOUT, abs=1e-9)


def test_idle_timeout_at_deadline_carries_partial_output(monkeypatch) -> None:
    clock = FakeClock()
    proc = _FakeProc(clock)
    partial = b"first partial line\n"
    monkeypatch.setattr(cli_subprocess_runner.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(
        cli_subprocess_runner, "attach_kill_on_parent_exit", lambda p: None
    )
    monkeypatch.setattr(
        cli_subprocess_runner,
        "terminate_cli_subprocess_after_error",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        cli_subprocess_runner,
        "_start_bounded_readers",
        lambda p, cap, c: _BoundedReaders(stdout=_DoneReader(partial), clock=c),
    )
    with pytest.raises(CliSubprocessIdleTimeoutError) as exc_info:
        run_cli_subprocess(
            ["fake-cli"],
            timeout=30.0,
            idle_timeout=_IDLE_TIMEOUT,
            wait_clock=clock.as_seam(),
        )
    assert exc_info.value.is_partial is True
    assert exc_info.value.partial_output == partial.decode()
    assert clock.now() == pytest.approx(_IDLE_TIMEOUT, abs=1e-9)


def test_deadline_cancellation_and_final_data_coincide_cancellation_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Boundary: deadline, cancel, and last data land on one fake instant.

    All three outcomes race at exactly ``_COINCIDENT_DEADLINE``: the token
    is cancelled, the child emits its final bytes, and the child exits.
    Cancellation must win over both the deadline and the clean exit; the
    data that arrived by that instant is preserved; the token's kill
    callback runs once and only once; the runner takes a single cleanup
    pass; and the token binding is released (nothing leaks).
    """
    clock = FakeClock()
    proc = _FakeProc(clock, exit_at=_COINCIDENT_DEADLINE)
    token = CliCancelToken()
    kill_calls: list[int | None] = []
    terminate_calls: list[BaseException | None] = []

    def _killer(pid: int | None) -> bool:
        kill_calls.append(pid)
        return True

    def _terminate(exc: BaseException | None, **kwargs: object) -> bool:
        terminate_calls.append(exc)
        return True

    def _coincident_beat(now: float) -> None:
        if now >= _COINCIDENT_DEADLINE:
            token.cancel()

    proc.on_wait = _coincident_beat
    monkeypatch.setattr(cli_subprocess_runner.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(
        cli_subprocess_runner, "attach_kill_on_parent_exit", lambda p: None
    )
    monkeypatch.setattr(cli_subprocess_runner, "terminate_cli_process_group", _killer)
    monkeypatch.setattr(
        cli_subprocess_runner, "terminate_cli_subprocess_after_error", _terminate
    )
    monkeypatch.setattr(
        cli_subprocess_runner,
        "_start_bounded_readers",
        lambda p, cap, c: _BoundedReaders(
            stdout=_DoneReader(_FINAL_PAYLOAD), stderr=_DoneReader(b""), clock=c
        ),
    )
    with pytest.raises(CliSubprocessCancelledError) as exc_info:
        run_cli_subprocess(
            ["fake-cli"],
            timeout=_COINCIDENT_DEADLINE,
            cancel_token=token,
            wait_clock=clock.as_seam(),
        )
    assert type(exc_info.value) is CliSubprocessCancelledError
    assert clock.now() == pytest.approx(_COINCIDENT_DEADLINE, abs=1e-9)
    assert exc_info.value.partial_output == _FINAL_PAYLOAD.decode()
    assert kill_calls == [proc.pid]
    assert len(terminate_calls) == 1
    assert token.cancel() is False
    assert kill_calls == [proc.pid]
    assert token._pid is None


def test_deadline_and_cancel_coincide_while_the_child_stays_alive() -> None:
    """Boundary: deadline and cancel land on one instant and the child lives.

    ``exit_at=None`` keeps ``poll()`` false, so the loop cannot end on a
    clean exit: the token is cancelled on the wait that reaches the deadline
    and the next iteration reaches both boundary checks with ``remaining <=
    0``. Cancellation must win, which is what pins the in-loop check order --
    swapping the deadline check ahead of the cancellation check raises
    ``TimeoutExpired`` here.
    """
    clock = FakeClock()
    proc = _FakeProc(clock)
    token = CliCancelToken()

    def _cancel_at_the_deadline(now: float) -> None:
        if now >= _COINCIDENT_DEADLINE:
            token.cancel()

    proc.on_wait = _cancel_at_the_deadline

    with pytest.raises(CliSubprocessCancelledError) as exc_info:
        _wait_for_process(
            proc,
            _COINCIDENT_DEADLINE,
            cancel_token=token,
            clock=clock.as_seam(),
        )
    assert type(exc_info.value) is CliSubprocessCancelledError
    assert clock.now() == pytest.approx(_COINCIDENT_DEADLINE, abs=1e-9)
    assert proc.poll() is None


def test_heartbeats_before_the_deadline_keep_the_turn_alive() -> None:
    clock = FakeClock()
    readers = _BoundedReaders(clock=clock.as_seam())
    proc = _FakeProc(clock, exit_at=3.0)
    beats = [0.5, 1.0, 1.5, 2.0, 2.5]

    def _beat(now: float) -> None:
        if beats and now >= beats[0]:
            beats.pop(0)
            readers.touch()

    proc.on_wait = _beat
    _wait_for_process(
        proc,
        _LONG_DEADLINE,
        readers=readers,
        idle_timeout=_IDLE_TIMEOUT,
        clock=clock.as_seam(),
    )
    assert not beats
    assert readers.last_activity >= 2.5


def test_hundred_run_fake_time_loop_stays_green() -> None:
    """Every run slices at least once before exiting or stalling (#6485).

    The exit instant is anchored to the run's own clock start, because the
    fake clock begins at ``float(run)``: an absolute ``exit_at`` of
    ``idle - _SLICE`` sits in the past for every even ``run >= 2``, so
    ``poll()`` reports an already-exited child and the loop body never runs.
    The slice count assertion keeps a future re-anchoring from quietly
    turning the loop back into a re-assertion that a dead child returns
    immediately.
    """
    fired = 0
    for run in range(100):
        start = float(run)
        idle = _BASE_IDLE + (run % 5) * _IDLE_STEP
        exit_at = None if run % 2 else start + idle - _SLICE
        clock = FakeClock(start=start)
        readers = _BoundedReaders(clock=clock.as_seam())
        proc = _FakeProc(clock, exit_at=exit_at)
        try:
            _wait_for_process(
                proc,
                _LONG_DEADLINE,
                readers=readers,
                idle_timeout=idle,
                clock=clock.as_seam(),
            )
            assert clock.now() <= start + idle
        except CliSubprocessIdleTimeoutError as exc:
            fired += 1
            assert exit_at is None
            assert exc.timeout == idle
            assert clock.now() == pytest.approx(start + idle, abs=1e-9)
        assert clock.waits >= 1, f"run {run} never entered a slice iteration"
    assert fired == 50


@pytest.mark.parametrize(
    ("timeout", "idle_timeout", "error_type"),
    [
        pytest.param(True, None, TypeError, id="bool-timeout"),
        pytest.param(False, None, TypeError, id="false-timeout"),
        pytest.param("30", None, TypeError, id="str-timeout"),
        pytest.param(None, None, TypeError, id="none-timeout"),
        pytest.param(float("nan"), None, ValueError, id="nan-timeout"),
        pytest.param(float("inf"), None, ValueError, id="inf-timeout"),
        pytest.param(float("-inf"), None, ValueError, id="neg-inf-timeout"),
        pytest.param(0.0, None, ValueError, id="zero-timeout"),
        pytest.param(-1.0, None, ValueError, id="negative-timeout"),
        pytest.param(10**400, None, ValueError, id="beyond-float-range-timeout"),
        pytest.param(30.0, True, TypeError, id="bool-idle-timeout"),
        pytest.param(30.0, "1.0", TypeError, id="str-idle-timeout"),
        pytest.param(30.0, float("nan"), ValueError, id="nan-idle-timeout"),
        pytest.param(30.0, float("inf"), ValueError, id="inf-idle-timeout"),
        pytest.param(30.0, float("-inf"), ValueError, id="neg-inf-idle-timeout"),
        pytest.param(30.0, 0.0, ValueError, id="zero-idle-timeout"),
        pytest.param(30.0, -1.0, ValueError, id="negative-idle-timeout"),
        pytest.param(30.0, 10**400, ValueError, id="beyond-float-range-idle-timeout"),
    ],
)
def test_run_cli_subprocess_rejects_invalid_timeouts(
    timeout: object, idle_timeout: object, error_type: type[Exception]
) -> None:
    with pytest.raises(error_type):
        run_cli_subprocess(
            ["fake-cli"],
            timeout=timeout,
            idle_timeout=idle_timeout,
            wait_clock=FakeClock().as_seam(),
        )


def _bound_time_names(tree: ast.Module) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(module_aliases, function_aliases)`` binding the ``time`` module.

    Keys are the names actually visible in the source, values are the clock they
    resolve to, so an alias cannot hide a wall-clock read from the check.
    """
    module_aliases: dict[str, str] = {}
    function_aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == _TIME_MODULE:
                    module_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module == _TIME_MODULE:
            for alias in node.names:
                if alias.name != _STAR_IMPORT:
                    function_aliases[alias.asname or alias.name] = alias.name
    return module_aliases, function_aliases


def _clock_reads(sources: str) -> list[tuple[str, bool]]:
    """Return ``(clock name, read inside a function)`` for every ``time`` read.

    Covers ``time.perf_counter``, an ``import time as clock`` attribute read and
    a ``from time import time as wall`` alias alike. The from-import is reported
    on its own, so a forbidden clock cannot be parked unused in the module
    namespace and picked up later. A read below a function body runs while a
    child is alive; above it (module or class body) it only binds a default.
    """
    tree = ast.parse(sources)
    module_aliases, function_aliases = _bound_time_names(tree)
    in_function: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            in_function.update(id(child) for child in ast.walk(node))
    reads: list[tuple[str, bool]] = [
        (clock, False) for clock in function_aliases.values()
    ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in module_aliases:
                reads.append((node.attr, id(node) in in_function))
        elif isinstance(node, ast.Name) and node.id in function_aliases:
            reads.append((function_aliases[node.id], id(node) in in_function))
    return reads


def test_timeout_path_never_reads_wall_clock() -> None:
    """Bind no clock but the monotonic seam default (#6480).

    The original check rejected only a ``time.time`` attribute read, so a
    ``time.perf_counter`` call, an ``import time as clock`` alias and a
    ``from time import time`` binding all stayed green. The aliased forms are
    the costly ones: a real-clock read reached through an alias bypasses the
    injected fake clock without any runtime test noticing, because no test has
    to enter the branch that reads it.
    """
    sources = "\n".join(
        Path(module.__file__).read_text(encoding="utf-8")
        for module in (cli_subprocess_runner, cli_wait_clock)
    )
    reads = _clock_reads(sources)
    names = {name for name, _ in reads}
    forbidden = sorted(names - _ALLOWED_CLOCK_READS)
    assert not forbidden, (
        f"non-monotonic clock read in the guarded modules: {forbidden}"
    )
    runtime_reads = sorted({name for name, inside in reads if inside})
    assert not runtime_reads, (
        "clock read inside a function body instead of the seam default: "
        f"{runtime_reads}"
    )
    assert "monotonic" in names

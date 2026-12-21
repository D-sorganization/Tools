"""Shared ``Popen`` runner for subscription CLI adapters (Tools #5727 wave 1.2)."""

from __future__ import annotations

import contextlib
import errno
import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from shared.python.ai.adapters.cli_hygiene import (  # noqa: F401
    managed_temp_file,
    normalize_sandbox_path,
    run_cli_argv,
)
from shared.python.ai.adapters.cli_subprocess_termination import (
    DEFAULT_GRACE_KILL_SECONDS,
    terminate_cli_process_group,
    terminate_cli_subprocess_after_error,
)
from shared.python.ai.adapters.cli_turn_lifecycle import (
    CliCancelToken,
    CliSubprocessCancelledError,
    CliSubprocessIdleTimeoutError,
    attach_kill_on_parent_exit,
    close_parent_exit_guard,
)
from shared.python.compatibility import StrEnum
from shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_OUTPUT_BYTE_CAP = 512 * 1024
_WAIT_SLICE_SECONDS = 0.05
_MIN_WAIT_SLICE_SECONDS = 0.005
_WINDOWS_ARGV_PROMPT_LIMIT = 30_000
_WIN_CMD_UNSAFE_CHARS = ("\r", "\n", '"', "%", "^", "&", "<", ">", "|")
_TRUNCATION_MARKER = "[truncated {n} bytes]"


class PromptDelivery(StrEnum):
    """How a prompt is delivered to the CLI child process."""

    STDIN = "stdin"
    ARGV = "argv"
    TEMP_FILE = "temp_file"
    AUTO = "auto"


def _wait_on_process(proc: subprocess.Popen[bytes], seconds: float) -> None:
    """Block on ``proc`` for at most ``seconds`` (the production sleep seam)."""
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=max(seconds, _MIN_WAIT_SLICE_SECONDS))


@dataclass(frozen=True)
class WaitSliceClock:
    """Clock and sleep seam for the CLI wait loop.

    ``now`` must be a monotonic time source: deadlines are computed from it and
    are never compared against wall-clock time. ``wait`` blocks the calling
    thread for (at most) ``seconds`` or until ``proc`` exits. Production keeps
    the real monotonic clock and the real process wait; tests inject a fake
    clock to make idle-timeout arithmetic deterministic.
    """

    now: Callable[[], float] = time.monotonic
    wait: Callable[[subprocess.Popen[bytes], float], None] = _wait_on_process


DEFAULT_WAIT_CLOCK = WaitSliceClock()


@dataclass(frozen=True)
class CliSubprocessResult:
    """Captured outcome from a bounded CLI subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str
    stdout_truncated_bytes: int = 0
    stderr_truncated_bytes: int = 0
    prompt_temp_path: str | None = None


class CliSubprocessTimeoutError(subprocess.TimeoutExpired):
    """Raised when a CLI subprocess exceeds its wall-clock timeout."""

    def __init__(
        self,
        cmd: Any,
        timeout: float,
        *,
        output: bytes | None = None,
        stderr: bytes | None = None,
        pid: int | None = None,
    ) -> None:
        super().__init__(cmd, timeout, output=output, stderr=stderr)
        self.pid = pid


def scrub_cli_subprocess_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of ``env`` stripped of vault secrets and raw credential tokens."""
    source = os.environ if env is None else env
    sensitive_suffixes = ("_API_KEY", "_SECRET", "_PASSWORD", "_PRIVATE_KEY", "_TOKEN")
    return {
        key: value
        for key, value in source.items()
        if not key.upper().startswith("VAULT_SECRET_")
        and not any(key.upper().endswith(suffix) for suffix in sensitive_suffixes)
    }


def run_cli_subprocess(
    argv: Sequence[str],
    *,
    prompt: str | None = None,
    prompt_delivery: PromptDelivery = PromptDelivery.STDIN,
    timeout: float,
    idle_timeout: float | None = None,
    cancel_token: CliCancelToken | None = None,
    env: Mapping[str, str] | None = None,
    output_byte_cap: int = DEFAULT_OUTPUT_BYTE_CAP,
    grace_kill_seconds: float = DEFAULT_GRACE_KILL_SECONDS,
    encoding: str = "utf-8",
    wait_clock: WaitSliceClock | None = None,
) -> CliSubprocessResult:
    """Run ``argv`` with bounded I/O, closed stdin (unless prompting), and tree kill.

    ``wait_clock`` is a test seam: production leaves it ``None`` and the real
    monotonic clock and process wait are used.
    """
    clock = wait_clock or DEFAULT_WAIT_CLOCK
    if timeout <= 0 or (idle_timeout is not None and idle_timeout <= 0):
        raise ValueError("timeout and idle_timeout must be positive")
    if not argv:
        raise ValueError("argv must be non-empty")
    if cancel_token is not None and cancel_token.is_cancelled:
        raise CliSubprocessCancelledError("CLI subprocess cancelled before spawn")
    launch_argv, prompt_file, stdin_payload = _prepare_argv_and_prompt(
        list(argv), prompt=prompt, prompt_delivery=prompt_delivery
    )
    child_env = scrub_cli_subprocess_env(env)
    if prompt_file is not None:
        child_env = {**child_env, "SIDEKICK_CLI_PROMPT_FILE": prompt_file}
    proc = subprocess.Popen(
        launch_argv,
        stdin=subprocess.PIPE if stdin_payload is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=child_env,
        creationflags=_creation_flags(),
        start_new_session=(os.name != "nt"),
    )
    parent_guard = attach_kill_on_parent_exit(proc)
    temp_paths = [prompt_file] if prompt_file else []
    try:
        if cancel_token is not None and not cancel_token.attach(
            proc.pid, terminate_cli_process_group
        ):
            terminate_cli_subprocess_after_error(
                None,
                proc=proc,
                grace_kill_seconds=min(grace_kill_seconds, 0.25),
            )
            raise CliSubprocessCancelledError(
                "CLI subprocess cancelled during startup", pid=proc.pid
            )
        readers = _start_bounded_readers(proc, output_byte_cap, clock)
        deadline = clock.now() + timeout
        stdin_writer = _start_stdin_writer(proc, stdin_payload)
        try:
            _wait_for_process(
                proc,
                deadline,
                readers=readers,
                idle_timeout=idle_timeout,
                cancel_token=cancel_token,
                clock=clock,
            )
        except CliSubprocessCancelledError as exc:
            terminate_cli_subprocess_after_error(
                exc,
                proc=proc,
                grace_kill_seconds=min(grace_kill_seconds, 0.25),
            )
            exc.partial_output = _collect_partial_stdout(readers, encoding)
            raise
        except CliSubprocessIdleTimeoutError as exc:
            terminate_cli_subprocess_after_error(
                exc,
                proc=proc,
                grace_kill_seconds=min(grace_kill_seconds, 0.25),
            )
            raise CliSubprocessIdleTimeoutError(
                launch_argv,
                idle_timeout or timeout,
                partial_output=_collect_partial_stdout(readers, encoding),
                pid=proc.pid,
            ) from exc
        except subprocess.TimeoutExpired as exc:
            timeout_error = CliSubprocessTimeoutError(
                launch_argv,
                timeout,
                output=None,
                stderr=None,
                pid=proc.pid,
            )
            terminate_cli_subprocess_after_error(
                timeout_error,
                proc=proc,
                grace_kill_seconds=grace_kill_seconds,
            )
            raise timeout_error from exc
        finally:
            if cancel_token is not None:
                cancel_token.clear()
            if stdin_writer is not None:
                stdin_writer.join(timeout=1.0)
        assert readers.stdout is not None and readers.stderr is not None
        stdout_raw, stdout_extra = readers.stdout.result()
        stderr_raw, stderr_extra = readers.stderr.result()
        stdout, stdout_trunc = _decode_with_marker(stdout_raw, stdout_extra, encoding)
        stderr, stderr_trunc = _decode_with_marker(stderr_raw, stderr_extra, encoding)
        return CliSubprocessResult(
            returncode=int(proc.returncode or 0),
            stdout=stdout,
            stderr=stderr,
            stdout_truncated_bytes=stdout_trunc,
            stderr_truncated_bytes=stderr_trunc,
            prompt_temp_path=prompt_file,
        )
    finally:
        _cleanup_temp_paths(temp_paths)
        if proc.poll() is None:
            terminate_cli_subprocess_after_error(
                None,
                proc=proc,
                grace_kill_seconds=grace_kill_seconds,
            )
        close_parent_exit_guard(parent_guard)


def _prepare_argv_and_prompt(
    argv: list[str],
    *,
    prompt: str | None,
    prompt_delivery: PromptDelivery,
) -> tuple[list[str], str | None, bytes | None]:
    if prompt is None or prompt == "":
        return argv, None, None
    delivery = _resolve_prompt_delivery(argv, prompt, prompt_delivery)
    if delivery is PromptDelivery.STDIN:
        return _argv_without_prompt_placeholders(argv), None, prompt.encode("utf-8")
    if delivery is PromptDelivery.ARGV:
        argv_copy = list(argv)
        if "-p" in argv_copy:
            index = argv_copy.index("-p")
            if index + 1 < len(argv_copy):
                argv_copy[index + 1] = prompt
                return argv_copy, None, None
        return [*argv_copy, prompt], None, None
    prompt_path = _write_temp_prompt(prompt)
    return _argv_without_prompt_placeholders(argv), prompt_path, None


def _resolve_prompt_delivery(
    argv: Sequence[str], prompt: str, delivery: PromptDelivery
) -> PromptDelivery:
    if delivery is not PromptDelivery.AUTO:
        return delivery
    if len(prompt) > _WINDOWS_ARGV_PROMPT_LIMIT:
        return PromptDelivery.STDIN
    if (
        os.name == "nt"
        and argv
        and argv[0].lower().endswith((".cmd", ".bat"))
        and any(ch in prompt for ch in _WIN_CMD_UNSAFE_CHARS)
    ):
        return PromptDelivery.STDIN
    argv_style = "-p" in argv or "exec" in argv
    return PromptDelivery.ARGV if argv_style else PromptDelivery.STDIN


def _argv_without_prompt_placeholders(argv: Sequence[str]) -> list[str]:
    if "-p" not in argv:
        return list(argv)
    cleaned: list[str] = []
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "-p":
            skip_next = True
            continue
        cleaned.append(arg)
    return cleaned


def _write_temp_prompt(prompt: str) -> str:
    handle, path = tempfile.mkstemp(prefix="sidekick-cli-prompt-", suffix=".txt")
    os.close(handle)
    Path(path).write_text(prompt, encoding="utf-8")
    return path


def _creation_flags() -> int:
    if os.name != "nt":
        return 0
    return int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


def _start_stdin_writer(
    proc: subprocess.Popen[bytes], stdin_payload: bytes | None
) -> threading.Thread | None:
    stdin_stream = proc.stdin
    if stdin_payload is None or stdin_stream is None:
        return None
    payload = stdin_payload

    def _run() -> None:
        stdin_stream.write(payload)
        stdin_stream.close()

    thread = threading.Thread(
        target=_run, name="cli-subprocess-stdin-writer", daemon=True
    )
    thread.start()
    return thread


def _wait_for_process(
    proc: subprocess.Popen[bytes],
    deadline: float,
    *,
    readers: _BoundedReaders | None = None,
    idle_timeout: float | None = None,
    cancel_token: CliCancelToken | None = None,
    clock: WaitSliceClock = DEFAULT_WAIT_CLOCK,
) -> None:
    while proc.poll() is None:
        if cancel_token is not None and cancel_token.is_cancelled:
            raise CliSubprocessCancelledError("CLI subprocess cancelled", pid=proc.pid)
        now = clock.now()
        remaining = deadline - now
        if remaining <= 0:
            raise subprocess.TimeoutExpired(proc.args, 0)
        slice_wait = min(remaining, _WAIT_SLICE_SECONDS)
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


def _start_bounded_readers(
    proc: subprocess.Popen[bytes], cap: int, clock: WaitSliceClock = DEFAULT_WAIT_CLOCK
) -> _BoundedReaders:
    assert proc.stdout is not None and proc.stderr is not None
    readers = _BoundedReaders(clock=clock)
    readers.stdout = _spawn_reader(proc.stdout, cap, readers)
    readers.stderr = _spawn_reader(proc.stderr, cap, readers)
    return readers


@dataclass
class _BoundedReaders:
    stdout: _ReaderHandle | None = None
    stderr: _ReaderHandle | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_activity: float = 0.0
    clock: WaitSliceClock = DEFAULT_WAIT_CLOCK

    def __post_init__(self) -> None:
        self.last_activity = self.clock.now()

    def touch(self) -> None:
        with self.lock:
            self.last_activity = self.clock.now()


@dataclass
class _ReaderHandle:
    thread: threading.Thread
    chunks: list[bytes]
    truncated: list[int]
    lock: threading.Lock

    def snapshot(self) -> tuple[bytes, int]:
        with self.lock:
            return b"".join(self.chunks), self.truncated[0]

    def result(self) -> tuple[bytes, int]:
        self.thread.join()
        return self.snapshot()


def _spawn_reader(pipe: IO[bytes], cap: int, state: _BoundedReaders) -> _ReaderHandle:
    handle = _ReaderHandle(threading.Thread(), [], [0], threading.Lock())
    handle.thread = threading.Thread(
        target=lambda: _read_bounded(pipe, cap, handle, state),
        name="cli-subprocess-reader",
        daemon=True,
    )
    handle.thread.start()
    return handle


def _read_bounded(
    pipe: IO[bytes], cap: int, handle: _ReaderHandle, state: _BoundedReaders
) -> None:
    read_fn = getattr(pipe, "read1", None) or pipe.read
    kept = 0
    while piece := read_fn(65536):
        state.touch()
        with handle.lock:
            allowed = min(len(piece), cap - kept) if kept < cap else 0
            if allowed:
                handle.chunks.append(piece[:allowed])
                kept += allowed
            handle.truncated[0] += len(piece) - allowed


def _collect_partial_stdout(readers: _BoundedReaders, encoding: str) -> str:
    if readers.stdout is None:
        return ""
    readers.stdout.thread.join(timeout=0.5)
    raw, trunc = readers.stdout.snapshot()
    return _decode_with_marker(raw, trunc, encoding)[0]


def _decode_with_marker(raw: bytes, truncated: int, encoding: str) -> tuple[str, int]:
    text = raw.decode(encoding, errors="replace")
    if truncated > 0:
        text = f"{text}{_TRUNCATION_MARKER.format(n=truncated)}"
    return text, truncated


def _cleanup_temp_paths(paths: Sequence[str | None]) -> None:
    for path in paths:
        if not path:
            continue
        with contextlib.suppress(OSError):
            Path(path).unlink()


def ensure_executable(binary_path: str) -> None:
    """Raise when ``binary_path`` is missing or not executable."""
    path = Path(binary_path)
    if not path.exists():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
    if not os.access(path, os.X_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))


def invoke_cli_subprocess_for_adapter(
    binary: str,
    argv: Sequence[str],
    *,
    provider: str,
    prompt: str | None = None,
    prompt_delivery: PromptDelivery = PromptDelivery.STDIN,
    timeout: float,
    idle_timeout: float | None = None,
    cancel_token: CliCancelToken | None = None,
    wait_clock: WaitSliceClock | None = None,
) -> CliSubprocessResult:
    """Run a subscription CLI binary, mapping filesystem errors to provider errors."""
    executable = binary
    try:
        ensure_executable(executable)
    except FileNotFoundError as exc:
        from shared.python.ai.exceptions import AIConnectionError

        raise AIConnectionError(
            f"CLI binary not found at {binary}",
            provider=provider,
        ) from exc
    except PermissionError as exc:
        from shared.python.ai.exceptions import AIConnectionError

        raise AIConnectionError(
            f"CLI binary is not executable at {binary}",
            provider=provider,
        ) from exc
    launch_argv = [executable, *list(argv)[1:]]
    try:
        return run_cli_subprocess(
            launch_argv,
            prompt=prompt,
            prompt_delivery=prompt_delivery,
            timeout=timeout,
            idle_timeout=idle_timeout,
            cancel_token=cancel_token,
            wait_clock=wait_clock,
        )
    except CliSubprocessTimeoutError as exc:
        from shared.python.ai.exceptions import AITimeoutError

        terminate_cli_subprocess_after_error(exc)
        raise AITimeoutError(
            f"{provider} CLI timed out after {timeout}s",
            provider=provider,
        ) from exc

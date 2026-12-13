"""DbC hygiene primitives for CLI subprocess, tempfile, and sandbox paths."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

MAX_SUBPROCESS_TIMEOUT_SEC = 600.0
_CMD_METACHARS = frozenset("&|;<>^%!\r\n")
_FORBIDDEN_PATH_CHARS = frozenset('<>:"|?*')
_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_UNLINK_RETRIES = 5
_UNLINK_RETRY_DELAY_SEC = 0.05


class SubprocessContractError(ValueError):
    """Raised when a subprocess/path precondition is violated."""


class SubprocessTransportError(RuntimeError):
    """Raised when spawning or communicating with a child fails."""


class PathTraversalError(SubprocessContractError):
    """Raised when a sandbox-relative path escapes or is invalid."""


@dataclass(frozen=True)
class SubprocessResult:
    """Typed outcome of :func:`run_cli_argv`."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


def run_cli_argv(
    argv: Sequence[str], *, timeout_sec: float = 60.0, cwd: Path | str | None = None
) -> SubprocessResult:
    """Run ``argv`` fail-closed: no shell, explicit UTF-8, bounded timeout."""
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence):
        raise TypeError("argv must be a Sequence[str], not str/bytes")
    args = list(argv)
    if not args:
        raise SubprocessContractError("argv must be non-empty")
    for arg in args:
        if not isinstance(arg, str):
            raise TypeError("every argv element must be str")
        if "\x00" in arg:
            raise SubprocessContractError("argv element contains NUL byte")
    if not args[0].strip():
        raise SubprocessContractError("argv[0] must be non-empty")
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)):
        raise TypeError("timeout_sec must be int or float, not bool/str")
    timeout = float(timeout_sec)
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_SUBPROCESS_TIMEOUT_SEC:
        raise SubprocessContractError("timeout_sec must be finite and in (0, 600]")
    cwd_path = Path(cwd) if cwd is not None else None
    if cwd_path is not None and not cwd_path.is_dir():
        raise SubprocessContractError(f"cwd is not an existing directory: {cwd_path}")
    exe = args[0]
    if "/" not in exe and "\\" not in exe and not (len(exe) > 1 and exe[1] == ":"):
        resolved = shutil.which(exe)
        if resolved is None:
            raise SubprocessContractError(f"executable not found on PATH: {exe!r}")
        exe = resolved
    if sys.platform == "win32" and Path(exe).suffix.lower() in {".cmd", ".bat"}:
        if any(_CMD_METACHARS & set(arg) for arg in args[1:]):
            raise SubprocessContractError(
                "cmd.exe metacharacter injection rejected for .cmd/.bat executable"
            )
    try:
        proc = subprocess.run(
            [exe, *args[1:]],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(cwd_path) if cwd_path is not None else None,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SubprocessTransportError(f"failed to run {args[0]!r}: {exc}") from exc
    return SubprocessResult(proc.returncode, proc.stdout or "", proc.stderr or "")


@contextmanager
def managed_temp_file(
    *,
    dir: Path | str | None = None,
    prefix: str | None = None,
    suffix: str | None = None,
) -> Iterator[Path]:
    """Yield a temp path with its OS handle already closed; unlink on exit."""
    for label, value in (("prefix", prefix), ("suffix", suffix)):
        if value is not None and ("/" in value or "\\" in value or "\x00" in value):
            raise SubprocessContractError(
                f"{label} must contain no path separator or NUL"
            )
    dir_path = Path(dir) if dir is not None else None
    if dir_path is not None and not dir_path.is_dir():
        raise SubprocessContractError(f"dir is not an existing directory: {dir_path}")
    fd, raw = tempfile.mkstemp(
        prefix=prefix, suffix=suffix, dir=str(dir_path) if dir_path else None
    )
    try:
        os.close(fd)
    except BaseException:
        Path(raw).unlink(missing_ok=True)
        raise
    path = Path(raw)
    try:
        yield path
    finally:
        for attempt in range(_UNLINK_RETRIES):
            try:
                path.unlink(missing_ok=True)
                break
            except PermissionError:
                if attempt == _UNLINK_RETRIES - 1:
                    raise
                time.sleep(_UNLINK_RETRY_DELAY_SEC)


def normalize_sandbox_path(
    base_dir: Path, rel_path: str | PurePath
) -> tuple[Path, str]:
    """Resolve ``rel_path`` inside ``base_dir``; return (absolute, POSIX-rel)."""
    if not isinstance(base_dir, Path):
        raise TypeError("base_dir must be a Path")
    if not base_dir.is_dir():
        raise SubprocessContractError(
            f"base_dir is not an existing directory: {base_dir}"
        )
    if isinstance(rel_path, PurePath):
        raw = str(rel_path)
    elif isinstance(rel_path, str):
        raw = rel_path
    else:
        raise TypeError("rel_path must be str or PurePath")
    if not raw.strip() or "\x00" in raw:
        raise PathTraversalError("rel_path must be non-empty without NUL bytes")
    win = PureWindowsPath(raw)
    if win.drive or win.root:
        raise PathTraversalError(f"drive/UNC/absolute path rejected: {raw!r}")
    if _FORBIDDEN_PATH_CHARS & set(raw):
        raise PathTraversalError(f"forbidden Windows filename character in: {raw!r}")
    parts = [
        p for p in PurePosixPath(raw.replace("\\", "/")).parts if p not in ("", ".")
    ]
    if not parts or any(p == ".." for p in parts):
        raise PathTraversalError(f"path traversal or empty path rejected: {raw!r}")
    for part in parts:
        if part.split(".", 1)[0].upper() in _RESERVED_STEMS:
            raise PathTraversalError(f"reserved device name rejected: {part!r}")
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / PurePosixPath(*parts)).resolve()
    if candidate == base_resolved or not candidate.is_relative_to(base_resolved):
        raise PathTraversalError(f"path escapes sandbox: {raw!r}")
    return candidate, candidate.relative_to(base_resolved).as_posix()

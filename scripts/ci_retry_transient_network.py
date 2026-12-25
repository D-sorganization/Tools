#!/usr/bin/env python3
"""Run a CI command with bounded retries on transient network errors (#6533)."""

from __future__ import annotations

import argparse
import logging
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

logger = logging.getLogger(__name__)
CommandRunner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]

DEFAULT_MAX_ATTEMPTS = 2
MAX_ALLOWED_ATTEMPTS = 5
DEFAULT_BACKOFF_SEC = 5.0
MAX_BACKOFF_SEC = 60.0
MISSING_EXECUTABLE_EXIT_CODE = 127

# Transient apt-mirror, DNS, socket, TLS, and CDN errors only; bare permanent
# metadata errors ("no longer has a Release file" alone) must fail fast.
_TRANSIENT_REGEXES: tuple[tuple[str, str], ...] = (
    ("cannot-initiate-connection", r"cannot initiate the connection to\b"),
    ("network-unreachable", r"network is unreachable"),
    ("dns-failure", r"(temporary failure resolving|could not resolve)\b"),
    ("connect-failure", r"could not connect to\b"),
    ("connection-error", r"connection (timed out|reset by peer|refused)"),
    ("socket-error", r"\b(econnreset|etimedout|enotfound|eai_again|enetunreach)\b"),
    ("socket-hangup", r"\b(ehostunreach|econnrefused)\b|socket hang up"),
    ("tls-error", r"tls handshake timeout|unexpected eof|ssl_error_syscall"),
    ("apt-remote-fetch", r"failed to fetch\s+https?://"),
    ("http-5xx", r"\b50[234]\s+(bad gateway|service unavailable|gateway time-?out)\b"),
    ("http-429", r"\b429\s+too many requests\b"),
)
TRANSIENT_NETWORK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(raw, re.IGNORECASE)) for label, raw in _TRANSIENT_REGEXES
)


@dataclass(frozen=True)
class RetryConfig:
    """Bounded retry policy enforcing 1..MAX_ALLOWED_ATTEMPTS and finite backoff."""

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    backoff_sec: float = DEFAULT_BACKOFF_SEC

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(
            self.max_attempts, int
        ):
            raise ValueError("max_attempts must be an integer")
        if not 1 <= self.max_attempts <= MAX_ALLOWED_ATTEMPTS:
            raise ValueError(f"max_attempts must be in 1..{MAX_ALLOWED_ATTEMPTS}")
        if (
            isinstance(self.backoff_sec, bool)
            or not isinstance(self.backoff_sec, (int, float))
            or not math.isfinite(self.backoff_sec)
            or not 0.0 <= self.backoff_sec <= MAX_BACKOFF_SEC
        ):
            raise ValueError(f"backoff_sec must be finite in 0..{MAX_BACKOFF_SEC}")


@dataclass(frozen=True)
class RetryOutcome:
    """Outcome summary after running a command under bounded retry."""

    returncode: int
    attempts: int
    transient_failures: int


def classify_transient_network_error(output: str) -> str | None:
    """Return the matched transient network signature label, or ``None``."""
    for label, pattern in TRANSIENT_NETWORK_PATTERNS:
        if pattern.search(output):
            return label
    return None


def _default_runner(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command), capture_output=True, text=True, errors="replace", check=False
    )


def _emit(proc: subprocess.CompletedProcess[str]) -> None:
    for stream, text in ((sys.stdout, proc.stdout), (sys.stderr, proc.stderr)):
        if text:
            stream.write(text)
            stream.flush()


def run_with_retry(
    command: Sequence[str],
    config: RetryConfig | None = None,
    *,
    runner: CommandRunner | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RetryOutcome:
    """Execute ``command`` with bounded retries for transient network errors."""
    if not command:
        raise ValueError("command must be non-empty")
    policy = config or RetryConfig()
    execute = runner or _default_runner
    transient = 0
    for attempt in range(1, policy.max_attempts + 1):
        proc = execute(list(command))
        _emit(proc)
        sig = (
            None
            if proc.returncode == 0
            else classify_transient_network_error(f"{proc.stdout}\n{proc.stderr}")
        )
        if proc.returncode == 0 or sig is None:
            return RetryOutcome(proc.returncode, attempt, transient)
        transient += 1
        if attempt == policy.max_attempts:
            logger.error(
                "::error::Exhausted %d/%d (%s).", attempt, policy.max_attempts, sig
            )
            return RetryOutcome(proc.returncode, attempt, transient)
        logger.warning(
            "::warning::Attempt %d/%d (%s); retry in %.1fs.",
            attempt,
            policy.max_attempts,
            sig,
            policy.backoff_sec,
        )
        sleep(policy.backoff_sec)
    raise AssertionError("unreachable retry loop exit")


def _parse_args(argv: Sequence[str] | None) -> tuple[RetryConfig, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--backoff-sec", type=float, default=DEFAULT_BACKOFF_SEC)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cmd = list(args.command[1:] if args.command[:1] == ["--"] else args.command)
    if not cmd:
        parser.error("command is required")
    return RetryConfig(args.max_attempts, args.backoff_sec), cmd


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning the child exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config, cmd = _parse_args(argv)
        return run_with_retry(cmd, config).returncode
    except ValueError as exc:
        logger.error("::error::Invalid retry configuration: %s", exc)
        return 2
    except FileNotFoundError as exc:
        logger.error("::error::Executable not found: %s", exc)
        return MISSING_EXECUTABLE_EXIT_CODE
    except OSError as exc:
        logger.error("::error::Failed to start command: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

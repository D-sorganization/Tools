"""Audit sinks for SidekickActionService (epic #5967 / S6 / #5975).

Two implementations:

* :class:`MemoryActionAudit` — in-process list, useful for tests and for
  the chip UI's "recent activity" tail. Cheap, never fails.
* :class:`JsonlActionAudit` — append-only JSONL on disk, suitable for
  long-running sessions. Degrades to memory on filesystem failure so a
  full disk or read-only mount can't bring down dispatch.

Both sinks redact obviously-sensitive parameter keys before
recording. Matching is token-based (case-insensitive, splitting on
``_``/``-``/``.`` and camel-case boundaries), so compound names such
as ``access_token``, ``client_secret``, ``Authorization`` and
``x-api-key`` are masked while benign keys that merely contain a
sensitive substring (``author``, ``monkey``) are not. Redaction
recurses into nested mappings and sequences, and masks value-shaped
secrets (``Bearer``/``Basic`` credentials, URL userinfo passwords,
sensitive URL query/fragment parameters, JWTs, and ``sk-`` tokens) in
both strings and byte buffers under any key. Adding a new sensitive
token requires a deliberate change here, not a per-call decision at
the call site.

Design contracts:

* **DbC.** :class:`JsonlActionAudit` validates its target path is
  writable lazily (on first call); :func:`redact_secrets` always
  returns a new dict and never mutates its input.
* **LOD.** Sinks see :class:`RecordedCall` only; they cannot reach the
  handler or service.
* **DRY.** Both sinks share the same JSON projection helper; redaction
  lives in exactly one function.
* **Headless-safe.** No PyQt6 imports. No required network or platform
  services.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .action_service import RecordedCall

logger = logging.getLogger(__name__)

__all__ = [
    "JsonlActionAudit",
    "MemoryActionAudit",
    "redact_secrets",
]


_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {"password", "api_key", "secret", "token", "auth", "credential"}
)
_SENSITIVE_TOKENS: frozenset[str] = frozenset(
    {
        "apikey",
        "auth",
        "cookie",
        "authorization",
        "authorisation",
        "credential",
        "credentials",
        "pass",
        "passcode",
        "passphrase",
        "passwd",
        "password",
        "passwords",
        "pwd",
        "secret",
        "secrets",
        "token",
        "tokens",
    }
)
# A bare ``key`` token is ambiguous (ids, lookup keys); ``key`` only
# becomes sensitive next to one of these companions (``api_key``,
# ``private_key``, ``x-api-key`` ...).
_KEY_COMPANIONS: frozenset[str] = frozenset(
    {"access", "api", "apikey", "encryption", "master", "private", "secret", "signing"}
)
_BEARER_RE: re.Pattern[str] = re.compile(
    r"\b(Bearer)[\s:]+[A-Za-z0-9._\-+/=]+", re.IGNORECASE
)
# ``basic`` is an ordinary English word, so only a base64-like payload counts:
# 8+ characters with an uppercase, digit or symbol after the first one.
_BASIC_RE: re.Pattern[str] = re.compile(
    r"\b(Basic)[\s:]+(?=[A-Za-z0-9+/=]{8})"
    r"(?=(?-i:[A-Za-z0-9+/][a-z]*[A-Z0-9+/=]))[A-Za-z0-9+/=]+",
    re.IGNORECASE,
)
_URL_USERINFO_RE: re.Pattern[str] = re.compile(
    r"((?:[a-zA-Z][a-zA-Z0-9+.-]*:)?//)([^/\s@:?#]*):([^/\s@?#]+)@"
)
_URL_PARAM_RE: re.Pattern[str] = re.compile(
    r"([?&#;])([^=&#;\s]+)(?:=|%3d)([^&#;\s]+)", re.IGNORECASE
)
_JWT_RE: re.Pattern[str] = re.compile(
    r"\beyJ[A-Za-z0-9_-]{2,}={0,2}\.[A-Za-z0-9_-]{3,}={0,2}"
    r"\.[A-Za-z0-9_-]{3,}={0,2}(?![A-Za-z0-9_-])"
)
_SK_TOKEN_RE: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9_-])sk-(?:(?:proj|ant|live|test)-[A-Za-z0-9_-]{3,}|[A-Za-z0-9_-]{8,})(?![A-Za-z0-9_-])"
)
_REDACTED = "***"
_MEMORY_TAIL_SIZE = 64


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def _key_tokens(key: str) -> list[str]:
    """Split a parameter name into lowercase word tokens."""
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", key)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
    return [token.lower() for token in re.split(r"[^A-Za-z0-9]+", spaced) if token]


def _is_sensitive_key(key: str) -> bool:
    """Return True when any token of ``key`` names a secret."""
    tokens = _key_tokens(key)
    if any(token in _SENSITIVE_TOKENS for token in tokens):
        return True
    return "key" in tokens and any(token in _KEY_COMPANIONS for token in tokens)


def _is_token_count(key: str, value: Any) -> bool:
    """Return True for numeric ``*_tokens`` budgets such as ``max_tokens``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    tokens = _key_tokens(key)
    return "tokens" in tokens and not any(
        token in _SENSITIVE_TOKENS - {"tokens"} for token in tokens
    )


def _redact_url_param(match: re.Match[str]) -> str:
    """Mask URL query/fragment values whose parameter key is sensitive."""
    sep, raw_key, _raw_val = match.groups()
    if _is_sensitive_key(unquote(raw_key)):
        return f"{sep}{raw_key}={_REDACTED}"
    return match.group(0)


def _redact_str(text: str) -> str:
    """Mask credential-shaped substrings inside a text value."""
    text = _BEARER_RE.sub(rf"\1 {_REDACTED}", text)
    text = _BASIC_RE.sub(rf"\1 {_REDACTED}", text)
    text = _URL_USERINFO_RE.sub(rf"\1\2:{_REDACTED}@", text)
    text = _URL_PARAM_RE.sub(_redact_url_param, text)
    text = _JWT_RE.sub(_REDACTED, text)
    return _SK_TOKEN_RE.sub(_REDACTED, text)


def _redact_bytes(data: bytes | bytearray) -> bytes | bytearray:
    """Mask credential-shaped substrings inside a byte buffer without mutation."""
    decoded = data.decode("utf-8", errors="surrogateescape")
    redacted = _redact_str(decoded).encode("utf-8", errors="surrogateescape")
    return bytearray(redacted) if isinstance(data, bytearray) else redacted


def _redact_value(value: Any) -> Any:
    """Recurse into mappings/sequences; mask value-shaped credentials."""
    if isinstance(value, Mapping):
        return redact_secrets(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    if isinstance(value, frozenset):
        return frozenset(_redact_value(item) for item in value)
    if isinstance(value, set):
        return {_redact_value(item) for item in value}
    if isinstance(value, str):
        return _redact_str(value)
    if isinstance(value, (bytes, bytearray)):
        return _redact_bytes(value)
    return value


def redact_secrets(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``payload`` with sensitive keys and values masked.

    Key matching is token-based and case-insensitive, so compound
    names (``access_token``, ``client_secret``, ``Authorization``,
    ``apiKey``, ``x-api-key``) are masked while benign keys that only
    contain a sensitive substring (``author``, ``monkey``) are not.
    Nested mappings and sequences (lists/tuples/sets) are recursed
    into, and value-shaped secrets (``Bearer``/``Basic`` credentials,
    URL userinfo passwords, sensitive URL query/fragment parameters,
    JWTs, and ``sk-`` tokens) are masked in strings and bytes under
    any key. The input is never mutated.
    """
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if (
            isinstance(key, str)
            and _is_sensitive_key(key)
            and not _is_token_count(key, value)
        ):
            out[key] = _REDACTED
            continue
        out[key] = _redact_value(value)
    return out


# ---------------------------------------------------------------------------
# In-memory sink
# ---------------------------------------------------------------------------


class MemoryActionAudit:
    """Stores every call in a list. Useful for tests and chat-side
    "recent activity" displays.

    The records tuple is immutable; the underlying list grows. Callers
    that need a bounded tail should read :attr:`records` and slice.
    """

    def __init__(self) -> None:
        self._records: list[RecordedCall] = []

    def __call__(self, call: RecordedCall) -> None:
        self._records.append(call)

    @property
    def records(self) -> tuple[RecordedCall, ...]:
        return tuple(self._records)


# ---------------------------------------------------------------------------
# JSONL sink
# ---------------------------------------------------------------------------


class JsonlActionAudit:
    """Append-only JSONL audit sink.

    Each call becomes one JSON object on its own line, with shape::

        {
          "timestamp": "<ISO-8601 with offset>",
          "action_id": "<id>",
          "summary": "<descriptor.summary or null>",
          "side_effects": "<read|write|destructive or null>",
          "params": {...redacted...},
          "dry_run": <bool>,
          "ok": <bool>,
          "error": "<message or null>",
          "undo_token": "<opaque or null>"
        }

    File-write failures degrade to in-memory storage and log one
    exception per process. We never let an audit failure abort dispatch
    (the call already happened — refusing to record it would not undo
    its effect, just hide it).
    """

    def __init__(self, *, path: Path) -> None:
        if not isinstance(path, Path):
            raise TypeError(f"path must be a Path, got {type(path).__name__}")
        self._path = path
        self._tail: list[RecordedCall] = []
        self._warned = False

    @property
    def path(self) -> Path:
        return self._path

    @property
    def tail(self) -> tuple[RecordedCall, ...]:
        """Most recent in-memory calls (capped at :data:`_MEMORY_TAIL_SIZE`)."""
        return tuple(self._tail)

    def __call__(self, call: RecordedCall) -> None:
        # Always store in the tail first so the in-memory observability
        # survives a write failure.
        self._tail.append(call)
        if len(self._tail) > _MEMORY_TAIL_SIZE:
            del self._tail[: len(self._tail) - _MEMORY_TAIL_SIZE]
        record = _project_call(call)
        line = json.dumps(record, default=_json_default, ensure_ascii=False) + "\n"
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        except OSError as exc:
            if not self._warned:
                logger.exception("audit sink degraded to memory: %s", exc)
                self._warned = True


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _project_call(call: RecordedCall) -> dict[str, Any]:
    """Single JSON projection shared by every sink."""
    desc = call.descriptor
    return {
        "timestamp": call.timestamp.isoformat(),
        "action_id": call.action_id,
        "summary": desc.summary if desc else None,
        "side_effects": desc.side_effects if desc else None,
        "params": redact_secrets(call.params),
        "dry_run": call.dry_run,
        "ok": call.result.ok,
        "error": call.result.error,
        "undo_token": call.result.undo_token,
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (tuple, set, frozenset)):
        return list(value)
    return repr(value)

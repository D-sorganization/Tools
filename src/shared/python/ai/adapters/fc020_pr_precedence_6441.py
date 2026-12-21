"""Multi-source CLI/API PR precedence resolver (Tools#6441, FC-020).

Pure stdlib seam: five ingress channels are evaluated in strict rank order
while lower-tier explicit bindings stay active for cross-source conflict
detection. Generic branch-slug digits (``feat-v2``, ``release-2026``) are
diagnostic only and never beat an explicit PR binding. All contract checks
are explicit ``python -O``-safe raises (no bare asserts).

Wiring status (Tools #6470): library-only for now; no production caller
wires this resolver yet.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

MAX_PR_NUMBER: Final[int] = 2_147_483_647
MAX_FIELD_CHARS: Final[int] = 8_192
MAX_CONTAINER_DEPTH: Final[int] = 16
MAX_TRAILER_ITEMS: Final[int] = 64

_TOKEN_RE = r"[^\s,;()\[\]{}<>\"']+"
_PR_HASH_RE = re.compile(rf"(?i)\bPR\s*#({_TOKEN_RE})")
_PULL_SLASH_RE = re.compile(rf"(?i)\bpull/({_TOKEN_RE})")
_BARE_HASH_RE = re.compile(rf"#({_TOKEN_RE})")
_ISSUE_SPAN_RE = re.compile(
    rf"(?i)\b(?:closes?|fixes|issues?|resolves?|refs?)\s*#{_TOKEN_RE}"
)
_TRAILER_RE = re.compile(rf"(?i)\b(?:pull-request|refs-pr|pr)\s*:\s*#({_TOKEN_RE})")
_SLUG_PATTERNS = (
    re.compile(r"(?i)^pr[-\/](\d+)$"),
    re.compile(r"(?i)^pull[-\/](\d+)$"),
    re.compile(r"(?i)^(?:refs/)?pull/(\d+)(?:/head)?$"),
)
_ALLOWED_CONTROLS: Final[frozenset[str]] = frozenset("\t\n\r")


class PRBindingSource(StrEnum):
    """Ingress channel a PR binding came from, highest rank first."""

    CLI_FLAG = "cli_flag"
    ENV_VAR = "env_var"
    COMMIT_TRAILER = "commit_trailer"
    FREE_TEXT = "free_text"
    BRANCH_SLUG = "branch_slug"


class PRPrecedenceContractError(ValueError):
    """Typed contract failure carrying a stable machine-readable code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        conflicts: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.conflicts: tuple[tuple[str, int], ...] = (
            tuple(sorted(conflicts.items())) if conflicts else ()
        )


@dataclass(frozen=True, slots=True)
class PRBindingResolution:
    """Deterministic outcome of :func:`resolve_pr_binding`."""

    pr_number: int
    winning_source: PRBindingSource
    consistent_sources: tuple[PRBindingSource, ...]
    overridden_sources: tuple[tuple[PRBindingSource, int], ...]
    ignored_branch_slug: str | None


def _fail(code: str, message: str) -> PRPrecedenceContractError:
    return PRPrecedenceContractError(code, message)


def _children_of(value: object) -> tuple[object, ...] | None:
    if isinstance(value, Mapping):
        items: list[object] = []
        for key, item in value.items():
            items.append(key)
            items.append(item)
        return tuple(items)
    if isinstance(value, (set, frozenset)):
        return tuple(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(value)
    return None


def _guard_container(root: object) -> None:
    """Iteratively reject cyclic or overly deep containers (no recursion)."""
    stack: list[tuple[object, int, frozenset[int]]] = [(root, 0, frozenset())]
    while stack:
        current, depth, ancestors = stack.pop()
        if depth > MAX_CONTAINER_DEPTH:
            raise _fail(
                "CYCLIC_OR_DEEP_INPUT", "container nesting exceeds maximum depth"
            )
        children = _children_of(current)
        if children is None:
            continue
        identity = id(current)
        if identity in ancestors:
            raise _fail("CYCLIC_OR_DEEP_INPUT", "cyclic container graph detected")
        next_ancestors = ancestors | {identity}
        for child in children:
            stack.append((child, depth + 1, next_ancestors))


def _check_text(value: str) -> None:
    """Enforce field length and reject zero-width/bidi/control code points."""
    if len(value) > MAX_FIELD_CHARS:
        raise _fail("INPUT_TOO_LONG", "field exceeds maximum length")
    for char in value:
        if char in _ALLOWED_CONTROLS:
            continue
        if unicodedata.category(char) in ("Cf", "Cc"):
            raise _fail(
                "INVALID_UNICODE_TOKEN", "forbidden zero-width or control character"
            )


def _parse_token(token: str) -> int:
    """Parse an ASCII digit token strictly; fail closed on any malformation."""
    cleaned = token.rstrip(".")
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        raise _fail("OUT_OF_RANGE_PR_NUMBER", "PR number token is not an ASCII integer")
    if len(cleaned.lstrip("0")) > 10:
        raise _fail("OUT_OF_RANGE_PR_NUMBER", "PR number exceeds maximum")
    try:
        number = int(cleaned)
    except ValueError as exc:
        raise _fail("OUT_OF_RANGE_PR_NUMBER", "PR number is not parseable") from exc
    if number < 1 or number > MAX_PR_NUMBER:
        raise _fail("OUT_OF_RANGE_PR_NUMBER", "PR number out of range")
    return number


def _distinct(numbers: Sequence[int], source: str) -> int | None:
    unique = set(numbers)
    if len(unique) > 1:
        raise _fail(
            "AMBIGUOUS_MULTI_PR_REF",
            f"{source} contains multiple distinct PR numbers",
        )
    return next(iter(unique)) if unique else None


def _cli_binding(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise _fail("INVALID_INPUT_TYPE", "cli_pr must be int, str, or None")
    if isinstance(value, str):
        _check_text(value)
        stripped = value.strip()
        if not stripped:
            raise _fail("OUT_OF_RANGE_PR_NUMBER", "cli_pr string is empty")
        return _parse_token(stripped)
    if value < 1 or value > MAX_PR_NUMBER:
        raise _fail("OUT_OF_RANGE_PR_NUMBER", "cli_pr out of range")
    return int(value)


def _env_binding(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _fail("INVALID_INPUT_TYPE", "env_pr must be str or None")
    _check_text(value)
    stripped = value.strip()
    if not stripped:
        return None
    return _parse_token(stripped)


def _trailer_binding(value: object) -> int | None:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise _fail("INVALID_INPUT_TYPE", "commit_trailers must be a sequence of str")
    if len(value) > MAX_TRAILER_ITEMS:
        raise _fail("INPUT_TOO_LONG", "too many commit trailers")
    numbers: list[int] = []
    for item in value:
        if not isinstance(item, str):
            raise _fail("INVALID_INPUT_TYPE", "commit trailers must be strings")
        _check_text(item)
        for match in _TRAILER_RE.finditer(item):
            numbers.append(_parse_token(match.group(1)))
    return _distinct(numbers, "commit_trailers")


def _free_text_binding(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _fail("INVALID_INPUT_TYPE", "free_text must be str or None")
    _check_text(value)
    masked = _ISSUE_SPAN_RE.sub(" ", value)
    tokens: list[str] = []
    for pattern in (_PR_HASH_RE, _PULL_SLASH_RE, _BARE_HASH_RE):
        tokens.extend(match.group(1) for match in pattern.finditer(masked))
    numbers = [_parse_token(token) for token in tokens]
    return _distinct(numbers, "free_text")


def _branch_binding(value: object) -> tuple[int | None, str | None]:
    """Return (explicit PR candidate, ignored generic slug)."""
    if value is None:
        return None, None
    if not isinstance(value, str):
        raise _fail("INVALID_INPUT_TYPE", "branch_slug must be str or None")
    _check_text(value)
    slug = value.strip()
    if not slug:
        return None, None
    for pattern in _SLUG_PATTERNS:
        match = pattern.match(slug)
        if match:
            return _parse_token(match.group(1)), None
    return None, slug


def resolve_pr_binding(
    payload: Mapping[str, object] | None = None,
    *,
    cli_pr: object = None,
    env_pr: object = None,
    branch_slug: object = None,
    commit_trailers: object = (),
    free_text: object = None,
    allow_higher_tier_override: bool = False,
) -> PRBindingResolution:
    """Resolve one PR number from five ingress channels in strict rank order.

    Raises :class:`PRPrecedenceContractError` fail-closed on ambiguous
    intra-source references, cross-source conflicts (unless
    ``allow_higher_tier_override``), wrong types, non-finite or out-of-range
    values, forbidden Unicode tokens, and cyclic/deep containers.
    """
    if not isinstance(allow_higher_tier_override, bool):
        raise _fail("INVALID_INPUT_TYPE", "allow_higher_tier_override must be bool")
    if payload is not None and not isinstance(payload, Mapping):
        raise _fail("INVALID_INPUT_TYPE", "payload must be a mapping or None")
    _guard_container(payload)
    _guard_container(commit_trailers)

    effective: dict[str, object] = dict(payload) if payload is not None else {}
    merged = {
        "cli_pr": cli_pr,
        "env_pr": env_pr,
        "branch_slug": branch_slug,
        "free_text": free_text,
    }
    for key, current in merged.items():
        if current is None and key in effective:
            merged[key] = effective[key]
    cli_pr, env_pr = merged["cli_pr"], merged["env_pr"]
    branch_slug, free_text = merged["branch_slug"], merged["free_text"]
    if not commit_trailers and "commit_trailers" in effective:
        commit_trailers = effective["commit_trailers"]
        _guard_container(commit_trailers)

    branch_number, ignored_slug = _branch_binding(branch_slug)
    ranked: list[tuple[PRBindingSource, int | None]] = [
        (PRBindingSource.CLI_FLAG, _cli_binding(cli_pr)),
        (PRBindingSource.ENV_VAR, _env_binding(env_pr)),
        (PRBindingSource.COMMIT_TRAILER, _trailer_binding(commit_trailers)),
        (PRBindingSource.FREE_TEXT, _free_text_binding(free_text)),
        (PRBindingSource.BRANCH_SLUG, branch_number),
    ]
    bindings = [(source, number) for source, number in ranked if number is not None]
    if not bindings:
        raise _fail("NO_PR_REFERENCE", "no source yields a PR binding")

    distinct = {number for _, number in bindings}
    if len(distinct) > 1 and not allow_higher_tier_override:
        raise PRPrecedenceContractError(
            "CROSS_SOURCE_PR_CONFLICT",
            "populated PR sources disagree",
            conflicts={source.value: number for source, number in bindings},
        )

    winning_source, winning_number = bindings[0]
    consistent = tuple(
        source for source, number in bindings if number == winning_number
    )
    overridden = tuple(
        (source, number) for source, number in bindings if number != winning_number
    )
    if type(winning_number) is not int or not 1 <= winning_number <= MAX_PR_NUMBER:
        raise _fail("OUT_OF_RANGE_PR_NUMBER", "resolved PR number out of range")
    return PRBindingResolution(
        pr_number=winning_number,
        winning_source=winning_source,
        consistent_sources=consistent,
        overridden_sources=overridden if allow_higher_tier_override else (),
        ignored_branch_slug=ignored_slug,
    )

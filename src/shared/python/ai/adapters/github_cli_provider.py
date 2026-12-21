"""GitHub CLI agent provider — wraps ``gh`` as a chat-level CLI agent.

Tools issue: #2899.

Complementary to the GitHub MCP server (Tools #2897). Both ship side-by-side
because they serve different user intents:

- **MCP server** (Tools #2897): the model calls structured GitHub tools
  (``list_issues``, ``create_issue``, ...) with JSON payloads. Programmatic,
  deterministic, tool-call-shaped.
- **CLI provider** (this module): the chat talks to ``gh`` like a shell user.
  The chat history shows ``$ gh issue list --me`` and its raw output.
  Natural for ad-hoc developer workflows.

The provider is a thin layer on top of ``subprocess`` that:

1. Detects user intent from natural-language prompts via regex
   (:func:`detect_gh_intent`). Phase 1 covers the most common verbs;
   Phase 2 will route ambiguous prompts to an LLM dispatcher.
2. Runs ``gh`` with the constructed argument list, streaming stdout back
   as :class:`AgentChunk` instances.
3. Reports authentication state via ``gh auth status``.

Design-by-Contract:
    Preconditions:
        - :meth:`GitHubCliProvider.send` requires :meth:`is_available` to
          be ``True``.
        - :meth:`GitHubCliProvider.send_message` requires a non-empty
          message.
        - ``GitHubCliProvider(repository=...)`` requires an ``owner/repo``
          scope; anything else raises :class:`ValueError`.
    Postconditions:
        - :meth:`cancel` is idempotent — repeated calls are safe even if no
          process is running.
        - :meth:`stream` always yields a final chunk with ``is_final=True``.
        - A write (:class:`GhIntent` with ``requires_repository``) reaches
          ``gh`` only with an explicit ``--repo``; an unresolvable
          repository starts no process. Writes must not inherit the
          repository of whichever checkout the process happens to run in
          (Tools #6274).
        - A numbered mutation whose target does not resolve to exactly one
          numbered object yields :class:`GhWriteRejection`, never a write:
          multi-target requests are rejected naming every target rather
          than narrowed to the first one (Tools #6470).
        - The whole request is parsed before any command is built: a request
          naming more than one mutation, or more than one ``owner/repo``
          scope, yields :class:`GhWriteRejection` and starts no process, so
          no operation can run that the request did not name (Tools #6473).

FC-020 wiring status (Tools #6470): :func:`resolve_session_count` and the
``fc020_pr_precedence_6441`` resolver are library-only for now; no
production caller wires them, only the contract tests do.

Example::

    >>> provider = GitHubCliProvider()
    >>> if provider.is_available():
    ...     result = provider.send("list my issues")
    ...     print(result.stdout)
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from shared.python.ai.adapters.base import BaseAgentAdapter, ToolDeclaration
from shared.python.ai.types import (
    AgentChunk,
    AgentResponse,
    ConversationContext,
    ProviderCapabilities,
    ProviderCapability,
)
from shared.python.contracts import precondition
from shared.python.logging_pkg.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = get_logger(__name__)

GH_EXECUTABLE = "gh"
DEFAULT_TIMEOUT = 120.0  # [s]
REPOSITORY_FLAG = "--repo"


# ---------------------------------------------------------------------------
# Intent detection (Phase 1 — regex)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GhIntent:
    """Resolved ``gh`` invocation derived from a natural-language prompt.

    Attributes:
        args: ``gh`` subcommand arguments (no leading ``gh``).
        requires_confirmation: Destructive intents (create, merge, close,
            delete) carry ``True`` so the chat layer can prompt the user.
        requires_repository: Write intents carry ``True``: they must run
            against an explicit repository rather than the checkout the
            process happens to inherit.
        repository: The resolved ``owner/repo`` scope, or ``None`` when the
            message and the provider both failed to name one.

    Invariant:
        ``repository is not None`` implies :data:`REPOSITORY_FLAG` appears in
        :attr:`args` — the two are always built together by
        :func:`_write_intent`.
    """

    args: list[str] = field(default_factory=list)
    requires_confirmation: bool = False
    requires_repository: bool = False
    repository: str | None = None


@dataclass(frozen=True)
class GhWriteRejection:
    """A mutation request refused before it ever became a write.

    :func:`classify_gh_request` produces this when a request clearly asks
    for a numbered mutation but its target set is not exactly one
    resolvable object: classification must come from a resolved command,
    and narrowing a multi-object write is how the wrong object gets
    modified (Tools #6470).

    Attributes:
        code: ``"MULTI_TARGET_MUTATION"``, ``"UNRESOLVED_MUTATION_TARGET"``,
            ``"CONFLICTING_OPERATIONS"`` or ``"AMBIGUOUS_REPOSITORY_SCOPE"``.
        targets: Every numbered object the request referenced.
        operations: Every distinct mutation the request carried (conflict).
        repositories: Every distinct ``owner/repo`` scope the request named
            (ambiguous scope).
        detail: Human-readable cause, safe to show to the chat user.
    """

    code: str
    targets: tuple[int, ...] = ()
    operations: tuple[str, ...] = ()
    repositories: tuple[str, ...] = ()
    detail: str = ""


_MULTI_TARGET_MUTATION_CODE = "MULTI_TARGET_MUTATION"
_UNRESOLVED_TARGET_CODE = "UNRESOLVED_MUTATION_TARGET"
_CONFLICTING_OPERATIONS_CODE = "CONFLICTING_OPERATIONS"
_AMBIGUOUS_REPOSITORY_CODE = "AMBIGUOUS_REPOSITORY_SCOPE"


MAX_PR_COMMAND_LENGTH = 8192
MAX_PR_NUMBER = 2_147_483_647
MAX_ISSUE_NUMBER = MAX_PR_NUMBER
MAX_SESSION_COUNT = MAX_PR_NUMBER


class PRReferenceContractError(ValueError):
    """Raised when a PR reference string violates the parsing contract."""

    def __init__(
        self, code: str, message: str, *, candidates: tuple[int, ...] = ()
    ) -> None:
        super().__init__(message)
        self.code = code
        self.candidates = candidates


_TITLE_QUOTED = re.compile(r"""['"]([^'"]+)['"]""")
_REPO_REF = re.compile(r"\b([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)\b")
_PR_KEYWORD_NUMBER = re.compile(
    r"\b(?:pr|pull\s+request)(?:\s+#?|\s*#)(\d+)(?!\.\d)\b", re.IGNORECASE
)
_HASH_REF_NUMBER = re.compile(r"(?:^|[\s:(,])#(\d+)(?!\.\d)\b")
_ISSUE_KEYWORD_NUMBER = re.compile(
    r"\bissue(?:\s+#?|\s*#)(\d+)(?!\.\d)\b", re.IGNORECASE
)
_SESSION_COUNT_NUMBER = re.compile(
    r"(?<![\w.,+\-\u2212])([0-9]+)(?![.,]?[0-9])\s+sessions?\b",
    re.IGNORECASE | re.ASCII,
)
_ISSUE_CREATE_OP = re.compile(r"\bcreate (an? )?issue\b")
_ISSUE_CLOSE_OP = re.compile(r"\b(close|closing) (an? )?issue\b")
_PR_MERGE_OP = re.compile(r"\bmerge (a |the )?pr\b|\bmerge pull request\b")
_PR_CREATE_OP = re.compile(r"\bcreate (a )?pr\b|\bcreate pull request\b")

_MUTATION_OPERATIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("issue create", _ISSUE_CREATE_OP),
    ("issue close", _ISSUE_CLOSE_OP),
    ("pr create", _PR_CREATE_OP),
    ("pr merge", _PR_MERGE_OP),
)
# GitHub account names are <=39 chars of alphanumerics and single hyphens;
# repository names are <=100 chars of alphanumerics, hyphens, dots, underscores.
_GITHUB_REPO_SCOPE = re.compile(
    r"\A[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?"
    r"/"
    r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?\Z"
)


def _is_repo_scope(candidate: str) -> bool:
    """Return ``True`` when *candidate* is a usable ``owner/repo`` scope."""
    return bool(_GITHUB_REPO_SCOPE.match(candidate))


def _continues_path(text: str, match: re.Match[str]) -> bool:
    """Return ``True`` when *match* is a slice of a longer filesystem path.

    ``_REPO_REF`` cannot see the separators around it, so ``src/shared``
    inside ``src/shared/python`` looks exactly like ``owner/repo``. Naming a
    file in a request must not aim a destructive ``gh`` write at a
    repository called ``src/shared``.
    """
    before = text[match.start() - 1] if match.start() > 0 else ""
    after = text[match.end()] if match.end() < len(text) else ""
    return before == "/" or after == "/"


def _validate_pr_command_text(
    command_text: str, *, no_reference_code: str = "NO_PR_REFERENCE"
) -> None:
    """Enforce input type, length, and non-empty preconditions for PR parsing."""
    if not isinstance(command_text, str):
        raise PRReferenceContractError(
            "INVALID_INPUT_TYPE",
            f"Expected str for command_text, got {type(command_text).__name__}",
        )
    if len(command_text) > MAX_PR_COMMAND_LENGTH:
        raise PRReferenceContractError(
            "INVALID_INPUT_LENGTH",
            f"command_text exceeds {MAX_PR_COMMAND_LENGTH} characters",
        )
    if not command_text.strip():
        raise PRReferenceContractError(
            no_reference_code, "command_text is empty or whitespace"
        )


def _parse_bounded_token(
    token: str, *, label: str, maximum: int, out_of_range_code: str
) -> int:
    """Convert a digit *token* to ``int`` without leaking ``ValueError``.

    Tokens longer (after leading zeros) than *maximum* has digits are out
    of range by construction, so reject them before ``int()``; Python's
    4300-digit string-conversion limit would otherwise raise a raw
    ``ValueError`` for tokens well within ``MAX_PR_COMMAND_LENGTH``.
    """
    significant = token.lstrip("0")
    if len(significant) > len(str(maximum)):
        raise PRReferenceContractError(
            out_of_range_code,
            f"{label} number out of valid range [1, {maximum}]",
        )
    try:
        return int(significant or "0")
    except ValueError as exc:
        raise PRReferenceContractError(
            out_of_range_code,
            f"{label} number out of valid range [1, {maximum}]",
        ) from exc


def _resolve_bounded_number(
    command_text: str,
    *,
    keyword_pattern: re.Pattern[str],
    label: str,
    maximum: int,
    no_reference_code: str,
    out_of_range_code: str,
    ambiguous_code: str,
    allow_hash_fallback: bool = True,
) -> int:
    """Resolve the number bound to *keyword_pattern*, else a bare ``#ref``.

    Keyword-bound matches win over every other number in the text (branch
    digits, earlier unrelated ``#refs``) — the FC-020 wrong-number class.
    """
    _validate_pr_command_text(command_text, no_reference_code=no_reference_code)

    raw_matches = keyword_pattern.findall(command_text)
    if not raw_matches and allow_hash_fallback:
        raw_matches = _HASH_REF_NUMBER.findall(command_text)

    if not raw_matches:
        raise PRReferenceContractError(
            no_reference_code,
            f"No unambiguous {label} reference found in command_text",
        )

    candidates: list[int] = []
    for token in raw_matches:
        value = _parse_bounded_token(
            token, label=label, maximum=maximum, out_of_range_code=out_of_range_code
        )
        if value < 1 or value > maximum:
            raise PRReferenceContractError(
                out_of_range_code,
                f"{label} number {value} out of valid range [1, {maximum}]",
            )
        if value not in candidates:
            candidates.append(value)

    if len(candidates) > 1:
        raise PRReferenceContractError(
            ambiguous_code,
            f"Multiple distinct {label} numbers found: {candidates}",
            candidates=tuple(candidates),
        )

    result = candidates[0]
    if isinstance(result, bool) or not isinstance(result, int) or result < 1:
        raise PRReferenceContractError(
            "POSTCONDITION_FAILED", f"Resolved {label} number must be a positive int"
        )
    return result


def resolve_pr_number(command_text: str) -> int:
    """Extract a PR number bound to PR/merge context; never match branch digits.

    Preconditions:
        - *command_text* must be a non-empty ``str`` of length <= 8192.
        - *command_text* must contain an unambiguous PR reference.

    Postconditions:
        - Returns a positive ``int`` in ``[1, MAX_PR_NUMBER]``.
    """
    return _resolve_bounded_number(
        command_text,
        keyword_pattern=_PR_KEYWORD_NUMBER,
        label="PR",
        maximum=MAX_PR_NUMBER,
        no_reference_code="NO_PR_REFERENCE",
        out_of_range_code="OUT_OF_RANGE_PR_NUMBER",
        ambiguous_code="AMBIGUOUS_PR_REFERENCE",
    )


def resolve_issue_number(command_text: str) -> int:
    """Extract an issue number bound to the ``issue`` keyword.

    Same contract as :func:`resolve_pr_number` with ``[1, MAX_ISSUE_NUMBER]``:
    an earlier unrelated ``#ref`` or branch digit never beats the
    issue-keyword-bound number.
    """
    return _resolve_bounded_number(
        command_text,
        keyword_pattern=_ISSUE_KEYWORD_NUMBER,
        label="issue",
        maximum=MAX_ISSUE_NUMBER,
        no_reference_code="NO_ISSUE_REFERENCE",
        out_of_range_code="OUT_OF_RANGE_ISSUE_NUMBER",
        ambiguous_code="AMBIGUOUS_ISSUE_REFERENCE",
    )


def resolve_session_count(command_text: str) -> int:
    """Extract the count bound to the ``session(s)`` keyword.

    Same bounded contract as :func:`resolve_pr_number` with
    ``[1, MAX_SESSION_COUNT]``, but with no ``#ref`` fallback: an earlier
    unrelated number (e.g. ``20`` in ``branch feat-v20``) and a bare ``#ref``
    never count as a session count, so ``2 sessions`` is never read as 20.
    """
    return _resolve_bounded_number(
        command_text,
        keyword_pattern=_SESSION_COUNT_NUMBER,
        label="session count",
        maximum=MAX_SESSION_COUNT,
        no_reference_code="NO_SESSION_REFERENCE",
        out_of_range_code="OUT_OF_RANGE_SESSION_COUNT",
        ambiguous_code="AMBIGUOUS_SESSION_REFERENCE",
        allow_hash_fallback=False,
    )


def _resolve_optional_pr_number(message: str) -> str | None:
    """Return the resolved PR number as a string, or ``None`` if absent/ambiguous."""
    try:
        return str(resolve_pr_number(message))
    except PRReferenceContractError:
        return None


def _extract_number(message: str) -> str | None:
    """Return the issue-keyword-bound number, or ``None`` if absent/invalid."""
    try:
        return str(resolve_issue_number(message))
    except PRReferenceContractError:
        return None


def _extract_title(message: str) -> str | None:
    match = _TITLE_QUOTED.search(message)
    return match.group(1) if match else None


def _extract_repo(message: str) -> str | None:
    """Return the repository scope that *message* targets, or ``None``.

    Quoted spans are stripped first: text inside quotes is the title or body
    the user wants recorded, never the repository to write to.
    """
    unquoted = _TITLE_QUOTED.sub(" ", message)
    for match in _REPO_REF.finditer(unquoted):
        if _continues_path(unquoted, match):
            continue
        candidate = match.group(1)
        if _is_repo_scope(candidate):
            return candidate
    return None


def _mutation_operations(message: str) -> tuple[str, ...]:
    """Return every distinct mutation the whole request asks for, in order.

    Quoted spans are removed first: ``create issue titled 'close issue #9'``
    names text to record, never a second command (Tools #6473).
    """
    unquoted = _TITLE_QUOTED.sub(" ", message).lower()
    found: list[tuple[int, str]] = []
    for name, pattern in _MUTATION_OPERATIONS:
        match = pattern.search(unquoted)
        if match is not None:
            found.append((match.start(), name))
    return tuple(name for _, name in sorted(found))


def _repo_scopes(message: str) -> tuple[str, ...]:
    """Return every distinct ``owner/repo`` scope the request names, in order.

    GitHub scopes are case-insensitive, so a repeat that differs only in case
    is one scope, not an ambiguity (Tools #6473).
    """
    unquoted = _TITLE_QUOTED.sub(" ", message)
    scopes: list[str] = []
    seen: set[str] = set()
    for match in _REPO_REF.finditer(unquoted):
        if _continues_path(unquoted, match):
            continue
        candidate = match.group(1)
        if not _is_repo_scope(candidate) or candidate.casefold() in seen:
            continue
        seen.add(candidate.casefold())
        scopes.append(candidate)
    return tuple(scopes)


def _whole_mutation_rejection(message: str) -> GhWriteRejection | None:
    """Refuse a mutation request that is not one operation on one scope.

    The whole request is parsed before any domain-specific dispatch runs, so
    a command can never mutate in a domain other than the one it named, nor
    land on whichever repository happened to be mentioned first (Tools
    #6473). Returns ``None`` for a request that is not a mutation at all.
    """
    operations = _mutation_operations(message)
    if not operations:
        return None
    if len(operations) > 1:
        return GhWriteRejection(
            code=_CONFLICTING_OPERATIONS_CODE,
            operations=operations,
            detail=f"request carries several mutations ({', '.join(operations)})",
        )
    scopes = _repo_scopes(message)
    if len(scopes) > 1:
        return GhWriteRejection(
            code=_AMBIGUOUS_REPOSITORY_CODE,
            repositories=scopes,
            detail=f"request names several repositories ({', '.join(scopes)})",
        )
    return None


def _write_intent(
    args: list[str], message: str, default_repository: str | None
) -> GhIntent:
    """Build the intent for a destructive ``gh`` write.

    The repository named in the message wins over *default_repository* so a
    provider configured for one project can still be pointed elsewhere.
    """
    repository = _extract_repo(message) or default_repository
    command = [*args, REPOSITORY_FLAG, repository] if repository else list(args)
    return GhIntent(
        args=command,
        requires_confirmation=True,
        requires_repository=True,
        repository=repository,
    )


@dataclass(frozen=True)
class _NumberedTargetDomain:
    """How one numbered-object class (issue or PR) is resolved from a message."""

    label: str
    maximum: int
    out_of_range_code: str
    resolve: Callable[[str], int]
    keyword_pattern: re.Pattern[str]


_ISSUE_TARGET = _NumberedTargetDomain(
    label="issue",
    maximum=MAX_ISSUE_NUMBER,
    out_of_range_code="OUT_OF_RANGE_ISSUE_NUMBER",
    resolve=resolve_issue_number,
    keyword_pattern=_ISSUE_KEYWORD_NUMBER,
)
_PR_TARGET = _NumberedTargetDomain(
    label="PR",
    maximum=MAX_PR_NUMBER,
    out_of_range_code="OUT_OF_RANGE_PR_NUMBER",
    resolve=resolve_pr_number,
    keyword_pattern=_PR_KEYWORD_NUMBER,
)

_AMBIGUOUS_CODES = frozenset({"AMBIGUOUS_PR_REFERENCE", "AMBIGUOUS_ISSUE_REFERENCE"})


def _extra_numbered_targets(
    message: str, domain: _NumberedTargetDomain, number: int
) -> tuple[int, ...]:
    """Return numbered objects referenced after the keyword-bound match.

    A trailing ``#N`` is a second target; an earlier ``#ref`` is a FC-020
    mention, never a target (Tools #6470).
    """
    match = domain.keyword_pattern.search(message)
    if match is None:
        return ()
    extras: list[int] = []
    for ref in _HASH_REF_NUMBER.finditer(message, match.end()):
        value = _parse_bounded_token(
            ref.group(1),
            label=domain.label,
            maximum=domain.maximum,
            out_of_range_code=domain.out_of_range_code,
        )
        if value != number and value not in extras:
            extras.append(value)
    return tuple(extras)


def _resolved_write_intent(
    domain: _NumberedTargetDomain,
    args: list[str],
    message: str,
    default_repository: str | None,
) -> GhIntent | GhWriteRejection:
    """Build a numbered write only from a fully resolved single target.

    The rejection outcome carries every target the request referenced.
    """
    try:
        number = domain.resolve(message)
        extras = _extra_numbered_targets(message, domain, number)
    except PRReferenceContractError as exc:
        code = (
            _MULTI_TARGET_MUTATION_CODE
            if exc.code in _AMBIGUOUS_CODES
            else _UNRESOLVED_TARGET_CODE
        )
        return GhWriteRejection(code=code, targets=exc.candidates, detail=str(exc))
    if extras:
        return GhWriteRejection(
            code=_MULTI_TARGET_MUTATION_CODE,
            targets=(number, *extras),
            detail=f"request targets several numbered {domain.label} objects",
        )
    return _write_intent([*args, str(number)], message, default_repository)


def classify_gh_request(
    message: str, repository: str | None = None
) -> GhIntent | GhWriteRejection | None:
    """Classify a chat message as an intent, a rejected write, or nothing.

    Returns a :class:`GhIntent` for a recognized read or fully resolved
    write, a :class:`GhWriteRejection` for a mutation request that is not
    exactly one operation on one repo-bound target, or ``None`` when nothing
    was recognized (Tools #6470, #6473).
    """
    if not isinstance(message, str):
        raise PRReferenceContractError(
            "INVALID_INPUT_TYPE",
            f"Expected str for message, got {type(message).__name__}",
        )
    if not message.strip():
        return None

    whole = _whole_mutation_rejection(message)
    if whole is not None:
        return whole

    text = message.strip().lower()
    outcome = _classify_issue_request(text, message, repository)
    if outcome is None:
        outcome = _classify_pull_request(text, message, repository)
    if outcome is None:
        if re.search(r"\bview (a |the )?repo(sitory)?\b", text):
            repo = _extract_repo(message)
            args = ["repo", "view"]
            if repo:
                args.append(repo)
            return GhIntent(args=args)
        if re.search(r"\b(list|show)( all| my)? repos?(itories)?\b", text):
            return GhIntent(args=["repo", "list"])
        if re.search(r"\b(list|show)( all)? (workflow )?runs?\b", text):
            return GhIntent(args=["run", "list"])
    return outcome


def _classify_issue_request(
    text: str, message: str, repository: str | None
) -> GhIntent | GhWriteRejection | None:
    """Resolve the ``issue`` verbs; closes classify from a resolved number."""
    if _ISSUE_CREATE_OP.search(text):
        title = _extract_title(message)
        args = ["issue", "create"]
        if title:
            args += ["--title", title]
        return _write_intent(args, message, repository)

    if _ISSUE_CLOSE_OP.search(text):
        return _resolved_write_intent(
            _ISSUE_TARGET, ["issue", "close"], message, repository
        )

    if re.search(r"\bview (an? )?issue\b", text):
        number = _extract_number(message)
        args = ["issue", "view"]
        if number:
            args.append(number)
        return GhIntent(args=args)

    if re.search(r"\b(list|show)( all| my)? issues?\b", text) or text == "issues":
        args = ["issue", "list"]
        if re.search(r"\bmy\b", text):
            args.append("--me")
        return GhIntent(args=args)
    return None


def _classify_pull_request(
    text: str, message: str, repository: str | None
) -> GhIntent | GhWriteRejection | None:
    """Resolve the ``pr`` verbs; merges classify from a resolved number."""
    if _PR_MERGE_OP.search(text):
        return _resolved_write_intent(_PR_TARGET, ["pr", "merge"], message, repository)

    if _PR_CREATE_OP.search(text):
        title = _extract_title(message)
        args = ["pr", "create"]
        if title:
            args += ["--title", title]
        return _write_intent(args, message, repository)

    if re.search(r"\bview (a |the )?pr\b", text) or re.search(
        r"\bview pull request\b", text
    ):
        number = _resolve_optional_pr_number(message)
        args = ["pr", "view"]
        if number:
            args.append(number)
        return GhIntent(args=args)

    if re.search(r"\b(list|show)( all| my)? prs?\b", text) or re.search(
        r"\b(list|show)( all| my)? pull requests?\b", text
    ):
        args = ["pr", "list"]
        if re.search(r"\bmy\b", text):
            args += ["--author", "@me"]
        return GhIntent(args=args)
    return None


def detect_gh_intent(message: str, repository: str | None = None) -> GhIntent | None:
    """Map a chat-style message to a ``gh`` argument list.

    Returns ``None`` when no intent can be confidently recognized so the
    caller can surface a help message rather than running a wrong command.
    A rejected numbered write (unresolved or multi-target) also yields
    ``None``; :func:`classify_gh_request` tells that apart from a message
    that was never a write (Tools #6470).
    """
    outcome = classify_gh_request(message, repository)
    return outcome if isinstance(outcome, GhIntent) else None


_UNCONFIRMED_EXIT_CODE = 3
_UNSCOPED_REPOSITORY_EXIT_CODE = 4
_REJECTED_WRITE_EXIT_CODE = 5


def _require_confirmed_flag(confirmed: bool) -> None:
    """Reject a non-bool confirmation flag at the provider boundary."""
    if not isinstance(confirmed, bool):
        raise TypeError("confirmed must be a bool")


def _unconfirmed_message(intent: GhIntent) -> str:
    """Tell the caller which write was refused and how to approve it."""
    command = " ".join(intent.args)
    return (
        f"Confirmation required before `gh {command}` runs. "
        "Retry with confirmed=True only after approval."
    )


def _unscoped_message(intent: GhIntent) -> str:
    """Tell the caller that the write names no repository.

    ``gh`` silently targets the repository of the checkout the process
    inherited, so an unanswered scope must never reach the binary.
    """
    command = " ".join(intent.args)
    return (
        f"Refusing `gh {command}`: no repository was named, and gh would "
        "write to whichever checkout this process inherited. Name the target "
        "as OWNER/NAME in the request, or configure the provider's repository."
    )


def _refusal(intent: GhIntent, confirmed: bool) -> tuple[int, str] | None:
    """Return ``(exit_code, reason)`` when *intent* may not reach ``gh``.

    Single source of truth for both :meth:`GitHubCliProvider.send` and
    :meth:`GitHubCliProvider.stream`, so the two paths can never diverge on
    which writes are allowed.
    """
    if intent.requires_confirmation and not confirmed:
        return _UNCONFIRMED_EXIT_CODE, _unconfirmed_message(intent)
    if intent.requires_repository and intent.repository is None:
        return _UNSCOPED_REPOSITORY_EXIT_CODE, _unscoped_message(intent)
    return None


def _rejection_message(rejection: GhWriteRejection) -> str:
    """Report a rejected write, naming every target the request saw."""
    if rejection.code == _CONFLICTING_OPERATIONS_CODE:
        return (
            "Refusing the gh mutation: the request names more than one "
            f"mutation ({', '.join(rejection.operations)}). Send exactly one "
            "operation per request so nothing runs that was not asked for."
        )
    if rejection.code == _AMBIGUOUS_REPOSITORY_CODE:
        return (
            "Refusing the gh mutation: the request names several repositories "
            f"({', '.join(rejection.repositories)}). Name exactly one "
            "OWNER/NAME scope per write."
        )
    if rejection.code == _MULTI_TARGET_MUTATION_CODE:
        targets = ", ".join(f"#{number}" for number in rejection.targets)
        return (
            f"Refusing the gh mutation: the request targets several numbered "
            f"objects ({targets}). Name exactly one issue or pull request per "
            "write so the wrong object cannot be modified."
        )
    return (
        "Refusing the gh mutation: its numbered target did not resolve to "
        f"exactly one object ({rejection.code}: {rejection.detail}). Not "
        "running a numberless or narrowed write."
    )


SUPPORTED_INTENTS_HELP = (
    "I can run gh commands. Supported intents:\n"
    "  - list issues / list my issues / view issue #N\n"
    '  - create issue titled "..." / close issue #N\n'
    '  - list PRs / view PR #N / create PR titled "..." / merge PR #N\n'
    "  - list repos / view repo OWNER/NAME\n"
    "  - list runs\n"
    "Writes must name their repository as OWNER/NAME (for example "
    '"merge PR #42 in D-sorganization/Tools") so they cannot land on an '
    "inherited checkout.\n"
)


# ---------------------------------------------------------------------------
# Result + Provider
# ---------------------------------------------------------------------------


@dataclass
class GitHubCliResult:
    """Captured output of a single ``gh`` invocation.

    Attributes:
        stdout: Captured standard output.
        stderr: Captured standard error.
        exit_code: ``gh`` exit status (``0`` on success).
        args: The arguments passed to ``gh`` (no leading ``gh``).
    """

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    args: list[str] = field(default_factory=list)


class GitHubCliProvider(BaseAgentAdapter):
    """Wrap ``gh`` as a chat-level CLI agent provider.

    Attributes:
        timeout: Per-invocation timeout [s].
        repository: Default ``owner/repo`` scope for writes whose request does
            not name one. Left unset, such writes are refused.
    """

    _STATIC_MODELS: tuple[str, ...] = ("gh",)

    def __init__(
        self, timeout: float | None = None, repository: str | None = None
    ) -> None:
        """Initialize provider.

        Args:
            timeout: Per-invocation timeout [s]. Defaults to 120.
            repository: Default ``owner/repo`` scope for writes.

        Raises:
            ValueError: If *repository* is neither ``None`` nor a valid
                ``owner/repo`` scope.
        """
        if repository is not None and not _is_repo_scope(repository):
            raise ValueError(
                f"repository must be an 'owner/repo' scope, got {repository!r}"
            )
        self._timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._repository = repository
        self._active_proc: subprocess.Popen[str] | None = None
        logger.info("Initialized GitHubCliProvider (timeout=%.1fs)", self._timeout)

    # ------------------------------------------------------------------
    # Availability / auth
    # ------------------------------------------------------------------

    def _gh_path(self) -> str | None:
        """Return resolved ``gh`` path or ``None`` if missing on PATH."""
        return shutil.which(GH_EXECUTABLE)

    def _run_auth_status(self) -> subprocess.CompletedProcess[str]:
        """Run ``gh auth status`` (captured, never raises on non-zero)."""
        return subprocess.run(  # noqa: S603 - args are constants
            [GH_EXECUTABLE, "auth", "status"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self._timeout,
            check=False,
        )

    def is_available(self) -> bool:
        """Return ``True`` when ``gh`` is on PATH and authenticated.

        Probes ``gh auth status`` and considers the provider available iff
        the exit code is 0.
        """
        if self._gh_path() is None:
            return False
        try:
            result = self._run_auth_status()
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("gh auth status raised: %s", exc)
            return False
        return result.returncode == 0

    def validate_connection(self) -> tuple[bool, str]:
        """Test ``gh`` availability and authentication state.

        Returns:
            Tuple of (success, diagnostic_message). On failure the
            message includes the recommended ``gh auth login`` hint.
        """
        if self._gh_path() is None:
            return False, (
                "gh CLI not found on PATH. Install from https://cli.github.com/ "
                "to use the GitHub CLI provider."
            )
        try:
            result = self._run_auth_status()
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"gh auth status failed: {exc}"
        if result.returncode == 0:
            # ``gh auth status`` prints diagnostics to stderr on some
            # platforms even on success; surface whichever stream has text.
            diag = (result.stdout or result.stderr or "Authenticated").strip()
            return True, diag
        msg = (result.stderr or result.stdout or "Not authenticated").strip()
        if "auth login" not in msg.lower():
            msg += "\nHint: run `gh auth login` to authenticate."
        return False, msg

    # ------------------------------------------------------------------
    # Core send / stream (chat-level)
    # ------------------------------------------------------------------

    @precondition(
        lambda self, message: bool(message and message.strip()),
        "message must not be empty or blank",
    )
    def send(self, message: str, *, confirmed: bool = False) -> GitHubCliResult:
        """Translate a chat message into a single ``gh`` invocation.

        Precondition: :meth:`is_available` must be ``True``. A write whose
        intent sets ``requires_confirmation`` runs only when ``confirmed``
        is ``True``; a write whose intent sets ``requires_repository`` runs
        only when a repository was resolved. Either refusal starts no
        process. A rejected write (unresolved or multi-target numbered
        mutation, Tools #6470) starts no process and names every target.

        Args:
            message: Natural-language user message.
            confirmed: Caller has approval for a confirmation-required write.

        Returns:
            :class:`GitHubCliResult` capturing stdout/stderr/exit_code. If
            no intent is recognized, exit_code is non-zero and stderr
            contains the supported-intent help text.
        """
        _require_confirmed_flag(confirmed)
        if not self.is_available():
            raise RuntimeError(
                "GitHubCliProvider not available — gh missing or not authenticated."
            )

        outcome = classify_gh_request(message, repository=self._repository)
        if outcome is None:
            return GitHubCliResult(
                stdout="",
                stderr=SUPPORTED_INTENTS_HELP,
                exit_code=2,
                args=[],
            )
        if isinstance(outcome, GhWriteRejection):
            return GitHubCliResult(
                stdout="",
                stderr=_rejection_message(outcome),
                exit_code=_REJECTED_WRITE_EXIT_CODE,
                args=[],
            )
        refusal = _refusal(outcome, confirmed)
        if refusal is not None:
            exit_code, reason = refusal
            return GitHubCliResult(
                stdout="", stderr=reason, exit_code=exit_code, args=[]
            )
        return self._invoke(outcome)

    def _invoke(self, intent: GhIntent) -> GitHubCliResult:
        """Run one intent that is already allowed to touch ``gh``."""
        args = [GH_EXECUTABLE, *intent.args]
        try:
            cp = subprocess.run(  # noqa: S603 - args constructed from validated intent
                args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.error("gh invocation failed: %s", exc)
            return GitHubCliResult(
                stdout="",
                stderr=f"gh invocation failed: {exc}",
                exit_code=1,
                args=intent.args,
            )
        return GitHubCliResult(
            stdout=cp.stdout or "",
            stderr=cp.stderr or "",
            exit_code=cp.returncode,
            args=intent.args,
        )

    def stream(self, message: str, *, confirmed: bool = False) -> Iterator[AgentChunk]:
        """Stream ``gh`` stdout lines as :class:`AgentChunk` instances.

        Always emits a final chunk with ``is_final=True``. If no intent is
        recognized the help text is yielded as a single final chunk. A write
        whose intent sets ``requires_confirmation`` yields that refusal and
        starts no process unless ``confirmed`` is ``True``; a write whose
        intent sets ``requires_repository`` yields the missing-repository
        refusal and starts no process. A rejected write yields exactly the
        text :meth:`send` reports, so both paths record the same outcome
        (Tools #6470).

        Args:
            message: Natural-language user message.
            confirmed: Caller has approval for a confirmation-required write.

        Yields:
            :class:`AgentChunk` per stdout line (final chunk closes
            the stream).
        """
        _require_confirmed_flag(confirmed)
        if not self.is_available():
            yield AgentChunk(
                content=(
                    "GitHubCliProvider not available — install gh and run "
                    "`gh auth login`."
                ),
                is_final=True,
                index=0,
            )
            return

        outcome = classify_gh_request(message, repository=self._repository)
        if outcome is None:
            yield AgentChunk(
                content=SUPPORTED_INTENTS_HELP,
                is_final=True,
                index=0,
            )
            return
        if isinstance(outcome, GhWriteRejection):
            yield AgentChunk(
                content=_rejection_message(outcome),
                is_final=True,
                index=0,
            )
            return
        refusal = _refusal(outcome, confirmed)
        if refusal is not None:
            yield AgentChunk(
                content=refusal[1],
                is_final=True,
                index=0,
            )
            return

        args = [GH_EXECUTABLE, *outcome.args]
        index = 0
        try:
            proc = subprocess.Popen(  # noqa: S603
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            yield AgentChunk(
                content=f"Failed to spawn gh: {exc}",
                is_final=True,
                index=index,
            )
            return

        self._active_proc = proc
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    yield AgentChunk(content=line, is_final=False, index=index)
                    index += 1
            proc.wait()
        finally:
            self._active_proc = None

        yield AgentChunk(content="", is_final=True, index=index)

    def cancel(self) -> None:
        """Terminate any in-flight ``gh`` process. Idempotent.

        Safe to call when no process is running.
        """
        proc = self._active_proc
        if proc is None:
            return
        try:
            proc.terminate()
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("cancel: terminate raised %s", exc)
        finally:
            self._active_proc = None

    # ------------------------------------------------------------------
    # BaseAgentAdapter surface
    # ------------------------------------------------------------------

    @precondition(
        lambda self, message, context, tools: bool(message and message.strip()),
        "message must not be empty or blank",
    )
    def send_message(
        self,
        message: str,
        context: ConversationContext,
        tools: list[ToolDeclaration],
    ) -> AgentResponse:
        """Synchronous send returning an :class:`AgentResponse`.

        The ``tools`` argument is accepted for protocol compliance but is
        unused: ``gh`` itself defines the tool surface.
        """
        del tools, context  # parameters unused; see docstring
        result = self.send(message)
        content_parts: list[str] = []
        if result.args:
            cmd = [GH_EXECUTABLE, *result.args]
            content_parts.append("$ " + " ".join(shlex.quote(a) for a in cmd))
        if result.stdout:
            content_parts.append(result.stdout.rstrip())
        if result.stderr:
            content_parts.append(result.stderr.rstrip())
        content = "\n".join(p for p in content_parts if p)
        finish = "stop" if result.exit_code == 0 else "error"
        return AgentResponse(
            content=content,
            finish_reason=finish,
            metadata={"exit_code": result.exit_code, "args": result.args},
        )

    def stream_response(
        self,
        message: str,
        context: ConversationContext,
        tools: list[ToolDeclaration],
    ) -> Iterator[AgentChunk]:
        """Stream ``gh`` output as :class:`AgentChunk` instances.

        Mirrors :meth:`stream`; ``context`` and ``tools`` are unused.
        """
        del tools, context
        yield from self.stream(message)

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return provider capabilities."""
        return ProviderCapabilities(
            supported=frozenset({ProviderCapability.STREAMING}),
            max_tokens=0,  # not token-based
            model_name=GH_EXECUTABLE,
            provider_name="github-cli",
        )

    def list_models(self) -> list[str]:
        """``gh`` exposes a single virtual "model"."""
        return list(self._STATIC_MODELS)

    def thinking_capabilities(self) -> Any:
        """``gh`` does not reason — expose only the ``none`` level."""
        from shared.python.chat_contracts.models import make_none_only_capabilities

        return make_none_only_capabilities(provider="github-cli")

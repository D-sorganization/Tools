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
        - A mutation request is read exactly once, into a
          :class:`GhMutationContract` covering operation, repository and
          target. The payload is segregated before any flag is read, the
          mutation window must be fully consumed, and text the contract
          cannot read yields a typed :class:`GhWriteRejection` instead of a
          guess, so no two paths can classify one command differently
          (Tools #6473).
        - A confirmation is bound to that whole tuple: a
          :class:`GhApproval` for one (operation, repository, target) never
          authorizes another, so editing the target invalidates it
          (Tools #6473).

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
TITLE_FLAG = "--title"
_ME_FLAGS: tuple[str, ...] = ("--me",)
_AUTHOR_FLAGS: tuple[str, ...] = ("--author", "@me")


# ---------------------------------------------------------------------------
# Intent detection (Phase 1 — regex)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GhApproval:
    """The whole tuple a write approval is bound to (Tools #6473).

    An approval is not a bare "yes": it names the operation, the repository
    and the numbered target that were approved. Re-presenting it against a
    request that resolved to any other tuple is a refusal, so editing the
    target of an approved command cannot reuse the approval.

    Attributes:
        operation: The mutation name, e.g. ``"pr merge"``.
        repository: The resolved ``owner/repo`` scope, or ``None``.
        target: The resolved numbered object, or ``None`` for a create.
    """

    operation: str
    repository: str | None
    target: int | None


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
        approval: For a write, the :class:`GhApproval` tuple the confirmation
            is bound to; ``None`` for a read.

    Invariant:
        ``repository is not None`` implies :data:`REPOSITORY_FLAG` appears in
        :attr:`args` — the two are always built together by
        :func:`_intent_from_contract`.
    """

    args: list[str] = field(default_factory=list)
    requires_confirmation: bool = False
    requires_repository: bool = False
    repository: str | None = None
    approval: GhApproval | None = None


@dataclass(frozen=True)
class GhWriteRejection:
    """A mutation request refused before it ever became a write.

    :func:`parse_gh_mutation` produces this when a request does not resolve
    to exactly one operation, one repository scope and one target:
    classification must come from a resolved command, and narrowing a
    multi-object write (or guessing at text the contract cannot read) is how
    the wrong object gets modified (Tools #6470, #6473).

    Attributes:
        code: ``"MULTI_TARGET_MUTATION"``, ``"UNRESOLVED_MUTATION_TARGET"``,
            ``"CONFLICTING_OPERATIONS"``, ``"AMBIGUOUS_REPOSITORY_SCOPE"`` or
            ``"UNRECOGNISED_MUTATION_SYNTAX"``.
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
_UNRECOGNISED_SYNTAX_CODE = "UNRECOGNISED_MUTATION_SYNTAX"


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
_ISSUE_CREATE_OP = re.compile(r"\bcreate (an? )?issue\b", re.IGNORECASE)
_ISSUE_CLOSE_OP = re.compile(r"\b(close|closing) (an? )?issue\b", re.IGNORECASE)
_PR_MERGE_OP = re.compile(
    r"\bmerge (a |the )?pr\b|\bmerge pull request\b", re.IGNORECASE
)
_PR_CREATE_OP = re.compile(r"\bcreate (a )?pr\b|\bcreate pull request\b", re.IGNORECASE)
_ISSUE_VIEW_OP = re.compile(r"\bview (an? )?issue\b", re.IGNORECASE)
_ISSUE_LIST_OP = re.compile(r"\b(list|show)( all| my)? issues?\b", re.IGNORECASE)
_PR_VIEW_OP = re.compile(r"\bview (a |the )?pr\b|\bview pull request\b", re.IGNORECASE)
_PR_LIST_OP = re.compile(
    r"\b(list|show)( all| my)? prs?\b|\b(list|show)( all| my)? pull requests?\b",
    re.IGNORECASE,
)
_REPO_VIEW_OP = re.compile(r"\bview (a |the )?repo(sitory)?\b", re.IGNORECASE)
_REPO_LIST_OP = re.compile(
    r"\b(list|show)( all| my)? repos?(itories)?\b", re.IGNORECASE
)
_RUN_LIST_OP = re.compile(r"\b(list|show)( all)? (workflow )?runs?\b", re.IGNORECASE)
_OWN_FILTER = re.compile(r"\bmy\b", re.IGNORECASE)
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


@dataclass(frozen=True)
class _CommandText:
    """A request segregated once into instruction and payload.

    Every flag (verb, repository, numbered target) is read from
    :attr:`instruction`, never from the whole request: quoted text is payload
    the user wants recorded, and reading it a second time for flags is what
    let one command mean two things (Tools #6473).
    """

    instruction: str
    payload: str | None


def _segregate_request(message: str) -> _CommandText | None:
    """Validate *message* and split it into instruction and payload once.

    Returns:
        ``None`` when the request carries no text at all.

    Raises:
        PRReferenceContractError: ``INVALID_INPUT_TYPE`` for a non-string, or
            ``INVALID_INPUT_LENGTH`` past :data:`MAX_PR_COMMAND_LENGTH`.
    """
    if not isinstance(message, str):
        raise PRReferenceContractError(
            "INVALID_INPUT_TYPE",
            f"Expected str for message, got {type(message).__name__}",
        )
    if len(message) > MAX_PR_COMMAND_LENGTH:
        raise PRReferenceContractError(
            "INVALID_INPUT_LENGTH",
            f"command_text exceeds {MAX_PR_COMMAND_LENGTH} characters",
        )
    if not message.strip():
        return None
    quoted = _TITLE_QUOTED.search(message)
    return _CommandText(
        instruction=_TITLE_QUOTED.sub(" ", message),
        payload=quoted.group(1) if quoted else None,
    )


def _scope_matches(instruction: str) -> tuple[re.Match[str], ...]:
    """Return every usable ``owner/repo`` match in the instruction."""
    return tuple(
        match
        for match in _REPO_REF.finditer(instruction)
        if not _continues_path(instruction, match) and _is_repo_scope(match.group(1))
    )


def _repo_scopes(instruction: str) -> tuple[str, ...]:
    """Return every distinct ``owner/repo`` scope the instruction names, in order.

    GitHub scopes are case-insensitive, so a repeat that differs only in case
    is one scope, not an ambiguity (Tools #6473).
    """
    scopes: list[str] = []
    seen: set[str] = set()
    for match in _scope_matches(instruction):
        candidate = match.group(1)
        if candidate.casefold() in seen:
            continue
        seen.add(candidate.casefold())
        scopes.append(candidate)
    return tuple(scopes)


@dataclass(frozen=True)
class _NumberedTargetDomain:
    """How one numbered-object class (issue or PR) is resolved from a request."""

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


@dataclass(frozen=True)
class _MutationVerb:
    """One mutation verb, the command it names, and its target domain.

    One table serves the whole-request parse and the write builder, so an
    operation cannot be recognised by one scan and dispatched by another
    (Tools #6473).
    """

    name: str
    pattern: re.Pattern[str]
    args: tuple[str, ...]
    domain: _NumberedTargetDomain | None
    takes_title: bool = False


_MUTATION_VERBS: tuple[_MutationVerb, ...] = (
    _MutationVerb(
        "issue create", _ISSUE_CREATE_OP, ("issue", "create"), None, takes_title=True
    ),
    _MutationVerb("issue close", _ISSUE_CLOSE_OP, ("issue", "close"), _ISSUE_TARGET),
    _MutationVerb("pr create", _PR_CREATE_OP, ("pr", "create"), None, takes_title=True),
    _MutationVerb("pr merge", _PR_MERGE_OP, ("pr", "merge"), _PR_TARGET),
)

# Words that hold a mutation together without carrying a flag of their own.
# Text that is not a verb, a target, a scope, a mention or one of these is
# unreadable syntax, never something to guess at (Tools #6473).
_MUTATION_PARTICLES = frozenset(
    {
        "a",
        "an",
        "also",
        "and",
        "as",
        "at",
        "but",
        "by",
        "called",
        "for",
        "from",
        "in",
        "into",
        "it",
        "my",
        "named",
        "of",
        "on",
        "or",
        "our",
        "please",
        "that",
        "the",
        "then",
        "this",
        "title",
        "titled",
        "to",
        "using",
        "via",
        "with",
    }
)


def _mutation_matches(instruction: str) -> tuple[tuple[_MutationVerb, int, int], ...]:
    """Return every mutation verb the instruction names, in message order.

    Quoted payload is already segregated, so ``create issue titled 'close
    issue #9'`` yields one operation, not two (Tools #6473).
    """
    found: list[tuple[int, tuple[_MutationVerb, int, int]]] = []
    for verb in _MUTATION_VERBS:
        match = verb.pattern.search(instruction)
        if match is not None:
            found.append((match.start(), (verb, match.start(), match.end())))
    return tuple(entry for _, entry in sorted(found))


class _MutationTargetError(Exception):
    """Raised internally when a mutation target is not exactly one object.

    Attributes:
        code: The rejection code the caller must surface.
        detail: Human-readable cause.
        targets: Every numbered object the request referenced.
    """

    def __init__(self, code: str, detail: str, targets: tuple[int, ...] = ()) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.targets = targets


def _trailing_targets(
    text: str, domain: _NumberedTargetDomain, start: int, number: int
) -> tuple[int, ...]:
    """Return numbered objects referenced after the resolved target.

    A trailing ``#N`` is a second target; an earlier ``#ref`` is a FC-020
    mention, never a target (Tools #6470).
    """
    extras: list[int] = []
    for ref in _HASH_REF_NUMBER.finditer(text, start):
        value = _parse_bounded_token(
            ref.group(1),
            label=domain.label,
            maximum=domain.maximum,
            out_of_range_code=domain.out_of_range_code,
        )
        if value != number and value not in extras:
            extras.append(value)
    return tuple(extras)


def _resolve_contract_target(
    text: str, domain: _NumberedTargetDomain
) -> tuple[int, re.Match[str], tuple[int, ...]]:
    """Resolve the mutation number, the match that bound it, and extra targets.

    The value comes from the same keyword-bound resolver as the rest of the
    contract and the match is located with the same precedence (keyword-bound
    first, bare ``#ref`` second), so the number and its span cannot disagree
    about what the request targeted. A numbered object named after that match
    is a second target; an earlier ``#ref`` is a FC-020 mention, never a
    target (Tools #6470, #6473).
    """
    try:
        number = domain.resolve(text)
    except PRReferenceContractError as exc:
        raise _MutationTargetError(
            _MULTI_TARGET_MUTATION_CODE
            if exc.code in _AMBIGUOUS_CODES
            else _UNRESOLVED_TARGET_CODE,
            str(exc),
            exc.candidates,
        ) from exc
    try:
        match = domain.keyword_pattern.search(text) or _HASH_REF_NUMBER.search(text)
        if match is None:
            raise _MutationTargetError(
                _UNRESOLVED_TARGET_CODE,
                f"no {domain.label} reference could be located in the request",
            )
        return number, match, _trailing_targets(text, domain, match.end(), number)
    except PRReferenceContractError as exc:
        raise _MutationTargetError(
            _UNRESOLVED_TARGET_CODE, str(exc), exc.candidates
        ) from exc


def _blank(window: list[str], start: int, end: int) -> None:
    """Blank ``window[start:end]`` in place, keeping every other offset fixed."""
    for index in range(max(start, 0), min(end, len(window))):
        window[index] = " "


def _window_residue(
    window: list[str], target_span: re.Match[str] | None, verb_end: int
) -> tuple[str, ...]:
    """Return text in the mutation window that the contract did not consume.

    The window after the verb must be accounted for entirely by the target,
    the repository scopes, numbered mentions and structural particles. What
    is left over is syntax this contract does not define, and a destructive
    ``gh`` write must not be built on top of a guess (Tools #6473).
    """
    if target_span is not None:
        _blank(window, target_span.start() - verb_end, target_span.end() - verb_end)
    consumed = (
        [ref.span() for ref in _HASH_REF_NUMBER.finditer("".join(window))],
        [match.span() for match in _scope_matches("".join(window))],
    )
    for spans in consumed:
        for start, end in spans:
            _blank(window, start, end)
    return tuple(
        token
        for token in re.split(r"[^A-Za-z0-9_./+-]+", "".join(window))
        if token and token.casefold() not in _MUTATION_PARTICLES
    )


@dataclass(frozen=True)
class GhMutationContract:
    """The one typed reading of a mutation request.

    A request is either fully described by these fields or refused; there is
    no second path that may read the same text differently (Tools #6473).

    Attributes:
        operation: Registry name of the single mutation, e.g. ``"pr merge"``.
        repository: The resolved ``owner/repo`` scope, or ``None``.
        target: The resolved numbered object, or ``None`` for a create.
        title: The segregated quoted payload, or ``None``.
        approval: The tuple a confirmation for this contract must match.
    """

    operation: str
    repository: str | None
    target: int | None
    title: str | None
    approval: GhApproval


def _mutation_rejection(
    matches: tuple[tuple[_MutationVerb, int, int], ...], scopes: tuple[str, ...]
) -> GhWriteRejection | None:
    """Refuse a request that is not one operation on one repository scope."""
    if len(matches) > 1:
        operations = tuple(verb.name for verb, _, _ in matches)
        return GhWriteRejection(
            code=_CONFLICTING_OPERATIONS_CODE,
            operations=operations,
            detail=f"request carries several mutations ({', '.join(operations)})",
        )
    if len(scopes) > 1:
        return GhWriteRejection(
            code=_AMBIGUOUS_REPOSITORY_CODE,
            repositories=scopes,
            detail=f"request names several repositories ({', '.join(scopes)})",
        )
    return None


def _contract_or_refusal(
    request: _CommandText,
    verb: _MutationVerb,
    verb_end: int,
    repository: str | None,
) -> GhMutationContract | GhWriteRejection:
    """Resolve target and residue into the contract, or refuse it."""
    target: int | None = None
    target_span: re.Match[str] | None = None
    if verb.domain is not None:
        target, target_span, extras = _resolve_contract_target(
            request.instruction, verb.domain
        )
        if extras:
            return GhWriteRejection(
                code=_MULTI_TARGET_MUTATION_CODE,
                targets=(target, *extras),
                detail=(
                    f"request targets several numbered {verb.domain.label} objects"
                ),
            )
    window = list(request.instruction[verb_end:])
    residue = _window_residue(window, target_span, verb_end)
    if residue:
        return GhWriteRejection(
            code=_UNRECOGNISED_SYNTAX_CODE,
            detail=(
                "request carries text the contract cannot read: " + " ".join(residue)
            ),
        )
    return GhMutationContract(
        operation=verb.name,
        repository=repository,
        target=target,
        title=request.payload,
        approval=GhApproval(verb.name, repository, target),
    )


def parse_gh_mutation(
    message: str, default_repository: str | None = None
) -> GhMutationContract | GhWriteRejection | None:
    """Read *message* exactly once into the typed mutation contract.

    The payload is segregated before any flag is read, one verb registry
    supplies operation, arguments and target domain, and the mutation window
    must be fully consumed. Anything else is a :class:`GhWriteRejection` —
    never a guess (Tools #6473).

    Args:
        message: The whole chat request.
        default_repository: Scope used only when the request names none.

    Returns:
        The contract, a refusal, or ``None`` when the request names no
        mutation at all.

    Raises:
        PRReferenceContractError: ``INVALID_INPUT_TYPE`` or
            ``INVALID_INPUT_LENGTH`` for a request outside the contract.
    """
    request = _segregate_request(message)
    if request is None:
        return None
    matches = _mutation_matches(request.instruction)
    if not matches:
        return None
    scopes = _repo_scopes(request.instruction)
    rejection = _mutation_rejection(matches, scopes)
    if rejection is not None:
        return rejection
    verb, _, verb_end = matches[0]
    named_scope = scopes[0] if scopes else None
    try:
        return _contract_or_refusal(
            request, verb, verb_end, named_scope or default_repository
        )
    except _MutationTargetError as exc:
        return GhWriteRejection(code=exc.code, targets=exc.targets, detail=exc.detail)


def _verb_for(operation: str) -> _MutationVerb:
    """Return the registry entry named *operation*."""
    for verb in _MUTATION_VERBS:
        if verb.name == operation:
            return verb
    raise PRReferenceContractError(
        "UNKNOWN_MUTATION_OPERATION", f"no verb is named {operation!r}"
    )


def _intent_from_contract(contract: GhMutationContract) -> GhIntent:
    """Build the write command from the contract alone, never from the text.

    Because the arguments are reassembled from the resolved tuple, the intent
    a caller confirms and the intent that would run are the same object, and
    the approval travels with it (Tools #6473).
    """
    verb = _verb_for(contract.operation)
    args = list(verb.args)
    if contract.target is not None:
        args.append(str(contract.target))
    if contract.title and verb.takes_title:
        args += [TITLE_FLAG, contract.title]
    command = (
        [*args, REPOSITORY_FLAG, contract.repository]
        if contract.repository
        else list(args)
    )
    return GhIntent(
        args=command,
        requires_confirmation=True,
        requires_repository=True,
        repository=contract.repository,
        approval=contract.approval,
    )


def _view_number(text: str, domain: _NumberedTargetDomain) -> str | None:
    """Return the keyword-bound number for a read, or ``None`` if unusable.

    A read needs no target, so an unresolved or ambiguous number is dropped
    rather than refused (Tools #6470).
    """
    try:
        return str(domain.resolve(text))
    except PRReferenceContractError:
        return None


def _classify_read_request(request: _CommandText) -> GhIntent | None:
    """Resolve the non-mutating verbs from the one segregated instruction."""
    text = request.instruction
    if _ISSUE_VIEW_OP.search(text):
        number = _view_number(text, _ISSUE_TARGET)
        return GhIntent(args=["issue", "view", *([number] if number else [])])
    if _PR_VIEW_OP.search(text):
        number = _view_number(text, _PR_TARGET)
        return GhIntent(args=["pr", "view", *([number] if number else [])])
    if _ISSUE_LIST_OP.search(text) or text.strip() == "issues":
        mine = _ME_FLAGS if _OWN_FILTER.search(text) else ()
        return GhIntent(args=["issue", "list", *mine])
    if _PR_LIST_OP.search(text):
        mine = _AUTHOR_FLAGS if _OWN_FILTER.search(text) else ()
        return GhIntent(args=["pr", "list", *mine])
    if _REPO_VIEW_OP.search(text):
        scopes = _repo_scopes(text)
        return GhIntent(args=["repo", "view", *([scopes[0]] if scopes else [])])
    if _REPO_LIST_OP.search(text):
        return GhIntent(args=["repo", "list"])
    if _RUN_LIST_OP.search(text):
        return GhIntent(args=["run", "list"])
    return None


def classify_gh_request(
    message: str, repository: str | None = None
) -> GhIntent | GhWriteRejection | None:
    """Classify a chat message as an intent, a rejected write, or nothing.

    One request produces one reading: :func:`parse_gh_mutation` owns the
    mutation contract and the read verbs are matched against the same
    segregated instruction, so no two paths can disagree about the same
    command text (Tools #6470, #6473).

    Returns a :class:`GhIntent` for a recognized read or fully resolved
    write, a :class:`GhWriteRejection` for a mutation request that is not
    exactly one operation on one repo-bound target, or ``None`` when nothing
    was recognized.
    """
    request = _segregate_request(message)
    if request is None:
        return None
    contract = parse_gh_mutation(message, repository)
    if isinstance(contract, GhWriteRejection):
        return contract
    if contract is not None:
        return _intent_from_contract(contract)
    return _classify_read_request(request)


def detect_gh_intent(message: str, repository: str | None = None) -> GhIntent | None:
    """Map a chat-style message to a ``gh`` argument list.

    Returns ``None`` when no intent can be confidently recognized so the
    caller can surface a help message rather than running a wrong command.
    A rejected write (unresolved, multi-target, several mutations or
    unrecognised syntax) also yields ``None``; :func:`classify_gh_request`
    tells that apart from a message that was never a write (Tools #6470).
    """
    outcome = classify_gh_request(message, repository)
    return outcome if isinstance(outcome, GhIntent) else None


_UNCONFIRMED_EXIT_CODE = 3
_UNSCOPED_REPOSITORY_EXIT_CODE = 4
_REJECTED_WRITE_EXIT_CODE = 5
_STALE_APPROVAL_EXIT_CODE = 6


def _require_confirmed_flag(confirmed: bool | GhApproval) -> None:
    """Reject a confirmation that is neither a bool nor a bound approval."""
    if not isinstance(confirmed, (bool, GhApproval)):
        raise TypeError("confirmed must be a bool or a GhApproval")


def _format_approval(approval: GhApproval | None) -> str:
    """Render an approval tuple so a reader can compare it verbatim."""
    if approval is None:
        return "no write"
    target = "-" if approval.target is None else f"#{approval.target}"
    repository = approval.repository or "no repository"
    return f"{approval.operation} {target} in {repository}"


def _unconfirmed_message(intent: GhIntent) -> str:
    """Tell the caller which exact tuple was refused and how to approve it."""
    command = " ".join(intent.args)
    bound = (
        f" for {_format_approval(intent.approval)}"
        if intent.approval is not None
        else ""
    )
    return (
        f"Confirmation required{bound} before `gh {command}` runs. "
        "Retry with confirmed=True (or the matching GhApproval) only after "
        "approval."
    )


def _approval_mismatch_message(intent: GhIntent, approval: GhApproval) -> str:
    """Report that a presented approval was issued for a different command.

    An approval binds operation, repository and target together: editing the
    target of an approved write does not inherit its approval (Tools #6473).
    """
    return (
        f"Refusing the gh write: the approval was issued for "
        f"{_format_approval(approval)} but this request resolves to "
        f"{_format_approval(intent.approval)}. Approve the changed command "
        "again."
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


def _refusal(intent: GhIntent, confirmed: bool | GhApproval) -> tuple[int, str] | None:
    """Return ``(exit_code, reason)`` when *intent* may not reach ``gh``.

    Single source of truth for both :meth:`GitHubCliProvider.send` and
    :meth:`GitHubCliProvider.stream`, so the two paths can never diverge on
    which writes are allowed. A :class:`GhApproval` must match the intent's
    whole tuple; a bare ``True`` approves only the tuple this request just
    resolved, because nothing is recorded that a later request could reuse.
    """
    if not intent.requires_confirmation:
        return None
    if confirmed is False:
        return _UNCONFIRMED_EXIT_CODE, _unconfirmed_message(intent)
    if isinstance(confirmed, GhApproval) and confirmed != intent.approval:
        return _STALE_APPROVAL_EXIT_CODE, _approval_mismatch_message(intent, confirmed)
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
    if rejection.code == _UNRECOGNISED_SYNTAX_CODE:
        return (
            "Refusing the gh mutation: "
            f"{rejection.detail}. The contract reads an operation, one "
            "OWNER/NAME repository and one numbered target only; it will not "
            "guess at the rest."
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
    "A write carries exactly one operation, one OWNER/NAME repository and one "
    "numbered target; anything else in the request is refused instead of "
    "guessed at.\n"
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
    def send(
        self, message: str, *, confirmed: bool | GhApproval = False
    ) -> GitHubCliResult:
        """Translate a chat message into a single ``gh`` invocation.

        Precondition: :meth:`is_available` must be ``True``. The request is
        read once by :func:`parse_gh_mutation`, so the intent confirmed here
        is the intent that would run; a :class:`GhApproval` must name the
        whole tuple (operation, repository, target), so changing the target
        invalidates it. Every refusal — rejected write, missing confirmation,
        missing scope or stale approval — starts no process.

        Args:
            message: Natural-language user message.
            confirmed: ``True`` approves the tuple this request resolved; a
                :class:`GhApproval` approves only the tuple it names.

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

    def stream(
        self, message: str, *, confirmed: bool | GhApproval = False
    ) -> Iterator[AgentChunk]:
        """Stream ``gh`` stdout lines as :class:`AgentChunk` instances.

        Always emits a final chunk with ``is_final=True``. If no intent is
        recognized the help text is yielded as a single final chunk. The
        classification and the refusal rules are the ones :meth:`send` uses,
        so both transports resolve the identical typed intent — or the
        identical rejection — for the same request, and none of the refusal
        paths (rejected write, missing confirmation, missing repository,
        stale approval) starts a process (Tools #6470, #6473).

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

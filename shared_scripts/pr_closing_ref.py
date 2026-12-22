#!/usr/bin/env python3
"""Report-only PR closing-reference lint (RM #2427).

Vendored from ``D-sorganization/Repository_Management`` ``shared_scripts/``
(source commit recorded in ``RM_SOURCE_SHA`` below). Tools is public and
Repository_Management is internal, so GitHub rejects the reusable-workflow
call before any job starts; the logic lives here instead. Re-sync when
upstream rules change.

Input contract: pull-request metadata is read only from the GitHub event
payload file named by ``GITHUB_EVENT_PATH``; nothing contributor-supplied is
read from, or echoed into, the environment or the log. Output contract
(``CONTRACT_VERSION``): one machine-readable ``PR_BODY_LINT=<OUTCOME>`` line
built from fixed codes, plus human ``::warning::`` annotations and job-summary
bullets. Exit codes: 0 = OK or typed SKIP, 1 = WARN (policy findings),
2 = ERROR (the lint could not evaluate the event).

Deviations from upstream: findings are annotations plus a job summary and the
issue-state API lookup is not vendored. Required mode is an owner-gated step.
The feat/fix closes-link rule is reused from ``scripts.pr_closes_link``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from scripts.pr_closes_link import evaluate_closes_link

RM_SOURCE_SHA = "3b5e9f54febbd730bc2a650dc9193d26922ff49f"  # pragma: allowlist secret

CONTRACT_VERSION = 2
STATUS_PREFIX = "PR_BODY_LINT"
CONTRACT_LINE = f"{STATUS_PREFIX}_CONTRACT={CONTRACT_VERSION}"

MAX_ISSUE_NUMBER = 2_147_483_647  # GitHub issue/PR numbers fit signed int32.

# At most 10 digits ([1-9] first) so int() can never hit the interpreter's
# digit limit on contributor-supplied bodies; the range check below applies
# the int32 bound, mirroring scripts.pr_closes_link._has_bounded_ref.
_CLOSING = re.compile(
    r"^[ \t]*(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)[ \t]+"
    r"(?:([\w.-]+/[\w.-]+))?#([1-9]\d{0,9})[ \t\r]*$",
    re.IGNORECASE | re.MULTILINE,
)
_SKIP_LABELS = frozenset({"duplicate", "wontfix", "invalid", "not-planned", "roadmap"})


class Outcome(StrEnum):
    """Fixed outcome codes for the machine-readable status line."""

    OK = "OK"
    SKIP = "SKIP"
    WARN = "WARN"
    ERROR = "ERROR"


EXIT_CODES: Mapping[Outcome, int] = {
    Outcome.OK: 0,
    Outcome.SKIP: 0,  # a typed skip is a successful no-op, never an error
    Outcome.WARN: 1,  # policy findings must not read as success
    Outcome.ERROR: 2,  # a tool error must not read as a skip
}


class FindingCode(StrEnum):
    """Fixed codes carried by a WARN status line."""

    LITERAL_BACKSLASH_N = "literal_backslash_n"
    MULTIPLE_CLOSING_LINES = "multiple_closing_lines"
    SELF_REFERENCE = "self_reference"
    FOREIGN_REPO = "foreign_repo"
    CLOSES_LINK = "closes_link"


class SkipReason(StrEnum):
    """Fixed reasons carried by a SKIP status line."""

    MERGE_GROUP = "merge_group"
    EXEMPT_LABEL = "exempt_label"


class ErrorReason(StrEnum):
    """Fixed reasons carried by an ERROR status line."""

    EVENT_MISSING = "event_missing"
    EVENT_UNREADABLE = "event_unreadable"
    EVENT_ENCODING = "event_encoding"
    EVENT_INVALID = "event_invalid"
    METADATA_INVALID = "metadata_invalid"


class EventError(ValueError):
    """Event payload or metadata problem carrying a fixed reason code."""

    def __init__(self, code: ErrorReason, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Finding:
    """One fixed code plus its human-facing explanation."""

    code: str
    message: str


@dataclass(frozen=True)
class LintReport:
    """The complete outcome of one lint run."""

    outcome: Outcome
    findings: tuple[Finding, ...] = ()

    @property
    def exit_code(self) -> int:
        """Process exit code: 0 for OK/SKIP, 1 for WARN, 2 for ERROR."""
        return EXIT_CODES[self.outcome]

    def status_line(self) -> str:
        """Machine-readable line: fixed codes only, never free text."""
        line = f"{STATUS_PREFIX}={self.outcome.value}"
        codes = list(dict.fromkeys(finding.code for finding in self.findings))
        if self.outcome is Outcome.WARN and codes:
            return f"{line} codes={','.join(codes)}"
        if self.outcome in {Outcome.SKIP, Outcome.ERROR} and codes:
            return f"{line} reason={codes[0]}"
        return line


@dataclass(frozen=True)
class PullRequest:
    """The event-payload fields the lint needs, validated once."""

    repository: str
    number: int
    title: str
    body: str
    labels: tuple[str, ...]
    author: str


def escape_annotation(message: str) -> str:
    """Escape ``message`` so it cannot inject extra workflow commands."""
    return message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def read_event_payload(path: str | None) -> dict[str, Any]:
    """Read the GitHub event JSON file; raise ``EventError`` with a fixed code."""
    if not path:
        raise EventError(ErrorReason.EVENT_MISSING, "GITHUB_EVENT_PATH is not set")
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise EventError(
            ErrorReason.EVENT_ENCODING, "event file is not valid UTF-8"
        ) from exc
    except OSError as exc:
        detail = exc.strerror or exc.__class__.__name__
        raise EventError(
            ErrorReason.EVENT_UNREADABLE, f"cannot read the event file: {detail}"
        ) from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EventError(
            ErrorReason.EVENT_INVALID, "event file is not valid JSON"
        ) from exc
    if not isinstance(payload, dict):
        raise EventError(
            ErrorReason.EVENT_INVALID, "event payload must be a JSON object"
        )
    return payload


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EventError(
            ErrorReason.METADATA_INVALID,
            f"pull_request.{field} must be a non-blank string",
        )
    return value


def _optional_text(value: object, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise EventError(
            ErrorReason.METADATA_INVALID,
            f"pull_request.{field} must be a string or null",
        )
    return value


def _labels(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise EventError(
            ErrorReason.METADATA_INVALID, "pull_request.labels must be a list"
        )
    names: list[str] = []
    for item in value:
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str):
            raise EventError(
                ErrorReason.METADATA_INVALID,
                "pull_request.labels entries must be objects with a string name",
            )
        names.append(name)
    return tuple(names)


def _author(value: object) -> str:
    login = value.get("login") if isinstance(value, dict) else None
    if not isinstance(login, str) or not login:
        raise EventError(
            ErrorReason.METADATA_INVALID, "pull_request.user.login must be a string"
        )
    return login


def pull_request_from_event(payload: Mapping[str, Any]) -> PullRequest:
    """Extract and validate the pull-request metadata from the payload."""
    pull = payload.get("pull_request")
    repository = payload.get("repository")
    if not isinstance(pull, dict) or not isinstance(repository, dict):
        raise EventError(
            ErrorReason.METADATA_INVALID,
            "event payload has no pull_request or repository object",
        )
    repo_name = repository.get("full_name")
    if not isinstance(repo_name, str) or "/" not in repo_name:
        raise EventError(
            ErrorReason.METADATA_INVALID, "repository.full_name must be owner/name"
        )
    number = pull.get("number")
    if (
        isinstance(number, bool)
        or not isinstance(number, int)
        or not 1 <= number <= MAX_ISSUE_NUMBER
    ):
        raise EventError(
            ErrorReason.METADATA_INVALID,
            "pull_request.number must be a positive integer",
        )
    return PullRequest(
        repository=repo_name,
        number=number,
        title=_required_text(pull.get("title"), "title"),
        body=_optional_text(pull.get("body"), "body"),
        labels=_labels(pull.get("labels")),
        author=_author(pull.get("user")),
    )


def parse_closing_references(body: str) -> list[tuple[str | None, int]]:
    """Return bounded ``(owner/repo or None, issue)`` per closing line.

    Out-of-range numbers are not valid GitHub references and are ignored,
    matching ``scripts.pr_closes_link``; the regex caps digits at 10 so
    ``int()`` is always safe on contributor-supplied bodies.
    """
    refs: list[tuple[str | None, int]] = []
    for match in _CLOSING.finditer(body):
        number = int(match.group(2))
        if number <= MAX_ISSUE_NUMBER:
            refs.append((match.group(1), number))
    return refs


def validate_closing_reference(
    body: str,
    *,
    repo: str,
    pr_number: int,
) -> list[Finding]:
    """Return fixed-code findings; an empty list means the body is fine."""
    findings: list[Finding] = []
    if "\\n" in body:
        findings.append(
            Finding(
                FindingCode.LITERAL_BACKSLASH_N,
                "PR body contains a literal \\n; use real newlines",
            )
        )
    refs = parse_closing_references(body)
    if len(refs) > 1:
        findings.append(
            Finding(
                FindingCode.MULTIPLE_CLOSING_LINES,
                f"expected exactly one closing line, found {len(refs)}",
            )
        )
    own_repo = repo.casefold()
    own_owner = own_repo.partition("/")[0]
    for target_repo, number in refs:
        target = target_repo.casefold() if target_repo else own_repo
        if target == own_repo and number == pr_number:
            findings.append(
                Finding(
                    FindingCode.SELF_REFERENCE,
                    "a PR body must not close its own pull request",
                )
            )
        # Org-qualified issues are valid (#6443); only another owner is foreign.
        if target.partition("/")[0] != own_owner:
            findings.append(
                Finding(
                    FindingCode.FOREIGN_REPO,
                    "a closing reference targets another organization",
                )
            )
    return list(dict.fromkeys(findings))


# Annotation and job-summary text must be bounded and stable: contributor
# bytes never reach those channels. The parser's verdict reason is mapped to a
# fixed code through an allowlist, and an unknown reason collapses to "other".
_CLOSES_LINK_CODES: Mapping[str, str] = {
    "Refs-only needs the closes-waiver label for feat/fix PRs.": "refs_only",
    "feat/fix PR body needs Closes #N or the closes-waiver label.": "missing_closes",
}
_CLOSES_LINK_MESSAGES: Mapping[str, str] = {
    "refs_only": (
        "closes-link check failed: Refs-only closing reference for a feat/fix "
        "PR needs the closes-waiver label"
    ),
    "missing_closes": (
        "closes-link check failed: a feat/fix PR body needs Closes #N or the "
        "closes-waiver label"
    ),
    "other": "closes-link check failed: the body does not satisfy the closes-link rule",
}


def _closes_link_message(reason: str) -> str:
    """Return the fixed sentence for the parser's verdict reason."""
    return _CLOSES_LINK_MESSAGES[_CLOSES_LINK_CODES.get(reason, "other")]


def _skip(reason: SkipReason, message: str) -> LintReport:
    return LintReport(Outcome.SKIP, (Finding(reason, message),))


def _error(reason: ErrorReason, message: str) -> LintReport:
    return LintReport(Outcome.ERROR, (Finding(reason, message),))


def lint_payload(payload: Mapping[str, Any]) -> LintReport:
    """Evaluate one event payload; payload problems become typed outcomes."""
    if "merge_group" in payload:
        return _skip(SkipReason.MERGE_GROUP, "merge_group runs are a no-op")
    try:
        pull = pull_request_from_event(payload)
    except EventError as exc:
        return _error(exc.code, str(exc))
    exempt = _SKIP_LABELS & {label.strip().lower() for label in pull.labels}
    if exempt:
        return _skip(SkipReason.EXEMPT_LABEL, "exempt label present; report-only skip")
    try:
        verdict = evaluate_closes_link(
            pull.title, pull.body, list(pull.labels), pull.author
        )
    except (TypeError, ValueError):
        return _error(
            ErrorReason.METADATA_INVALID, "closes-link parser rejected metadata"
        )
    findings: list[Finding] = []
    if not verdict.passed:
        findings.append(
            Finding(FindingCode.CLOSES_LINK, _closes_link_message(verdict.reason))
        )
    findings.extend(
        validate_closing_reference(
            pull.body, repo=pull.repository, pr_number=pull.number
        )
    )
    if findings:
        return LintReport(Outcome.WARN, tuple(findings))
    return LintReport(Outcome.OK)


_ANNOTATION_LEVEL: Mapping[Outcome, str | None] = {
    Outcome.OK: None,
    Outcome.SKIP: "notice",
    Outcome.WARN: "warning",
    Outcome.ERROR: "error",
}


def _write_stdout(line: str) -> None:
    # The check's stdout is its machine-readable channel; the repo policy
    # guard reserves print() for non-production code.
    sys.stdout.write(f"{line}\n")


def _write_summary(message: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"- PR body lint: {message}\n")


def emit(report: LintReport) -> int:
    """Print annotations plus the fixed status line; return the exit code."""
    level = _ANNOTATION_LEVEL[report.outcome]
    if level:
        for finding in report.findings:
            _write_stdout(f"::{level}::{escape_annotation(finding.message)}")
            _write_summary(finding.message)
    _write_stdout(report.status_line())
    return report.exit_code


def main(argv: list[str] | None = None) -> int:
    """CI entry point; the module docstring is the exit-code contract."""
    parser = argparse.ArgumentParser(prog="python -m shared_scripts.pr_closing_ref")
    parser.add_argument(
        "--contract-version",
        action="store_true",
        help="print the fixed output-contract line and exit",
    )
    args = parser.parse_args(argv)
    if args.contract_version:
        _write_stdout(CONTRACT_LINE)
        return 0
    try:
        payload = read_event_payload(os.environ.get("GITHUB_EVENT_PATH"))
    except EventError as exc:
        return emit(_error(exc.code, str(exc)))
    return emit(lint_payload(payload))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

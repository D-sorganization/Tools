#!/usr/bin/env python3
"""Report-only PR closing-reference lint (RM #2427).

Vendored from ``D-sorganization/Repository_Management`` ``shared_scripts/``
(source commit recorded in ``RM_SOURCE_SHA`` below). Tools is public and Repository_Management
is internal, so GitHub rejects the reusable-workflow call before any job
starts; the logic lives here instead. Re-sync when upstream rules change.

Deviations from upstream: findings are ``::warning::`` annotations plus a job
summary, ``main`` always exits 0, and the issue-state API lookup is not
vendored. Required mode is an owner-gated step. PR metadata arrives via
environment variables and is parsed as data, never executed. The feat/fix
closes-link rule is reused from ``scripts.pr_closes_link``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from collections.abc import Mapping

from scripts.pr_closes_link import evaluate_closes_link

RM_SOURCE_SHA = "3b5e9f54febbd730bc2a650dc9193d26922ff49f"  # pragma: allowlist secret

_CLOSING = re.compile(
    r"^[ \t]*(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)[ \t]+"
    r"(?:([\w.-]+/[\w.-]+))?#(\d+)[ \t\r]*$",
    re.IGNORECASE | re.MULTILINE,
)
_SKIP_LABELS = frozenset({"duplicate", "wontfix", "invalid", "not-planned", "roadmap"})
_logger = logging.getLogger(__name__)


def escape_annotation(message: str) -> str:
    """Escape ``message`` so it cannot inject extra workflow commands."""
    return message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _warn(message: str) -> None:
    sys.stdout.write(f"::warning::{escape_annotation(message)}\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(f"- PR body lint: {message}\n")


def parse_closing_references(body: str) -> list[tuple[str | None, int]]:
    """Return ``(owner/repo or None, issue)`` per closing line (``Closes #N``)."""
    return [(m.group(1), int(m.group(2))) for m in _CLOSING.finditer(body)]


def validate_closing_reference(
    body: str,
    *,
    repo: str,
    pr_number: int,
) -> list[str]:
    """Return human-readable findings; an empty list means the body is fine."""
    findings: list[str] = []
    if "\\n" in body:
        findings.append("PR body contains a literal \\n; use real newlines")
    refs = parse_closing_references(body)
    if len(refs) > 1:
        return [*findings, f"expected exactly one closing line, found {len(refs)}"]
    if not refs:
        return findings
    target_repo, number = refs[0]
    if number == pr_number:
        findings.append(f"PR #{pr_number} must not close itself")
    if target_repo and target_repo != repo:
        findings.append(f"closing reference targets {target_repo}, expected {repo}")
    return findings


def _metadata(env: Mapping[str, str]) -> tuple[str, int, str, set[str]]:
    repo = env.get("GITHUB_REPOSITORY", "").strip()
    if "/" not in repo:
        raise ValueError("GITHUB_REPOSITORY must be owner/name")
    body = json.loads(env.get("PR_BODY_JSON") or '""')
    labels = json.loads(env.get("PR_LABELS_JSON") or "[]")
    if not isinstance(body, str) or not isinstance(labels, list):
        raise ValueError("PR_BODY_JSON/PR_LABELS_JSON have invalid types")
    number = int(env.get("PR_NUMBER") or "0")
    return repo, number, body, {str(label).lower() for label in labels}


def main(argv: list[str] | None = None) -> int:
    """CI entry point (``python -m shared_scripts.pr_closing_ref``); always 0."""
    del argv
    env = os.environ
    if env.get("GITHUB_EVENT_NAME") == "merge_group":
        return 0
    try:
        repo, number, body, labels = _metadata(env)
    except (ValueError, TypeError) as exc:
        _warn(f"pr-body-lint skipped, unreadable PR metadata: {exc}")
        return 0
    if labels & _SKIP_LABELS:
        _logger.info("exempt label present: %s", ", ".join(sorted(labels)))
        return 0
    title = env.get("PR_TITLE", "").strip()
    findings: list[str] = []
    if title:
        verdict = evaluate_closes_link(
            title, body, sorted(labels), env.get("PR_AUTHOR")
        )
        if not verdict.passed:
            findings.append(f"closes-link check: {verdict.reason}")
    findings += validate_closing_reference(body, repo=repo, pr_number=number)
    for finding in findings:
        _warn(finding)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

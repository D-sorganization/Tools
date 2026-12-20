"""Report-only closes-link verdict for feat/fix pull requests (Tools #6443).

Single parser reused by the workflow: title/body/labels/author/event in,
verdict out. The verdict is always recomputed from those inputs; callers
cannot supply a precomputed pass. Issue existence is not checked here
(no network in the parser), only GitHub closing-reference syntax.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass

_PREFIX = re.compile(r"^\s*([A-Za-z]+)(?:\([^)]*\))?!?\s*:")
_SEP = r"(?:\s*:\s*|\s+)"
_CLOSING = re.compile(
    r"\b(?:close[sd]?|fix(?:es|ed)?|resolve[sd]?)" + _SEP + r"(?:issue\s+)?"
    r"(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#([1-9]\d*)\b",
    re.IGNORECASE,
)
_MAX_ISSUE_NUMBER = 2_147_483_647  # GitHub issue/PR numbers fit signed int32.
_REFS = re.compile(
    r"\brefs?" + _SEP + r"(?:issue\s+)?"
    r"(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#([1-9]\d*)\b",
    re.IGNORECASE,
)
_GATED = frozenset({"feat", "fix"})
_EXEMPT = frozenset(
    {
        "chore",
        "docs",
        "ci",
        "meta",
        "test",
        "refactor",
        "build",
        "style",
        "perf",
        "revert",
        "release",
    }
)
_BOT_AUTHORS = frozenset({"dependabot[bot]", "renovate[bot]", "dependabot", "renovate"})
_WAIVER_LABEL = "closes-waiver"


@dataclass(frozen=True)
class ClosesLinkVerdict:
    """Outcome of :func:`evaluate_closes_link`."""

    passed: bool
    reason: str


def _require_str(name: str, value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _norm_body(value: object) -> str:
    if value is None:
        return ""
    return _require_str("body", value)


def _norm_labels(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("labels must be a sequence of strings")
    labels = tuple(value)
    if any(isinstance(item, bool) or not isinstance(item, str) for item in labels):
        raise TypeError("labels must be a sequence of strings")
    return labels


def _has_bounded_ref(pattern: re.Pattern[str], text: str) -> bool:
    """True if any match captures an in-range issue number (no huge-int parse)."""
    for match in pattern.finditer(text):
        digits = match.group(1)
        if len(digits) <= 10 and int(digits) <= _MAX_ISSUE_NUMBER:
            return True
    return False


def _prefix(title: str) -> str:
    match = _PREFIX.match(title)
    return match.group(1).lower() if match else ""


def evaluate_closes_link(
    title: str,
    body: str | None = None,
    labels: Sequence[str] | None = None,
    author: str | None = None,
    *,
    event_name: str = "pull_request",
) -> ClosesLinkVerdict:
    """Return the closes-link verdict for one pull request.

    Preconditions: ``title`` is a non-blank string; ``body``/``author`` are
    strings or ``None``; ``labels`` is a sequence of strings or ``None``.
    Violations raise ``TypeError``/``ValueError`` (bool, NaN/inf floats and
    other wrong types included).
    """
    title = _require_str("title", title)
    if not title.strip():
        raise ValueError("title must not be blank")
    text = _norm_body(body)
    label_tuple = _norm_labels(labels)
    author_text = "" if author is None else _require_str("author", author)
    event = _require_str("event_name", event_name)

    if event.strip().lower() == "merge_group":
        return ClosesLinkVerdict(True, "merge_group runs are a no-op.")
    if author_text.strip().lower() in _BOT_AUTHORS:
        return ClosesLinkVerdict(True, "Bot PRs are exempt.")
    prefix = _prefix(title)
    if prefix in _EXEMPT or prefix not in _GATED:
        return ClosesLinkVerdict(True, "Title prefix is exempt or not gated.")
    if _has_bounded_ref(_CLOSING, text):
        return ClosesLinkVerdict(True, "Body has a closing issue reference.")
    if _WAIVER_LABEL in {label.strip().lower() for label in label_tuple}:
        return ClosesLinkVerdict(True, "closes-waiver label present.")
    if _has_bounded_ref(_REFS, text):
        return ClosesLinkVerdict(
            False, "Refs-only needs the closes-waiver label for feat/fix PRs."
        )
    return ClosesLinkVerdict(
        False, "feat/fix PR body needs Closes #N or the closes-waiver label."
    )


def _env_json(name: str) -> object:
    raw = os.environ.get(name, "")
    if not raw.strip():
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is malformed JSON") from exc


def main() -> int:
    """Evaluate env-supplied PR metadata; report-only (fail verdict exits 0)."""
    try:
        verdict = evaluate_closes_link(
            _require_str("PR_TITLE", os.environ.get("PR_TITLE", "")),
            _norm_body(_env_json("PR_BODY_JSON")),
            _norm_labels(_env_json("PR_LABELS_JSON")),
            os.environ.get("PR_AUTHOR", ""),
            event_name=os.environ.get("EVENT_NAME", "pull_request"),
        )
    except (TypeError, ValueError) as exc:
        print(f"::warning::{exc}")
        return 2
    if verdict.passed:
        print(f"PASS: {verdict.reason}")
    else:
        print(f"REPORT: {verdict.reason}")
        print(f"::warning::{verdict.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

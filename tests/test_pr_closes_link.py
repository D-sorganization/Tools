"""Tests for the closes-link parser (Tools #6443, report-only rollout)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts.pr_closes_link import evaluate_closes_link

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-closes-link.yml"


def test_feat_with_closes_passes() -> None:
    result = evaluate_closes_link("feat(x): add y", "Closes #6443", [], "")
    assert result.passed is True


@pytest.mark.parametrize(
    "keyword", ["Closes", "closes", "Fixes", "fixes", "Resolves", "resolved"]
)
def test_closing_synonyms_pass(keyword: str) -> None:
    result = evaluate_closes_link("fix: bug", f"Spec: s\n{keyword} #12", [], "")
    assert result.passed is True


def test_fix_org_qualified_and_crlf_passes() -> None:
    body = "Spec: s\r\nCloses D-sorganization/Tools#6443\r\n"
    result = evaluate_closes_link("fix(core): bug", body, [], "someone")
    assert result.passed is True


def test_feat_refs_only_fails_without_waiver() -> None:
    result = evaluate_closes_link("feat: epic part", "Refs #6443", [], "")
    assert result.passed is False


def test_feat_refs_only_passes_with_waiver() -> None:
    result = evaluate_closes_link(
        "feat: epic part", "Refs #6443", ["closes-waiver"], ""
    )
    assert result.passed is True


def test_feat_no_link_fails_without_waiver_and_passes_with() -> None:
    assert evaluate_closes_link("feat: x", "no link", [], "").passed is False
    assert (
        evaluate_closes_link("feat: x", "no link", ["closes-waiver"], "").passed is True
    )


@pytest.mark.parametrize(
    "title",
    [
        "chore: x",
        "docs(readme): x",
        "ci: x",
        "meta: x",
        "test: x",
        "refactor: x",
        "build: x",
        "style: x",
        "perf: x",
        "revert: x",
        "release: x",
    ],
)
def test_exempt_prefixes_always_pass(title: str) -> None:
    assert evaluate_closes_link(title, "", [], "").passed is True


@pytest.mark.parametrize("author", ["dependabot[bot]", "renovate[bot]"])
def test_bot_authors_pass(author: str) -> None:
    assert evaluate_closes_link("feat: x", "", [], author).passed is True


def test_merge_group_is_noop_pass() -> None:
    result = evaluate_closes_link("feat: x", "", [], "", event_name="merge_group")
    assert result.passed is True


def test_none_body_and_labels_treated_as_empty() -> None:
    assert evaluate_closes_link("chore: x", None, None, None).passed is True
    assert evaluate_closes_link("feat: x", None, None, None).passed is False


@pytest.mark.parametrize("bad_title", [None, True, 123, b"feat: x", ["feat: x"]])
def test_title_wrong_type_rejected(bad_title: object) -> None:
    with pytest.raises(TypeError):
        evaluate_closes_link(bad_title, "", [], "")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_title", ["", "   "])
def test_title_empty_rejected(bad_title: str) -> None:
    with pytest.raises(ValueError, match="title"):
        evaluate_closes_link(bad_title, "", [], "")


@pytest.mark.parametrize("bad_body", [True, 0, 1.5, ["Closes #1"]])
def test_body_wrong_type_rejected(bad_body: object) -> None:
    with pytest.raises(TypeError):
        evaluate_closes_link("feat: x", bad_body, [], "")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_labels", [True, "closes-waiver", [1], ["ok", None]])
def test_labels_wrong_type_rejected(bad_labels: object) -> None:
    with pytest.raises(TypeError):
        evaluate_closes_link("feat: x", "", bad_labels, "")  # type: ignore[arg-type]


def test_forged_verdict_kwarg_rejected() -> None:
    # Verdict is always recomputed from title/body/labels; callers cannot
    # smuggle in a precomputed pass.
    with pytest.raises(TypeError):
        evaluate_closes_link("feat: x", "", [], "", verdict=True)  # type: ignore[call-arg]


def test_zero_issue_number_is_not_a_link() -> None:
    assert evaluate_closes_link("feat: x", "Closes #0", [], "").passed is False


PR_BODY_WORKFLOW = ROOT / ".github" / "workflows" / "pr-body-lint.yml"
# Pin literal is matched by shape, not embedded: a full hex SHA in a test
# trips detect-secrets. RM main da0a...62e2 was verified 2026-12-20 to
# carry enforce_closes + shared_scripts.pr_closes_check.
_PIN = re.compile(r"reusable-pr-body-lint\.yml@([0-9a-f]{40})")


def test_pr_body_lint_pin_enables_report_only_closes_check() -> None:
    text = PR_BODY_WORKFLOW.read_text(encoding="utf-8")
    match = _PIN.search(text)
    assert match is not None
    assert match.group(1).startswith("da0a") and match.group(1).endswith("62e2")
    assert "enforce_closes: false" in text


def test_workflow_is_report_only_and_merge_group_safe() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "pull_request_target" in text
    assert "merge_group" not in text.split("jobs:")[0]
    assert "continue-on-error: true" in text
    assert "head.ref" not in text
    assert "pr_closes_link" in text

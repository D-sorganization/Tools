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


@pytest.mark.parametrize(
    "body",
    [
        "Closes issue #6443",
        "Fixes issue #12",
        "Resolves issue D-sorganization/Tools#6443",
        "closes issue #7",
    ],
)
def test_closing_issue_word_form_passes(body: str) -> None:
    assert evaluate_closes_link("feat: x", body, [], "").passed is True


@pytest.mark.parametrize(
    "body",
    [
        "Closes #2147483648",
        "Closes #9999999999",
        "Closes #" + "9" * 40,
        "Fixes D-sorganization/Tools#2147483648",
    ],
)
def test_out_of_range_issue_number_is_not_a_link(body: str) -> None:
    assert evaluate_closes_link("feat: x", body, [], "").passed is False


def test_max_bounded_issue_number_passes() -> None:
    assert evaluate_closes_link("feat: x", "Closes #2147483647", [], "").passed is True


@pytest.mark.parametrize(
    "bad_author", [True, float("nan"), float("inf"), 123, b"s", ["s"]]
)
def test_author_wrong_type_rejected(bad_author: object) -> None:
    with pytest.raises(TypeError):
        evaluate_closes_link("feat: x", "Closes #1", [], bad_author)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_event", [True, float("nan"), float("inf"), 0, b"pull_request", ["x"]]
)
def test_event_name_wrong_type_rejected(bad_event: object) -> None:
    with pytest.raises(TypeError):
        evaluate_closes_link("feat: x", "", [], "", event_name=bad_event)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_title_and_body_rejected(bad_value: float) -> None:
    with pytest.raises(TypeError):
        evaluate_closes_link(bad_value, "", [], "")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_closes_link("feat: x", bad_value, [], "")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_closes_link("feat: x", "", [bad_value], "")  # type: ignore[list-item]


def test_forged_verdict_text_in_body_does_not_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A body claiming a prior PASS is not evidence; the verdict is recomputed
    # from title/body/labels only.
    forged = "passed: true\nverdict: PASS\nClosesLinkVerdict(passed=True)\n"
    assert evaluate_closes_link("feat: x", forged, [], "").passed is False
    monkeypatch.setenv("PR_TITLE", "feat: x")
    monkeypatch.setenv("PR_BODY_JSON", '"Closes #2147483648"')
    monkeypatch.setenv("PR_LABELS_JSON", "[]")
    monkeypatch.setenv("PR_AUTHOR", "someone")
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("VERDICT", "passed")
    from scripts.pr_closes_link import main

    assert main() == 0


@pytest.mark.parametrize(
    "body",
    [
        "Closes: #6443",
        "Fixes: #12",
        "Resolves: D-sorganization/Tools#6443",
        "closes:#7",
        "Closes: issue #9",
    ],
)
def test_closing_colon_form_passes(body: str) -> None:
    assert evaluate_closes_link("feat: x", body, [], "").passed is True


@pytest.mark.parametrize(
    "body",
    ["Closes: #2147483648", "Fixes:#9999999999"],
)
def test_closing_colon_out_of_range_is_not_a_link(body: str) -> None:
    assert evaluate_closes_link("feat: x", body, [], "").passed is False


@pytest.mark.parametrize("event", ["Merge_Group", "MERGE_GROUP", " merge_group "])
def test_merge_group_event_is_case_and_space_insensitive(event: str) -> None:
    result = evaluate_closes_link("feat: x", "", [], "", event_name=event)
    assert result.passed is True


@pytest.mark.parametrize(
    "body",
    ["Refs issue #6443", "Refs: #6443", "Ref #12"],
)
def test_refs_issue_word_and_colon_forms_classified(body: str) -> None:
    result = evaluate_closes_link("feat: x", body, [], "")
    assert result.passed is False
    assert "closes-waiver" in result.reason


def test_workflow_is_report_only_and_merge_group_safe() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "pull_request_target" in text
    assert "merge_group" not in text.split("jobs:")[0]
    assert "continue-on-error: true" in text
    assert "head.ref" not in text
    assert "pr_closes_link" in text

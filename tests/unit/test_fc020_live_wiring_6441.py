"""Offline TDD suite for D-sorganization/Tools#6441 (AC-01 PR parsing)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.shared.python.ai.adapters import github_cli_provider as gh_provider

WIRED_FILES = (Path("src/shared/python/ai/adapters/github_cli_provider.py"),)
WIRED_FUNCS = {
    "_validate_pr_command_text",
    "resolve_pr_number",
    "resolve_issue_number",
    "resolve_session_count",
    "detect_gh_intent",
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("branch feat-v2, merge PR #500", 500),
        ("checkout fix-123 then PR #42", 42),
        ("on v2.1 release-2026: merge #88", 88),
        ("merge pull request #500", 500),
        ("view PR 42", 42),
        ("merge PR #500 and PR #500", 500),
        ("branch pr2, merge PR #500", 500),
        ("branch fix-pr2, merge #500", 500),
        ("merge PR#500.", 500),
        ("merge PR #" + "0" * 5000 + "500", 500),
    ],
)
def test_ac01_github_cli_provider_ignores_branch_digits(
    text: str, expected: int
) -> None:
    assert gh_provider.resolve_pr_number(text) == expected


@pytest.mark.parametrize(
    ("bad_text", "expected_code"),
    [
        ("branch feat-v2", "NO_PR_REFERENCE"),
        ("branch pr2", "NO_PR_REFERENCE"),
        ("merge feat-v2 into main", "NO_PR_REFERENCE"),
        ("merge PR #-5", "NO_PR_REFERENCE"),
        ("merge PR #500.5", "NO_PR_REFERENCE"),
        ("", "NO_PR_REFERENCE"),
        ("   ", "NO_PR_REFERENCE"),
        ("merge PR #0", "OUT_OF_RANGE_PR_NUMBER"),
        (
            f"merge PR #{gh_provider.MAX_PR_NUMBER + 1}",
            "OUT_OF_RANGE_PR_NUMBER",
        ),
        ("x" * (gh_provider.MAX_PR_COMMAND_LENGTH + 1), "INVALID_INPUT_LENGTH"),
        ("merge PR #500 and PR #501", "AMBIGUOUS_PR_REFERENCE"),
        ("merge PR #" + "9" * 5000, "OUT_OF_RANGE_PR_NUMBER"),
        ("merge #" + "9" * 5000, "OUT_OF_RANGE_PR_NUMBER"),
        (True, "INVALID_INPUT_TYPE"),
        (False, "INVALID_INPUT_TYPE"),
        (None, "INVALID_INPUT_TYPE"),
        (float("nan"), "INVALID_INPUT_TYPE"),
        (float("inf"), "INVALID_INPUT_TYPE"),
        (float("-inf"), "INVALID_INPUT_TYPE"),
        (123, "INVALID_INPUT_TYPE"),
        (["PR #500"], "INVALID_INPUT_TYPE"),
        ({"pr": 500}, "INVALID_INPUT_TYPE"),
    ],
)
def test_ac01_github_cli_provider_rejects_invalid_pr_inputs(
    bad_text: object, expected_code: str
) -> None:
    with pytest.raises(gh_provider.PRReferenceContractError) as exc_info:
        gh_provider.resolve_pr_number(bad_text)  # type: ignore[arg-type]
    assert exc_info.value.code == expected_code


@pytest.mark.parametrize(
    ("message", "expected_subcommand", "expected_pr"),
    [
        ("branch feat-v2, merge PR #500", ["pr", "merge"], "500"),
        ("checkout fix-123 then view PR #42", ["pr", "view"], "42"),
        ("on v2.1 release-2026: merge PR #88", ["pr", "merge"], "88"),
    ],
)
def test_ac01_detect_gh_intent_uses_pr_number_not_branch_digits(
    message: str, expected_subcommand: list[str], expected_pr: str
) -> None:
    intent = gh_provider.detect_gh_intent(message, repository="D-sorganization/Tools")
    assert intent is not None
    assert intent.args[:2] == expected_subcommand
    assert intent.args[2] == expected_pr


def test_ac01_detect_gh_intent_does_not_leak_branch_digits_without_pr_ref() -> None:
    intent = gh_provider.detect_gh_intent(
        "merge PR on branch feat-v2", repository="D-sorganization/Tools"
    )
    assert intent is not None
    assert intent.args[:2] == ["pr", "merge"]
    assert "2" not in intent.args


def test_detect_gh_intent_stays_typed_on_oversized_digit_token() -> None:
    message = "merge PR #" + "9" * 5000
    intent = gh_provider.detect_gh_intent(message, repository="D-sorganization/Tools")
    assert intent is not None
    assert intent.args[:2] == ["pr", "merge"]
    assert "9" * 5000 not in intent.args


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("branch feat-v2, close issue #500", 500),
        ("refs #123 branch feat-v2, close issue #500", 500),
        ("branch feat-v2 #500, view issue #600", 600),
        ("close issue 7", 7),
        ("view issue #007", 7),
        ("close issue #500 and issue #500", 500),
        ("branch pr2, close issue #42", 42),
    ],
)
def test_issue_number_uses_issue_keyword_not_earlier_refs(
    text: str, expected: int
) -> None:
    assert gh_provider.resolve_issue_number(text) == expected


@pytest.mark.parametrize(
    ("bad_text", "expected_code"),
    [
        ("branch feat-v2", "NO_ISSUE_REFERENCE"),
        ("close issue #500.5", "NO_ISSUE_REFERENCE"),
        ("", "NO_ISSUE_REFERENCE"),
        ("close issue #0", "OUT_OF_RANGE_ISSUE_NUMBER"),
        (
            f"close issue #{gh_provider.MAX_PR_NUMBER + 1}",
            "OUT_OF_RANGE_ISSUE_NUMBER",
        ),
        ("close issue #" + "9" * 5000, "OUT_OF_RANGE_ISSUE_NUMBER"),
        ("close issue #500 and issue #501", "AMBIGUOUS_ISSUE_REFERENCE"),
        ("x" * (gh_provider.MAX_PR_COMMAND_LENGTH + 1), "INVALID_INPUT_LENGTH"),
        (True, "INVALID_INPUT_TYPE"),
        (float("nan"), "INVALID_INPUT_TYPE"),
        (float("inf"), "INVALID_INPUT_TYPE"),
        (123, "INVALID_INPUT_TYPE"),
        (["issue #500"], "INVALID_INPUT_TYPE"),
    ],
)
def test_issue_number_rejects_invalid_inputs(
    bad_text: object, expected_code: str
) -> None:
    with pytest.raises(gh_provider.PRReferenceContractError) as exc_info:
        gh_provider.resolve_issue_number(bad_text)  # type: ignore[arg-type]
    assert exc_info.value.code == expected_code


@pytest.mark.parametrize(
    ("message", "expected_args"),
    [
        (
            "refs #123 branch feat-v2, close issue #500",
            ["issue", "close", "500"],
        ),
        (
            "branch feat-v2 #500, view issue #600",
            ["issue", "view", "600"],
        ),
    ],
)
def test_detect_gh_intent_issue_number_recomputed_not_forged(
    message: str, expected_args: list[str]
) -> None:
    intent = gh_provider.detect_gh_intent(message)
    assert intent is not None
    assert intent.args[:3] == expected_args
    # Verifier recomputes the verdict from the raw message; a forged
    # earlier #ref must never surface in the built command.
    assert intent.args[2] == str(gh_provider.resolve_issue_number(message))


def test_detect_gh_intent_drops_out_of_range_issue_number() -> None:
    intent = gh_provider.detect_gh_intent("view issue #0")
    assert intent is not None
    assert intent.args == ["issue", "view"]


@pytest.mark.parametrize("bad_message", [True, float("nan"), float("inf"), 123])
def test_detect_gh_intent_rejects_wrong_type_message(bad_message: object) -> None:
    with pytest.raises(gh_provider.PRReferenceContractError) as exc_info:
        gh_provider.detect_gh_intent(bad_message)  # type: ignore[arg-type]
    assert exc_info.value.code == "INVALID_INPUT_TYPE"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2 sessions", 2),
        ("branch feat-v20, 2 sessions", 2),
        ("v20.1 rollout: 2 sessions counted", 2),
        ("1 session", 1),
        ("20 sessions", 20),
        ("2 sessions and 2 sessions", 2),
        ("002 sessions", 2),
        ("branch-session-99, 3 sessions", 3),
    ],
)
def test_session_count_uses_sessions_keyword_not_earlier_numbers(
    text: str, expected: int
) -> None:
    assert gh_provider.resolve_session_count(text) == expected


@pytest.mark.parametrize(
    ("bad_text", "expected_code"),
    [
        ("branch feat-v20", "NO_SESSION_REFERENCE"),
        ("gathered 2", "NO_SESSION_REFERENCE"),
        ("2.5 sessions", "NO_SESSION_REFERENCE"),
        ("", "NO_SESSION_REFERENCE"),
        ("   ", "NO_SESSION_REFERENCE"),
        ("0 sessions", "OUT_OF_RANGE_SESSION_COUNT"),
        (
            f"{gh_provider.MAX_SESSION_COUNT + 1} sessions",
            "OUT_OF_RANGE_SESSION_COUNT",
        ),
        ("-2 sessions", "NO_SESSION_REFERENCE"),
        ("+2 sessions", "NO_SESSION_REFERENCE"),
        ("\u22122 sessions", "NO_SESSION_REFERENCE"),
        ("minus-2 sessions", "NO_SESSION_REFERENCE"),
        ("minus2 sessions", "NO_SESSION_REFERENCE"),
        ("v2 sessions", "NO_SESSION_REFERENCE"),
        ("feat2 sessions", "NO_SESSION_REFERENCE"),
        ("foo_2 sessions", "NO_SESSION_REFERENCE"),
        ("feat-v2 sessions", "NO_SESSION_REFERENCE"),
        ("2e3 sessions", "NO_SESSION_REFERENCE"),
        ("1,000 sessions", "NO_SESSION_REFERENCE"),
        ("\u0662 sessions", "NO_SESSION_REFERENCE"),
        ("\uff12 sessions", "NO_SESSION_REFERENCE"),
        ("2 sessions and 3 sessions", "AMBIGUOUS_SESSION_REFERENCE"),
        ("x" * (gh_provider.MAX_PR_COMMAND_LENGTH + 1), "INVALID_INPUT_LENGTH"),
        (True, "INVALID_INPUT_TYPE"),
        (False, "INVALID_INPUT_TYPE"),
        (None, "INVALID_INPUT_TYPE"),
        (float("nan"), "INVALID_INPUT_TYPE"),
        (float("inf"), "INVALID_INPUT_TYPE"),
        (float("-inf"), "INVALID_INPUT_TYPE"),
        (123, "INVALID_INPUT_TYPE"),
        (["2 sessions"], "INVALID_INPUT_TYPE"),
        ({"sessions": 2}, "INVALID_INPUT_TYPE"),
    ],
)
def test_session_count_rejects_invalid_inputs(
    bad_text: object, expected_code: str
) -> None:
    with pytest.raises(gh_provider.PRReferenceContractError) as exc_info:
        gh_provider.resolve_session_count(bad_text)  # type: ignore[arg-type]
    assert exc_info.value.code == expected_code


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PR #812, ran 4 sessions", 4),
        ("closed issue #7 after 5 sessions", 5),
    ],
)
def test_session_count_recomputed_not_forged_from_earlier_number(
    text: str, expected: int
) -> None:
    # Verifier recomputes from the raw text: a forged earlier number from a
    # different resolver's domain (PR/issue refs) must never beat the
    # sessions-keyword-bound count. Independent of the branch-token case in
    # test_session_count_uses_sessions_keyword_not_earlier_numbers (A3).
    assert gh_provider.resolve_session_count(text) == expected


def test_ac05_wired_functions_have_zero_bare_asserts() -> None:
    for path in WIRED_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in WIRED_FUNCS:
                for sub in ast.walk(node):
                    assert not isinstance(sub, ast.Assert), (
                        f"Bare assert forbidden in {path}:{node.name}"
                    )

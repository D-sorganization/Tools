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


def test_ac05_wired_functions_have_zero_bare_asserts() -> None:
    for path in WIRED_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in WIRED_FUNCS:
                for sub in ast.walk(node):
                    assert not isinstance(sub, ast.Assert), (
                        f"Bare assert forbidden in {path}:{node.name}"
                    )

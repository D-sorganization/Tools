"""Offline TDD suite for D-sorganization/Tools#6441 (AC-01 PR parsing)."""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.shared.python.ai.adapters import github_cli_provider as gh_provider

WIRED_FILES = (Path("src/shared/python/ai/adapters/github_cli_provider.py"),)
WIRED_FUNCS = {
    "_validate_pr_command_text",
    "resolve_pr_number",
    "resolve_issue_number",
    "resolve_session_count",
    "detect_gh_intent",
    "classify_gh_request",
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
    # Flipped for Tools #6470 (was ``assert intent is not None``): a failed
    # resolution is a rejection outcome, never a numberless write intent.
    assert intent is None
    rejection = gh_provider.classify_gh_request(
        "merge PR on branch feat-v2", repository="D-sorganization/Tools"
    )
    assert isinstance(rejection, gh_provider.GhWriteRejection)
    assert rejection.code == gh_provider._UNRESOLVED_TARGET_CODE


def test_detect_gh_intent_stays_typed_on_oversized_digit_token() -> None:
    message = "merge PR #" + "9" * 5000
    intent = gh_provider.detect_gh_intent(message, repository="D-sorganization/Tools")
    # Flipped for Tools #6470 (was ``assert intent is not None``): an
    # unbounded digit token fails resolution, so no write may come of it.
    assert intent is None
    rejection = gh_provider.classify_gh_request(
        message, repository="D-sorganization/Tools"
    )
    assert isinstance(rejection, gh_provider.GhWriteRejection)
    assert rejection.code == gh_provider._UNRESOLVED_TARGET_CODE
    assert "9" * 5000 not in rejection.detail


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


@pytest.mark.parametrize(
    ("message", "expected_targets"),
    [
        ("merge PR #500 after PR #12 lands", {500, 12}),
        ("merge PR #500 and #501", {500, 501}),
        ("close issue #7 and #9", {7, 9}),
        ("close issue #500 and issue #501", {500, 501}),
    ],
)
def test_multi_target_mutation_is_rejected_and_never_narrowed(
    message: str, expected_targets: set[int]
) -> None:
    # Narrowing a multi-object write to the first target is how the wrong
    # object gets modified (Tools #6470), so the request must be rejected.
    assert gh_provider.detect_gh_intent(message, "D-sorganization/Tools") is None
    rejection = gh_provider.classify_gh_request(message, "D-sorganization/Tools")
    assert isinstance(rejection, gh_provider.GhWriteRejection)
    assert rejection.code == gh_provider._MULTI_TARGET_MUTATION_CODE
    assert set(rejection.targets) == expected_targets


@pytest.mark.parametrize(
    "message",
    [
        "branch feat-v2, merge PR #0",
        "merge PR #500.5 on feat-v2",
        "branch feat-v2, close issue #0",
        "close issue #" + "9" * 5000,
        "close issue #7 and #" + "9" * 5000,
    ],
)
def test_unresolvable_numbered_mutation_never_builds_a_write(message: str) -> None:
    assert gh_provider.detect_gh_intent(message, "D-sorganization/Tools") is None
    rejection = gh_provider.classify_gh_request(message, "D-sorganization/Tools")
    assert isinstance(rejection, gh_provider.GhWriteRejection)
    assert rejection.code == gh_provider._UNRESOLVED_TARGET_CODE


def test_single_target_numbered_write_still_resolves() -> None:
    intent = gh_provider.detect_gh_intent(
        "merge PR #500", repository="D-sorganization/Tools"
    )
    assert intent is not None
    assert intent.args[:3] == ["pr", "merge", "500"]
    assert intent.requires_confirmation is True


@contextmanager
def _stubbed_launches(provider: Any, launched: list[list[str]]) -> Iterator[None]:
    """Record every would-be ``gh`` launch; no live repository is touched."""

    def _fake_run(cmd: list[str], *args: object, **kwargs: object) -> MagicMock:
        launched.append(list(cmd))
        cp = MagicMock(spec=subprocess.CompletedProcess)
        cp.stdout = "done"
        cp.stderr = ""
        cp.returncode = 0
        return cp

    def _fake_popen(cmd: list[str], *args: object, **kwargs: object) -> MagicMock:
        launched.append(list(cmd))
        proc = MagicMock()
        proc.stdout = iter([])
        proc.stderr = iter([])
        proc.wait.return_value = 0
        proc.returncode = 0
        return proc

    with (
        patch.object(provider, "is_available", return_value=True),
        patch("subprocess.run", side_effect=_fake_run),
        patch("subprocess.Popen", side_effect=_fake_popen),
    ):
        yield


def test_send_records_resolved_single_target_write_intent() -> None:
    provider = gh_provider.GitHubCliProvider(repository="D-sorganization/Tools")
    launched: list[list[str]] = []
    with _stubbed_launches(provider, launched):
        result = provider.send("merge PR #42", confirmed=True)
    assert launched == [["gh", "pr", "merge", "42", "--repo", "D-sorganization/Tools"]]
    assert result.exit_code == 0


def test_stream_records_the_same_write_intent_as_send() -> None:
    provider = gh_provider.GitHubCliProvider(repository="D-sorganization/Tools")
    sent: list[list[str]] = []
    with _stubbed_launches(provider, sent):
        provider.send("close issue #42", confirmed=True)
    streamed: list[list[str]] = []
    with _stubbed_launches(provider, streamed):
        chunks = list(provider.stream("close issue #42", confirmed=True))
    assert streamed == sent
    assert chunks[-1].is_final is True


def test_send_rejects_multi_target_mutation_naming_every_target() -> None:
    provider = gh_provider.GitHubCliProvider(repository="D-sorganization/Tools")
    launched: list[list[str]] = []
    with _stubbed_launches(provider, launched):
        result = provider.send("close issue #7 and #9", confirmed=True)
    assert launched == []
    assert result.exit_code == gh_provider._REJECTED_WRITE_EXIT_CODE
    assert "#7" in result.stderr
    assert "#9" in result.stderr


def test_rejected_write_is_distinguishable_from_an_unrecognized_request() -> None:
    provider = gh_provider.GitHubCliProvider(repository="D-sorganization/Tools")
    launched: list[list[str]] = []
    with _stubbed_launches(provider, launched):
        rejected = provider.send("merge PR #500 after PR #12 lands", confirmed=True)
        unknown = provider.send("please make me a sandwich")
    assert launched == []
    assert rejected.exit_code != unknown.exit_code
    assert unknown.exit_code == 2
    assert "#500" in rejected.stderr
    assert "#12" in rejected.stderr


def test_stream_rejection_matches_the_send_rejection_outcome() -> None:
    provider = gh_provider.GitHubCliProvider(repository="D-sorganization/Tools")
    launched: list[list[str]] = []
    with _stubbed_launches(provider, launched):
        send_result = provider.send("merge PR #500 and #501", confirmed=True)
        chunks = list(provider.stream("merge PR #500 and #501", confirmed=True))
    assert launched == []
    text = "".join(chunk.content for chunk in chunks)
    assert send_result.stderr in text
    assert chunks[-1].is_final is True


def test_ac05_wired_functions_have_zero_bare_asserts() -> None:
    for path in WIRED_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in WIRED_FUNCS:
                for sub in ast.walk(node):
                    assert not isinstance(sub, ast.Assert), (
                        f"Bare assert forbidden in {path}:{node.name}"
                    )

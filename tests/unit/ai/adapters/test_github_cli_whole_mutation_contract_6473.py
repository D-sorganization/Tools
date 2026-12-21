"""Whole-mutation command contract for the gh CLI provider (Tools #6473).

The provider must parse the *entire* request before it constructs a command:
exactly one mutation operation and one repo-bound typed target, or a refusal
that starts no process. Splitting dispatch per domain lets a request that
names one operation mutate another (``merge PR #9 and close issue #7`` used to
close issue 7), and reading only the first ``owner/repo`` silently aims a write
at whichever scope came first.

Every refusal here is asserted to be inert: the launch stubs fail the test if
``subprocess.run``/``Popen`` is reached at all. The suite is expected to pass
under ``python -O`` as well, so no correctness may rest on ``assert``.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.shared.python.ai.adapters import github_cli_provider as gh_provider

pytestmark = pytest.mark.unit

REPOSITORY = "D-sorganization/Tools"


class _LaunchForbidden(AssertionError):
    """Raised when a refused request still reaches ``gh``."""


@contextmanager
def _forbidden_launches() -> Iterator[list[list[str]]]:
    """Fail the test if anything is launched; return the launch log."""
    launched: list[list[str]] = []

    def _reject(cmd: list[str], *args: object, **kwargs: object) -> Any:
        launched.append(list(cmd))
        raise _LaunchForbidden(f"a refused mutation reached gh: {cmd!r}")

    with (
        patch.object(gh_provider.GitHubCliProvider, "is_available", return_value=True),
        patch("subprocess.run", side_effect=_reject),
        patch("subprocess.Popen", side_effect=_reject),
    ):
        yield launched


def _provider(repository: str | None = REPOSITORY) -> Any:
    return gh_provider.GitHubCliProvider(repository=repository)


# ---------------------------------------------------------------------------
# Conflicting operations: one request, more than one mutation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "merge PR #9 and close issue #7",
        "close issue #7 and merge PR #9",
        "close issue #7, then merge PR #9",
        "merge PR #9 after closing issue #7",
        "create issue titled 'follow-up' and merge PR #9",
        "close issue #7 and create issue titled 'follow-up'",
    ],
)
def test_conflicting_operations_are_refused_by_name(message: str) -> None:
    outcome = gh_provider.classify_gh_request(message, REPOSITORY)
    assert isinstance(outcome, gh_provider.GhWriteRejection)
    assert outcome.code == gh_provider._CONFLICTING_OPERATIONS_CODE
    assert len(outcome.operations) >= 2


@pytest.mark.parametrize(
    "message",
    [
        "merge PR #9 and close issue #7",
        "close issue #7 and merge PR #9",
        "close issue #7, then merge PR #9",
        "merge PR #9 after closing issue #7",
    ],
)
def test_conflicting_operations_launch_nothing_on_send(message: str) -> None:
    with _forbidden_launches() as launched:
        result = _provider().send(message, confirmed=True)
    assert launched == []
    assert result.exit_code == gh_provider._REJECTED_WRITE_EXIT_CODE
    assert result.args == []


@pytest.mark.parametrize(
    "message",
    [
        "merge PR #9 and close issue #7",
        "close issue #7 and merge PR #9",
    ],
)
def test_conflicting_operations_launch_nothing_on_stream(message: str) -> None:
    with _forbidden_launches() as launched:
        chunks = list(_provider().stream(message, confirmed=True))
    assert launched == []
    assert chunks[-1].is_final is True
    send_text = _provider().send(message, confirmed=True).stderr
    assert send_text in "".join(chunk.content for chunk in chunks)


def test_conflicting_operations_never_become_a_single_write() -> None:
    intent = gh_provider.detect_gh_intent("merge PR #9 and close issue #7", REPOSITORY)
    assert intent is None


# ---------------------------------------------------------------------------
# Ambiguous repository scope: more than one distinct owner/repo in one request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "close issue #7 in acme/one and acme/two",
        "close issue #7 in acme/one or acme/two",
        "merge PR #7 in acme/one then acme/two",
        "create issue titled 'x' in acme/one and acme/two",
    ],
)
def test_ambiguous_repository_scope_is_refused(message: str) -> None:
    outcome = gh_provider.classify_gh_request(message, REPOSITORY)
    assert isinstance(outcome, gh_provider.GhWriteRejection)
    assert outcome.code == gh_provider._AMBIGUOUS_REPOSITORY_CODE
    assert set(outcome.repositories) == {"acme/one", "acme/two"}


@pytest.mark.parametrize(
    "message",
    [
        "close issue #7 in acme/one and acme/two",
        "create issue titled 'x' in acme/one and acme/two",
    ],
)
def test_ambiguous_repository_scope_launches_nothing(message: str) -> None:
    with _forbidden_launches() as launched:
        sent = _provider().send(message, confirmed=True)
        streamed = list(_provider().stream(message, confirmed=True))
    assert launched == []
    assert sent.exit_code == gh_provider._REJECTED_WRITE_EXIT_CODE
    assert "acme/one" in sent.stderr
    assert "acme/two" in sent.stderr
    assert sent.stderr in "".join(chunk.content for chunk in streamed)


def test_ambiguous_scope_rejection_names_every_scope() -> None:
    outcome = gh_provider.classify_gh_request(
        "close issue #7 in acme/one and acme/two", REPOSITORY
    )
    assert isinstance(outcome, gh_provider.GhWriteRejection)
    assert "acme/one" in outcome.detail
    assert "acme/two" in outcome.detail


# ---------------------------------------------------------------------------
# The contract must not over-refuse a well-formed single mutation
# ---------------------------------------------------------------------------


def test_single_operation_single_scope_still_resolves() -> None:
    intent = gh_provider.classify_gh_request("close issue #7 in acme/one", REPOSITORY)
    assert isinstance(intent, gh_provider.GhIntent)
    assert intent.args == ["issue", "close", "7", "--repo", "acme/one"]
    assert intent.repository == "acme/one"
    assert intent.requires_confirmation is True


def test_repeated_mention_of_one_scope_is_not_ambiguous() -> None:
    intent = gh_provider.classify_gh_request(
        "close issue #7 in acme/one (acme/one)", REPOSITORY
    )
    assert isinstance(intent, gh_provider.GhIntent)
    assert intent.args == ["issue", "close", "7", "--repo", "acme/one"]


def test_quoted_title_is_payload_not_a_second_operation() -> None:
    message = "create issue titled 'close issue #9 and merge PR #8' in acme/one"
    with _forbidden_launches() as launched:
        result = _provider().send(message, confirmed=False)
    assert launched == []
    assert result.exit_code == gh_provider._UNCONFIRMED_EXIT_CODE


def test_quoted_title_create_launches_one_issue_create_when_confirmed() -> None:
    message = "create issue titled 'close issue #9 and merge PR #8' in acme/one"

    def _fake_run(cmd: list[str], *args: object, **kwargs: object) -> MagicMock:
        cp = MagicMock(spec=subprocess.CompletedProcess)
        cp.stdout = "created"
        cp.stderr = ""
        cp.returncode = 0
        return cp

    with (
        patch.object(gh_provider.GitHubCliProvider, "is_available", return_value=True),
        patch("subprocess.run", side_effect=_fake_run) as run,
    ):
        result = _provider().send(message, confirmed=True)
    assert run.call_count == 1
    argv = list(run.call_args.args[0])
    assert argv[:2] == ["gh", "issue"]
    assert "--repo" in argv
    assert argv[argv.index("--repo") + 1] == "acme/one"
    assert result.exit_code == 0


@pytest.mark.parametrize(
    ("message", "expected_args"),
    [
        ("merge PR #500", ["pr", "merge", "500", "--repo", REPOSITORY]),
        ("close issue #500", ["issue", "close", "500", "--repo", REPOSITORY]),
    ],
)
def test_unchanged_single_writes_keep_their_arguments(
    message: str, expected_args: list[str]
) -> None:
    intent = gh_provider.classify_gh_request(message, REPOSITORY)
    assert isinstance(intent, gh_provider.GhIntent)
    assert intent.args == expected_args

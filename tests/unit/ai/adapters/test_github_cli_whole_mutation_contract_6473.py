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
        sent = _provider().send(message, confirmed=True)
        chunks = list(_provider().stream(message, confirmed=True))
    assert launched == []
    assert chunks[-1].is_final is True
    assert sent.stderr in "".join(chunk.content for chunk in chunks)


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


# ---------------------------------------------------------------------------
# One typed contract: the request is read once into (operation, repo, target)
# ---------------------------------------------------------------------------


@contextmanager
def _recorded_launches() -> Iterator[list[list[str]]]:
    """Record would-be ``gh`` argv; no live repository is ever touched."""
    launched: list[list[str]] = []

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
        patch.object(gh_provider.GitHubCliProvider, "is_available", return_value=True),
        patch("subprocess.run", side_effect=_fake_run),
        patch("subprocess.Popen", side_effect=_fake_popen),
    ):
        yield launched


_POSITIVE_FORMS = (
    ("merge PR #42 in acme/one", "pr merge", "acme/one", 42),
    ("close issue #7 in acme/one", "issue close", "acme/one", 7),
    ("close issue 7", "issue close", REPOSITORY, 7),
    ('create issue titled "ship it" in acme/one', "issue create", "acme/one", None),
)


@pytest.mark.parametrize(
    ("message", "operation", "repository", "target"), _POSITIVE_FORMS
)
def test_positive_control_plain_valid_command_parses_to_the_contract(
    message: str, operation: str, repository: str, target: int | None
) -> None:
    """The new strictness must still accept a well-formed single mutation."""
    contract = gh_provider.parse_gh_mutation(message, REPOSITORY)
    assert isinstance(contract, gh_provider.GhMutationContract)
    assert (contract.operation, contract.repository, contract.target) == (
        operation,
        repository,
        target,
    )


@pytest.mark.parametrize(
    ("message", "operation", "repository", "target"), _POSITIVE_FORMS
)
def test_write_intent_is_built_from_the_contract_without_a_second_parse(
    message: str, operation: str, repository: str, target: int | None
) -> None:
    contract = gh_provider.parse_gh_mutation(message, REPOSITORY)
    intent = gh_provider.classify_gh_request(message, REPOSITORY)
    assert isinstance(contract, gh_provider.GhMutationContract)
    assert isinstance(intent, gh_provider.GhIntent)
    assert intent.approval == contract.approval
    assert intent.approval == gh_provider.GhApproval(operation, repository, target)


def test_quoted_payload_cannot_smuggle_a_scope_or_a_number() -> None:
    """Text inside quotes is payload; it is never read as a flag again."""
    contract = gh_provider.parse_gh_mutation(
        'merge PR #42 titled "in acme/other and #99 --admin"', REPOSITORY
    )
    assert isinstance(contract, gh_provider.GhMutationContract)
    assert contract.repository == REPOSITORY
    assert contract.target == 42


def test_quoted_payload_cannot_become_a_write_intent() -> None:
    """A mutation verb inside quoted text must not turn a read into a write."""
    intent = gh_provider.classify_gh_request(
        "list issues mentioning 'close issue #9 and merge PR #8'", REPOSITORY
    )
    assert isinstance(intent, gh_provider.GhIntent)
    assert intent.args[:2] == ["issue", "list"]
    assert intent.requires_confirmation is False


@pytest.mark.parametrize(
    "message",
    [
        "merge PR #42",
        "close issue #7 in acme/one",
        "merge PR #9 and close issue #7",
        "close issue #7 in acme/one and acme/two",
        "close issue #7 in src/shared/python",
        "list my issues",
        "please make me a sandwich",
    ],
)
def test_both_entry_points_report_the_same_reading(message: str) -> None:
    """The thin wrapper may not disagree with the contract it reads."""
    classified = gh_provider.classify_gh_request(message, REPOSITORY)
    detected = gh_provider.detect_gh_intent(message, REPOSITORY)
    if isinstance(classified, gh_provider.GhIntent):
        assert detected == classified
    else:
        assert detected is None


_UNRECOGNISED_FORMS = (
    "close issue #7 in src/shared/python",
    "merge PR #42 --repo acme/other",
    "close issue #7 in acme/one --force",
    "merge PR #42 immediately",
    "merge PR #42 into main with squash",
)


@pytest.mark.parametrize("message", _UNRECOGNISED_FORMS)
def test_unrecognised_mutation_syntax_is_refused_instead_of_guessed(
    message: str,
) -> None:
    outcome = gh_provider.classify_gh_request(message, REPOSITORY)
    assert isinstance(outcome, gh_provider.GhWriteRejection)
    assert outcome.code == gh_provider._UNRECOGNISED_SYNTAX_CODE


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("merge PR #9 and close issue #7", gh_provider._CONFLICTING_OPERATIONS_CODE),
        (
            "close issue #7 in acme/one and acme/two",
            gh_provider._AMBIGUOUS_REPOSITORY_CODE,
        ),
        ("close issue #7 and #9", gh_provider._MULTI_TARGET_MUTATION_CODE),
        ("merge PR on branch feat-v2", gh_provider._UNRESOLVED_TARGET_CODE),
        ("close issue #7 in src/shared/python", "UNRECOGNISED_MUTATION_SYNTAX"),
    ],
)
def test_every_refusal_form_starts_no_process_on_both_transports(
    message: str, code: str
) -> None:
    with _forbidden_launches() as launched:
        outcome = gh_provider.classify_gh_request(message, REPOSITORY)
        sent = _provider(REPOSITORY).send(message, confirmed=True)
        streamed = list(_provider(REPOSITORY).stream(message, confirmed=True))
    assert isinstance(outcome, gh_provider.GhWriteRejection)
    assert outcome.code == code
    assert launched == []
    assert sent.exit_code == gh_provider._REJECTED_WRITE_EXIT_CODE
    assert sent.args == []
    assert sent.stderr in "".join(chunk.content for chunk in streamed)


def test_unrecognised_refusal_names_the_text_it_could_not_read() -> None:
    outcome = gh_provider.classify_gh_request("merge PR #42 --admin", REPOSITORY)
    assert isinstance(outcome, gh_provider.GhWriteRejection)
    assert "admin" in outcome.detail


@pytest.mark.parametrize("message", ["merge PR #42 in acme/one", "close issue #7"])
def test_parsing_and_confirming_spawn_no_process(message: str) -> None:
    """Neither the contract parse nor a refused confirmation may launch gh."""
    approval = gh_provider.GhApproval("pr merge", REPOSITORY, 42)
    with _forbidden_launches() as launched:
        gh_provider.parse_gh_mutation(message, REPOSITORY)
        gh_provider.classify_gh_request(message, REPOSITORY)
        gh_provider.detect_gh_intent(message, REPOSITORY)
        _provider(REPOSITORY).send(message, confirmed=False)
        list(_provider(REPOSITORY).stream(message, confirmed=False))
        _provider(REPOSITORY).send(message, confirmed=approval)
        list(_provider(REPOSITORY).stream(message, confirmed=approval))
    assert launched == []


def test_bound_approval_runs_only_the_exact_tuple() -> None:
    approval = gh_provider.GhApproval("pr merge", REPOSITORY, 42)
    with _recorded_launches() as launched:
        result = _provider(None).send(
            "merge PR #42 in D-sorganization/Tools", confirmed=approval
        )
    assert result.exit_code == 0
    assert launched == [["gh", "pr", "merge", "42", "--repo", REPOSITORY]]


@pytest.mark.parametrize(
    "message",
    [
        "merge PR #43",
        "merge PR #42 in acme/other",
        "close issue #42",
    ],
)
def test_a_changed_tuple_invalidates_a_bound_approval(message: str) -> None:
    approval = gh_provider.GhApproval("pr merge", REPOSITORY, 42)
    with _forbidden_launches() as launched:
        result = _provider(REPOSITORY).send(message, confirmed=approval)
    assert launched == []
    assert result.exit_code == gh_provider._STALE_APPROVAL_EXIT_CODE
    assert result.args == []


def test_a_bound_approval_is_reusable_across_transports() -> None:
    approval = gh_provider.GhApproval("issue close", REPOSITORY, 7)
    with _recorded_launches() as via_send:
        _provider(REPOSITORY).send("close issue #7", confirmed=approval)
    with _recorded_launches() as via_stream:
        chunks = list(
            _provider(REPOSITORY).stream("close issue #7", confirmed=approval)
        )
    expected = [["gh", "issue", "close", "7", "--repo", REPOSITORY]]
    assert via_send == via_stream == expected
    assert chunks[-1].is_final is True


@pytest.mark.parametrize(
    ("message", "expected_argv"),
    [
        ("merge PR #42", ["gh", "pr", "merge", "42", "--repo", REPOSITORY]),
        ("close issue #7", ["gh", "issue", "close", "7", "--repo", REPOSITORY]),
    ],
)
def test_both_transports_produce_the_identical_typed_intent(
    message: str, expected_argv: list[str]
) -> None:
    intent = gh_provider.classify_gh_request(message, REPOSITORY)
    assert isinstance(intent, gh_provider.GhIntent)
    with _recorded_launches() as via_send:
        _provider(REPOSITORY).send(message, confirmed=True)
    with _recorded_launches() as via_stream:
        list(_provider(REPOSITORY).stream(message, confirmed=True))
    assert via_send == via_stream
    assert via_send == [expected_argv]
    assert via_send[0] == ["gh", *intent.args]


@pytest.mark.parametrize("bad", [True, 123, None, ["PR #42"]])
def test_contract_parser_rejects_non_string_requests(bad: object) -> None:
    with pytest.raises(gh_provider.PRReferenceContractError) as exc_info:
        gh_provider.parse_gh_mutation(bad)  # type: ignore[arg-type]
    assert exc_info.value.code == "INVALID_INPUT_TYPE"


def test_contract_parser_rejects_an_oversized_request() -> None:
    message = "merge PR #42 " + "x" * gh_provider.MAX_PR_COMMAND_LENGTH
    with pytest.raises(gh_provider.PRReferenceContractError) as exc_info:
        gh_provider.parse_gh_mutation(message, REPOSITORY)
    assert exc_info.value.code == "INVALID_INPUT_LENGTH"


def test_confirmation_must_be_a_bool_or_an_approval() -> None:
    with pytest.raises(TypeError):
        _provider(REPOSITORY).send("merge PR #42", confirmed="yes")  # type: ignore[arg-type]

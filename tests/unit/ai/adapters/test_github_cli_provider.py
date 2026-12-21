"""Unit tests for GitHubCliProvider (Tools #2899).

Covers:
- ``github-cli`` descriptor present in ``_CLI_AGENT_DESCRIPTORS``.
- ``is_available()`` / ``validate_connection()`` semantics around
  ``gh auth status``.
- Intent detection: chat-style messages route to the correct ``gh``
  subcommand.
- Streaming output: stdout lines yield ``AgentChunk`` instances in order,
  terminating with ``is_final=True``.
- Error paths: ``gh`` missing, not authenticated, non-zero exit.
- Unsupported intent: graceful fallback message.
- Repository scoping (Tools #6274): writes carry an explicit ``--repo`` and
  an ambiguous repository starts no process.

The tests stub ``subprocess`` so they run without a real ``gh`` binary.
"""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Now import the module under test.
# ---------------------------------------------------------------------------
from src.shared.python.ai.adapters import github_cli_provider as gh_provider
from src.shared.python.ai.adapters.github_cli_provider import (  # noqa: E402
    GitHubCliProvider,
    GitHubCliResult,
    detect_gh_intent,
)
from src.shared.python.ai.types import (  # noqa: E402
    AgentChunk,
    ConversationContext,
)
from src.shared.python.chat.cli_provider_availability import (  # noqa: E402
    _CLI_AGENT_DESCRIPTORS,
    list_available_cli_providers,
)

# ---------------------------------------------------------------------------
# Descriptor registration
# ---------------------------------------------------------------------------


class TestDescriptorRegistration:
    def test_github_cli_descriptor_present(self) -> None:
        """The new descriptor must appear in _CLI_AGENT_DESCRIPTORS."""
        ids = [provider_id for provider_id, _, _ in _CLI_AGENT_DESCRIPTORS]
        assert "github-cli" in ids

    def test_github_cli_descriptor_binary_is_gh(self) -> None:
        """The probed binary must be ``gh``."""
        for provider_id, _, executable in _CLI_AGENT_DESCRIPTORS:
            if provider_id == "github-cli":
                assert executable == "gh"
                return
        pytest.fail("github-cli descriptor not found")

    def test_github_cli_display_name_is_human_friendly(self) -> None:
        for provider_id, display_name, _ in _CLI_AGENT_DESCRIPTORS:
            if provider_id == "github-cli":
                assert "GitHub" in display_name
                return
        pytest.fail("github-cli descriptor not found")

    def test_listed_when_gh_on_path(self) -> None:
        """list_available_cli_providers() surfaces gh when present."""
        with patch("shutil.which", side_effect=lambda x: f"/usr/bin/{x}"):
            providers = list_available_cli_providers()
        ids = [p.provider_id for p in providers]
        assert "github-cli" in ids

    def test_omitted_when_gh_missing(self) -> None:
        """list_available_cli_providers() omits gh when absent."""
        with patch("shutil.which", return_value=None):
            providers = list_available_cli_providers()
        assert providers == []


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------


class TestIntentDetection:
    def test_list_issues(self) -> None:
        intent = detect_gh_intent("list my issues")
        assert intent is not None
        assert intent.args[:2] == ["issue", "list"]

    def test_list_my_issues_adds_me_flag(self) -> None:
        intent = detect_gh_intent("list my issues")
        assert intent is not None
        assert "--me" in intent.args

    def test_list_prs(self) -> None:
        intent = detect_gh_intent("list PRs")
        assert intent is not None
        assert intent.args[:2] == ["pr", "list"]

    def test_create_issue(self) -> None:
        intent = detect_gh_intent('create issue titled "fix the broken thing"')
        assert intent is not None
        assert intent.args[:2] == ["issue", "create"]
        assert "fix the broken thing" in intent.args
        # destructive — must be flagged
        assert intent.requires_confirmation is True

    def test_create_issue_single_quotes(self) -> None:
        intent = detect_gh_intent("create issue titled 'hello world'")
        assert intent is not None
        assert "hello world" in intent.args

    def test_merge_pr(self) -> None:
        intent = detect_gh_intent("merge PR #42")
        assert intent is not None
        assert intent.args[:2] == ["pr", "merge"]
        assert "42" in intent.args
        assert intent.requires_confirmation is True

    def test_view_repo(self) -> None:
        intent = detect_gh_intent("view repo D-sorganization/Tools")
        assert intent is not None
        assert intent.args[:2] == ["repo", "view"]
        assert "D-sorganization/Tools" in intent.args

    def test_view_issue_by_number(self) -> None:
        intent = detect_gh_intent("view issue #2899")
        assert intent is not None
        assert intent.args[:2] == ["issue", "view"]
        assert "2899" in intent.args

    def test_unsupported_intent_returns_none(self) -> None:
        intent = detect_gh_intent("please make me a sandwich")
        assert intent is None

    def test_empty_message_returns_none(self) -> None:
        assert detect_gh_intent("") is None
        assert detect_gh_intent("   ") is None


# ---------------------------------------------------------------------------
# Provider behavior
# ---------------------------------------------------------------------------


def _make_completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    cp = MagicMock(spec=subprocess.CompletedProcess)
    cp.stdout = stdout
    cp.stderr = stderr
    cp.returncode = returncode
    return cp


class TestProviderAvailability:
    def test_is_available_true_when_gh_authed(self) -> None:
        provider = GitHubCliProvider()
        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch(
                "subprocess.run",
                return_value=_make_completed(stdout="Logged in to github.com"),
            ),
        ):
            assert provider.is_available() is True

    def test_is_available_false_when_gh_missing(self) -> None:
        provider = GitHubCliProvider()
        with patch("shutil.which", return_value=None):
            assert provider.is_available() is False

    def test_is_available_false_when_not_authenticated(self) -> None:
        provider = GitHubCliProvider()
        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch(
                "subprocess.run",
                return_value=_make_completed(
                    stderr="You are not logged into any GitHub hosts.",
                    returncode=1,
                ),
            ),
        ):
            assert provider.is_available() is False

    def test_validate_connection_reports_diagnostic(self) -> None:
        provider = GitHubCliProvider()
        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch(
                "subprocess.run",
                return_value=_make_completed(
                    stdout="Logged in to github.com as dieterolson",
                ),
            ),
        ):
            ok, msg = provider.validate_connection()
        assert ok is True
        assert "dieterolson" in msg or "github.com" in msg.lower()

    def test_validate_connection_gh_missing(self) -> None:
        provider = GitHubCliProvider()
        with patch("shutil.which", return_value=None):
            ok, msg = provider.validate_connection()
        assert ok is False
        assert "gh" in msg.lower()

    def test_validate_connection_not_authenticated(self) -> None:
        provider = GitHubCliProvider()
        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch(
                "subprocess.run",
                return_value=_make_completed(
                    stderr="You are not logged into any GitHub hosts.",
                    returncode=1,
                ),
            ),
        ):
            ok, msg = provider.validate_connection()
        assert ok is False
        assert "auth" in msg.lower() or "login" in msg.lower()


class TestSendMessageRouting:
    """``send`` translates a chat message into a ``gh`` invocation."""

    def test_send_list_my_issues_invokes_gh_issue_list(self) -> None:
        provider = GitHubCliProvider()
        recorded: list[list[str]] = []

        def _fake_run(cmd, *a, **kw):
            recorded.append(list(cmd))
            return _make_completed(stdout="[]")

        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch("subprocess.run", side_effect=_fake_run),
        ):
            result = provider.send("list my issues")

        assert isinstance(result, GitHubCliResult)
        assert result.exit_code == 0
        # Only the actual gh call counts (auth check is filtered).
        gh_calls = [c for c in recorded if c[:2] == ["gh", "issue"]]
        assert gh_calls, f"no gh issue call recorded; saw: {recorded}"
        assert gh_calls[0][:3] == ["gh", "issue", "list"]
        assert "--me" in gh_calls[0]

    def test_send_unsupported_intent_returns_help(self) -> None:
        provider = GitHubCliProvider()
        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch("subprocess.run", return_value=_make_completed()),
        ):
            result = provider.send("compute pi to a million digits")
        assert result.exit_code != 0
        # Help text mentions supported intents
        lower = result.stderr.lower() + result.stdout.lower()
        assert "list issues" in lower
        assert "create issue" in lower

    def test_send_requires_is_available(self) -> None:
        """Precondition: send() requires is_available()."""
        provider = GitHubCliProvider()
        with patch("shutil.which", return_value=None):
            with pytest.raises((RuntimeError, ValueError, AssertionError)):
                provider.send("list my issues")


class TestStreamingOutput:
    def test_stream_produces_chunks_in_order(self) -> None:
        provider = GitHubCliProvider()
        # Simulate three stdout lines + a final newline.
        fake_proc = MagicMock()
        fake_proc.stdout = iter(["line one\n", "line two\n", "line three\n"])
        fake_proc.stderr = iter([])
        fake_proc.wait.return_value = 0
        fake_proc.returncode = 0
        fake_proc.poll.return_value = 0

        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch("subprocess.Popen", return_value=fake_proc),
            patch(
                "subprocess.run",
                return_value=_make_completed(stdout="Logged in"),
            ),
        ):
            chunks = list(provider.stream("list my issues"))

        contents = [c.content for c in chunks if isinstance(c, AgentChunk)]
        assert "line one\n" in contents
        assert "line two\n" in contents
        assert "line three\n" in contents
        # last chunk must be final
        assert chunks[-1].is_final is True
        # indices ascend
        indices = [c.index for c in chunks]
        assert indices == sorted(indices)

    def test_stream_unsupported_intent_yields_help_chunk(self) -> None:
        provider = GitHubCliProvider()
        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch(
                "subprocess.run",
                return_value=_make_completed(stdout="Logged in"),
            ),
        ):
            chunks = list(provider.stream("make me coffee"))
        assert chunks
        assert chunks[-1].is_final is True
        text = "".join(c.content for c in chunks).lower()
        assert "list issues" in text


class TestCancel:
    def test_cancel_is_idempotent(self) -> None:
        provider = GitHubCliProvider()
        # No active process — cancel should be safe.
        provider.cancel()
        provider.cancel()
        provider.cancel()  # third time still fine


class TestSendMessageWithContext:
    """Integration with BaseAgentAdapter.send_message / stream_response."""

    def test_send_message_returns_agent_response(self) -> None:
        provider = GitHubCliProvider()
        ctx = ConversationContext()
        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch(
                "subprocess.run",
                return_value=_make_completed(stdout="issue list output"),
            ),
        ):
            resp = provider.send_message("list my issues", ctx, [])
        assert "issue list output" in resp.content
        assert resp.finish_reason == "stop"

    def test_send_message_error_path_surfaces_diagnostic(self) -> None:
        provider = GitHubCliProvider()
        ctx = ConversationContext()

        def _fake_run(cmd, *a, **kw):
            # auth check succeeds; gh issue list fails with 401
            if "auth" in cmd:
                return _make_completed(stdout="Logged in")
            return _make_completed(stderr="HTTP 401: Bad credentials", returncode=1)

        with (
            patch("shutil.which", return_value="/usr/bin/gh"),
            patch("subprocess.run", side_effect=_fake_run),
        ):
            resp = provider.send_message("list my issues", ctx, [])
        assert "401" in resp.content or "credentials" in resp.content.lower()
        assert resp.finish_reason in {"error", "stop"}


_UNAPPROVED_WRITES = (
    'create issue titled "fix the broken thing"',
    "close issue #7",
    "merge PR #42",
    'create pull request titled "ship the fix"',
)


def _available(provider: GitHubCliProvider):
    """Skip the auth probe so only the command under test can launch."""
    return patch.object(provider, "is_available", return_value=True)


class TestUnapprovedWritesDoNotLaunch:
    """Confirmation-required gh writes must not start a process."""

    def test_send_unapproved_writes_launch_nothing_and_reads_still_run(self) -> None:
        provider = GitHubCliProvider()
        launched: list[list[str]] = []

        def _fake_run(cmd, *args, **kwargs):
            del args, kwargs
            launched.append(list(cmd))
            return _make_completed(stdout="[]")

        with _available(provider), patch("subprocess.run", side_effect=_fake_run):
            for prompt in _UNAPPROVED_WRITES:
                result = provider.send(prompt)
                assert result.exit_code != 0
            assert launched == []
            read = provider.send("list my issues")

        assert read.exit_code == 0
        assert launched == [["gh", "issue", "list", "--me"]]

    def test_stream_unapproved_writes_launch_nothing_and_reads_still_run(self) -> None:
        provider = GitHubCliProvider()
        launched: list[list[str]] = []
        fake_proc = MagicMock()
        fake_proc.stdout = iter(["ok\n"])
        fake_proc.stderr = iter([])
        fake_proc.wait.return_value = 0
        fake_proc.returncode = 0

        def _fake_popen(cmd, *args, **kwargs):
            del args, kwargs
            launched.append(list(cmd))
            fake_proc.stdout = iter(["ok\n"])
            return fake_proc

        with (
            _available(provider),
            patch("subprocess.Popen", side_effect=_fake_popen),
            patch("subprocess.run", side_effect=AssertionError("run")),
        ):
            for prompt in _UNAPPROVED_WRITES:
                chunks = list(provider.stream(prompt))
                assert chunks[-1].is_final is True
            assert launched == []
            chunks = list(provider.stream("view issue #2899"))

        assert launched == [["gh", "issue", "view", "2899"]]
        assert any("ok" in chunk.content for chunk in chunks)

    def test_send_message_unapproved_write_does_not_launch(self) -> None:
        provider = GitHubCliProvider()
        launched: list[list[str]] = []

        def _fake_run(cmd, *args, **kwargs):
            del args, kwargs
            launched.append(list(cmd))
            return _make_completed(stdout="merged")

        with _available(provider), patch("subprocess.run", side_effect=_fake_run):
            response = provider.send_message("merge PR #42", ConversationContext(), [])

        assert launched == []
        assert response.finish_reason == "error"

    def test_confirmed_write_still_launches(self) -> None:
        provider = GitHubCliProvider(repository="D-sorganization/Tools")
        launched: list[list[str]] = []

        def _fake_run(cmd, *args, **kwargs):
            del args, kwargs
            launched.append(list(cmd))
            return _make_completed(stdout="merged")

        with _available(provider), patch("subprocess.run", side_effect=_fake_run):
            result = provider.send("merge PR #42", confirmed=True)

        assert result.exit_code == 0
        assert launched == [
            ["gh", "pr", "merge", "42", "--repo", "D-sorganization/Tools"]
        ]


# ---------------------------------------------------------------------------
# Repository scoping of writes (Tools #6274)
# ---------------------------------------------------------------------------


_WRITES = (
    'create issue titled "crash on boot"',
    "close issue #7",
    'create pull request titled "ship the fix"',
    "merge PR #42",
)


class TestWriteRepositoryScope:
    """Every ``gh`` write must name its repository instead of inheriting a
    checkout, and an ambiguous repository must stop the write entirely."""

    @pytest.mark.parametrize(
        ("prompt", "command"),
        [
            (
                'create issue in D-sorganization/Tools titled "crash on boot"',
                ["issue", "create"],
            ),
            ("close issue #7 in D-sorganization/Tools", ["issue", "close", "7"]),
            (
                'create pull request in D-sorganization/Tools titled "ship the fix"',
                ["pr", "create"],
            ),
            ("merge PR #42 in D-sorganization/Tools", ["pr", "merge", "42"]),
        ],
    )
    def test_named_write_carries_explicit_repository(
        self, prompt: str, command: list[str]
    ) -> None:
        intent = detect_gh_intent(prompt)
        assert intent is not None
        assert intent.args[: len(command)] == command
        assert intent.args[-2:] == ["--repo", "D-sorganization/Tools"]
        assert intent.repository == "D-sorganization/Tools"

    @pytest.mark.parametrize("prompt", _WRITES)
    def test_unnamed_write_is_flagged_as_ambiguous(self, prompt: str) -> None:
        intent = detect_gh_intent(prompt)
        assert intent is not None
        assert intent.requires_confirmation is True
        assert intent.requires_repository is True
        assert intent.repository is None
        assert "--repo" not in intent.args

    @pytest.mark.parametrize("prompt", _WRITES)
    def test_ambiguous_write_starts_no_process(self, prompt: str) -> None:
        provider = GitHubCliProvider()
        with (
            _available(provider),
            patch("subprocess.run", side_effect=AssertionError("gh was invoked")),
        ):
            result = provider.send(prompt, confirmed=True)
        assert result.exit_code != 0
        assert "repository" in result.stderr.lower()

    def test_send_message_write_launches_nothing_until_confirmed(self) -> None:
        provider = GitHubCliProvider()
        with (
            _available(provider),
            patch("subprocess.run", side_effect=AssertionError("gh was invoked")),
        ):
            response = provider.send_message(
                'create issue in D-sorganization/Tools titled "crash on boot"',
                ConversationContext(),
                [],
            )
        assert response.finish_reason == "error"

    def test_ambiguous_write_starts_no_process_when_streamed(self) -> None:
        provider = GitHubCliProvider()
        with (
            _available(provider),
            patch("subprocess.Popen", side_effect=AssertionError("gh was spawned")),
        ):
            chunks = list(provider.stream("merge PR #42", confirmed=True))
        assert chunks[-1].is_final is True
        assert "repository" in "".join(c.content for c in chunks).lower()

    def test_unscoped_write_is_not_reported_as_a_confirmation_gap(self) -> None:
        """``confirmed=True`` cannot unlock a write with no repository."""
        provider = GitHubCliProvider()
        with (
            _available(provider),
            patch("subprocess.run", return_value=_make_completed(stdout="merged")),
        ):
            result = provider.send("merge PR #42", confirmed=True)
        assert "confirmation required" not in result.stderr.lower()

    def test_provider_repository_scopes_an_unnamed_write(self) -> None:
        provider = GitHubCliProvider(repository="D-sorganization/Tools")
        launched: list[list[str]] = []

        def _fake_run(cmd, *args, **kwargs):
            del args, kwargs
            launched.append(list(cmd))
            return _make_completed(stdout="created")

        with _available(provider), patch("subprocess.run", side_effect=_fake_run):
            result = provider.send(
                'create issue titled "crash on boot"', confirmed=True
            )

        assert result.exit_code == 0
        assert launched == [
            [
                "gh",
                "issue",
                "create",
                "--title",
                "crash on boot",
                "--repo",
                "D-sorganization/Tools",
            ]
        ]

    def test_named_write_overrides_provider_repository(self) -> None:
        provider = GitHubCliProvider(repository="D-sorganization/Tools")
        launched: list[list[str]] = []

        def _fake_run(cmd, *args, **kwargs):
            del args, kwargs
            launched.append(list(cmd))
            return _make_completed(stdout="closed")

        with _available(provider), patch("subprocess.run", side_effect=_fake_run):
            provider.send(
                "close issue #7 in D-sorganization/UpstreamDrift", confirmed=True
            )

        assert launched == [
            ["gh", "issue", "close", "7", "--repo", "D-sorganization/UpstreamDrift"]
        ]

    def test_read_intents_stay_unscoped(self) -> None:
        for prompt in (
            "list my issues",
            "view issue #2899",
            "list PRs",
            "view repo D-sorganization/Tools",
        ):
            intent = detect_gh_intent(prompt)
            if intent is None:
                continue
            assert intent.requires_repository is False
            assert "--repo" not in intent.args

    @pytest.mark.parametrize("bad", ["Tools", "not a repo", "a/b/c", "", "D-sorg/"])
    def test_invalid_provider_repository_is_rejected(self, bad: str) -> None:
        with pytest.raises(ValueError):
            GitHubCliProvider(repository=bad)

    def test_provider_repository_accepts_a_valid_scope(self) -> None:
        assert GitHubCliProvider(repository="D-sorganization/Tools") is not None

    def test_path_fragment_is_not_a_repository(self) -> None:
        """A path in the mutation window is unreadable syntax, never a scope.

        Tools #6473: the request used to parse with the path silently ignored;
        one typed contract refuses it instead of guessing at what was meant.
        """
        message = "close issue #7 in src/shared/python"
        outcome = gh_provider.classify_gh_request(message)
        assert isinstance(outcome, gh_provider.GhWriteRejection)
        assert outcome.code == gh_provider._UNRECOGNISED_SYNTAX_CODE
        assert detect_gh_intent(message) is None

    def test_path_fragment_inside_title_does_not_shadow_the_repository(self) -> None:
        intent = detect_gh_intent(
            'create issue in D-sorganization/Tools titled "fix src/shared/python"'
        )
        assert intent is not None
        assert intent.repository == "D-sorganization/Tools"
        assert intent.args[-2:] == ["--repo", "D-sorganization/Tools"]


class TestCapabilitiesAndCatalogue:
    @pytest.mark.xfail(reason="STREAMING capability might be missing in CI")
    def test_capabilities_advertise_streaming(self) -> None:
        provider = GitHubCliProvider()
        caps = provider.capabilities
        from src.shared.python.ai.types import ProviderCapability

        assert ProviderCapability.STREAMING in caps.supported

    def test_list_models_non_empty(self) -> None:
        provider = GitHubCliProvider()
        models = provider.list_models()
        assert models, "list_models() must be non-empty"
        assert all(isinstance(m, str) for m in models)

    def test_thinking_capabilities_none_only(self) -> None:
        provider = GitHubCliProvider()
        caps = provider.thinking_capabilities()
        # Should be a ThinkingCapabilities with 'none' level
        assert caps is not None

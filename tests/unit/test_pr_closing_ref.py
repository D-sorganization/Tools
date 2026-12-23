"""Report-only PR body lint, vendored from Repository_Management (RM #2427).

Contract pins: inputs come from the event payload file, the machine-readable
result is a fixed code line, and skip/warn/error carry distinct exit codes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from shared_scripts import pr_closing_ref as lint

pytestmark = pytest.mark.unit

_METADATA_ENV = (
    "GITHUB_REPOSITORY",
    "PR_TITLE",
    "PR_BODY_JSON",
    "PR_NUMBER",
    "PR_LABELS_JSON",
    "PR_AUTHOR",
)
_WORKFLOW_ENV = ("GITHUB_EVENT_PATH", "GITHUB_EVENT_NAME", "GITHUB_STEP_SUMMARY")
RunFn = Callable[..., tuple[int, str]]


def _event_payload(**pull: object) -> dict[str, Any]:
    return {
        "repository": {"full_name": "o/r"},
        "pull_request": {
            "number": 9,
            "title": "feat: x",
            "body": "",
            "labels": [],
            "user": {"login": "someone"},
            **pull,
        },
    }


def write_event(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "event.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> RunFn:
    """Run ``main`` with a clean env; return ``(exit code, stdout)``."""

    def _run(
        event: Path | None = None,
        *argv: str,
        **env: str,
    ) -> tuple[int, str]:
        for key in _METADATA_ENV + _WORKFLOW_ENV:
            monkeypatch.delenv(key, raising=False)
        if event is not None:
            monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        code = lint.main(list(argv))
        return code, capsys.readouterr().out

    return _run


def test_valid_body_is_ok_with_exit_0(run: RunFn, tmp_path: Path) -> None:
    event = write_event(tmp_path, _event_payload(body="Summary\n\nCloses #12\n"))
    assert run(event) == (0, "PR_BODY_LINT=OK\n")


def test_policy_findings_warn_with_exit_1(run: RunFn, tmp_path: Path) -> None:
    event = write_event(tmp_path, _event_payload(body="Closes #1\n\nFixes #2\n"))
    code, out = run(event)
    assert code == 1
    assert "PR_BODY_LINT=WARN codes=multiple_closing_lines\n" in out
    assert "::warning::expected exactly one closing line, found 2" in out
    assert "::error::" not in out


def test_every_reference_is_reported_with_fixed_codes(
    run: RunFn, tmp_path: Path
) -> None:
    event = write_event(
        tmp_path, _event_payload(body="Closes other/repo#5\n\nCloses #9")
    )
    code, out = run(event)
    assert code == 1
    assert (
        "PR_BODY_LINT=WARN codes=multiple_closing_lines,foreign_repo,self_reference\n"
        in out
    )


def test_exempt_label_is_a_typed_skip(run: RunFn, tmp_path: Path) -> None:
    event = write_event(tmp_path, _event_payload(labels=[{"name": "roadmap"}]))
    code, out = run(event)
    assert code == 0
    assert "PR_BODY_LINT=SKIP reason=exempt_label\n" in out


def test_merge_group_is_a_typed_skip(run: RunFn, tmp_path: Path) -> None:
    event = write_event(tmp_path, {"merge_group": {"head_sha": "abc"}})
    code, out = run(event)
    assert code == 0
    assert "PR_BODY_LINT=SKIP reason=merge_group\n" in out


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({}, "metadata_invalid"),
        ({"repository": {"full_name": "no-slash"}}, "metadata_invalid"),
        (
            {
                "repository": {"full_name": "o/r"},
                "pull_request": {"number": True},
            },
            "metadata_invalid",
        ),
        (
            {
                "repository": {"full_name": "o/r"},
                "pull_request": {
                    "number": 9,
                    "title": "feat: x",
                    "body": "",
                    "labels": ["not-an-object"],
                    "user": {"login": "someone"},
                },
            },
            "metadata_invalid",
        ),
    ],
)
def test_bad_metadata_is_a_tool_error_not_a_skip(
    run: RunFn, tmp_path: Path, payload: dict[str, Any], reason: str
) -> None:
    code, out = run(write_event(tmp_path, payload))
    assert code == 2
    assert f"PR_BODY_LINT=ERROR reason={reason}\n" in out
    assert "PR_BODY_LINT=SKIP" not in out
    assert "::error::" in out


def test_missing_event_path_is_a_tool_error(run: RunFn) -> None:
    code, out = run()
    assert code == 2
    assert "PR_BODY_LINT=ERROR reason=event_missing\n" in out


def test_unreadable_event_file_is_a_tool_error(run: RunFn, tmp_path: Path) -> None:
    code, out = run(tmp_path / "absent.json")
    assert code == 2
    assert "PR_BODY_LINT=ERROR reason=event_unreadable\n" in out


@pytest.mark.parametrize("raw", ["{broken", "[]", '"text"'])
def test_malformed_event_file_is_a_tool_error(
    run: RunFn, tmp_path: Path, raw: str
) -> None:
    path = tmp_path / "event.json"
    path.write_text(raw, encoding="utf-8")
    code, out = run(path)
    assert code == 2
    assert "PR_BODY_LINT=ERROR reason=event_invalid\n" in out


def test_non_utf8_event_file_is_a_typed_encoding_error(
    run: RunFn, tmp_path: Path
) -> None:
    """A non-UTF8 payload is its own failure code, never a traceback."""
    path = tmp_path / "event.json"
    path.write_bytes(b'{"pull_request": {"title": "\xff\xfe"}}')
    code, out = run(path)
    assert code == 2
    assert "PR_BODY_LINT=ERROR reason=event_encoding\n" in out
    assert "Traceback" not in out


def test_foreign_repo_annotation_never_echoes_the_contributor_repo(
    run: RunFn, tmp_path: Path
) -> None:
    marker = "TARGET-REPO-7"
    summary = tmp_path / "summary.md"
    event = write_event(tmp_path, _event_payload(body=f"Closes {marker}/r#5"))
    code, out = run(event, GITHUB_STEP_SUMMARY=str(summary))
    assert code == 1
    assert "PR_BODY_LINT=WARN codes=foreign_repo\n" in out
    assert marker not in out
    assert marker not in summary.read_text(encoding="utf-8")


@pytest.mark.parametrize("target", ["o/Repository_Management", "O/R", "O/other"])
def test_org_qualified_closing_reference_is_accepted_end_to_end(
    run: RunFn, tmp_path: Path, target: str
) -> None:
    """#6443 allows org-qualified issues; number 9 elsewhere is not this PR."""
    number = 5 if target == "O/R" else 9
    event = write_event(tmp_path, _event_payload(body=f"Closes {target}#{number}"))
    code, out = run(event)
    assert code == 0
    assert "PR_BODY_LINT=OK\n" in out


def test_same_repo_self_reference_ignores_repo_name_case() -> None:
    findings = lint.validate_closing_reference("Closes O/R#9", repo="o/r", pr_number=9)
    assert [finding.code for finding in findings] == [lint.FindingCode.SELF_REFERENCE]


def test_parser_rejection_annotation_is_a_fixed_message(
    run: RunFn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The metadata_invalid annotation is a bounded sentence, not exception text."""
    marker = "LEAKED-EXCEPTION-TEXT"

    def boom(*_args: object, **_kwargs: object) -> object:
        raise ValueError(f"{marker}: title must not be blank")

    monkeypatch.setattr(lint, "evaluate_closes_link", boom)
    event = write_event(tmp_path, _event_payload(body="Closes #1"))
    code, out = run(event)
    assert code == 2
    assert "PR_BODY_LINT=ERROR reason=metadata_invalid\n" in out
    assert "::error::closes-link parser rejected metadata" in out
    assert marker not in out


def test_closes_link_annotation_uses_a_fixed_message(
    run: RunFn, tmp_path: Path
) -> None:
    event = write_event(tmp_path, _event_payload(title="feat: x", body="Refs #12"))
    code, out = run(event)
    assert code == 1
    assert "PR_BODY_LINT=WARN codes=closes_link\n" in out
    warnings = [line for line in out.splitlines() if line.startswith("::warning::")]
    assert warnings == [
        "::warning::closes-link check failed: Refs-only closing reference for a "
        "feat/fix PR needs the closes-waiver label"
    ]


def test_contract_version_flag_prints_the_fixed_line(run: RunFn) -> None:
    assert run(None, "--contract-version") == (0, "PR_BODY_LINT_CONTRACT=2\n")


def test_exit_codes_keep_the_three_outcomes_distinct() -> None:
    ok = lint.EXIT_CODES[lint.Outcome.OK]
    skip = lint.EXIT_CODES[lint.Outcome.SKIP]
    warn = lint.EXIT_CODES[lint.Outcome.WARN]
    error = lint.EXIT_CODES[lint.Outcome.ERROR]
    assert (ok, skip, warn, error) == (0, 0, 1, 2)
    assert warn != ok  # a warning never reads as success
    assert error not in (skip, warn)  # a tool error never reads as a skip


def test_status_line_carries_only_fixed_codes(run: RunFn, tmp_path: Path) -> None:
    event = write_event(
        tmp_path, _event_payload(body="Closes x/y#3\n\nCloses #9\n\nFixes #2")
    )
    _, out = run(event)
    status = [line for line in out.splitlines() if line.startswith("PR_BODY_LINT=")]
    assert len(status) == 1
    assert re.fullmatch(r"PR_BODY_LINT=WARN codes=[a-z_,]+", status[0])


def test_contributor_metadata_is_never_echoed(run: RunFn, tmp_path: Path) -> None:
    marker = "SECRET-MARKER-42"
    event = write_event(
        tmp_path,
        _event_payload(
            title=f"feat: {marker}",
            body=f"{marker}\n\nCloses #12",
            user={"login": marker},
        ),
    )
    code, out = run(event)
    assert code == 0
    assert marker not in out


def test_metadata_env_vars_are_ignored(run: RunFn, tmp_path: Path) -> None:
    event = write_event(tmp_path, _event_payload(title="chore: x", body="ok"))
    code, out = run(
        event,
        PR_TITLE="feat: leaked",
        PR_BODY_JSON='"Closes #1\\n\\nFixes #2"',
        PR_NUMBER="9",
        PR_LABELS_JSON='["roadmap"]',
        PR_AUTHOR="leaked",
        GITHUB_REPOSITORY="leaked/leaked",
    )
    assert (code, out) == (0, "PR_BODY_LINT=OK\n")


def test_summary_mirrors_findings_when_available(run: RunFn, tmp_path: Path) -> None:
    summary = tmp_path / "summary.md"
    event = write_event(tmp_path, _event_payload(body="Closes #1\n\nFixes #2"))
    assert run(event, GITHUB_STEP_SUMMARY=str(summary))[0] == 1
    assert "exactly one closing line" in summary.read_text(encoding="utf-8")


def test_annotation_escaping() -> None:
    assert lint.escape_annotation("a\nb\r%") == "a%0Ab%0D%25"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("Closes #9", lint.FindingCode.SELF_REFERENCE),
        ("Closes x/y#3", lint.FindingCode.FOREIGN_REPO),
        ("Closes #1\n\nFixes #2", lint.FindingCode.MULTIPLE_CLOSING_LINES),
        ("Closes #12\\nmore", lint.FindingCode.LITERAL_BACKSLASH_N),
    ],
)
def test_validate_flags_bad_references(body: str, expected: str) -> None:
    findings = lint.validate_closing_reference(body, repo="o/r", pr_number=9)
    assert expected in {finding.code for finding in findings}


def test_multiple_closing_lines_still_report_self_and_foreign_refs() -> None:
    """The count finding must not short-circuit the per-reference findings."""
    findings = lint.validate_closing_reference(
        "Closes other/repo#5\n\nCloses #9", repo="o/r", pr_number=9
    )
    codes = {finding.code for finding in findings}
    assert {
        lint.FindingCode.MULTIPLE_CLOSING_LINES,
        lint.FindingCode.SELF_REFERENCE,
        lint.FindingCode.FOREIGN_REPO,
    } <= codes


def test_validate_accepts_single_closing_line_and_refs_prose() -> None:
    for body in ("Closes #12", "Refs o/r#12", "Summary only"):
        assert lint.validate_closing_reference(body, repo="o/r", pr_number=9) == []


@pytest.mark.parametrize(
    "number",
    [
        True,
        9.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        "9",
        None,
        0,
        -1,
        2_147_483_648,
    ],
)
def test_out_of_range_or_non_integer_number_is_a_tool_error(
    run: RunFn, tmp_path: Path, number: object
) -> None:
    event = write_event(tmp_path, _event_payload(number=number, body="Closes #1"))
    code, out = run(event)
    assert code == 2
    assert "PR_BODY_LINT=ERROR reason=metadata_invalid\n" in out


@pytest.mark.parametrize(
    "body",
    [
        "Closes #" + "9" * 5000,
        "Closes #2147483648",
        "Closes #0",
        "Closes other/repo#" + "9" * 5000,
    ],
)
def test_out_of_range_closing_numbers_do_not_crash_or_match(body: str) -> None:
    """GitHub numbers are bounded int32; oversized digits must not reach int()."""
    assert lint.parse_closing_references(body) == []
    assert lint.validate_closing_reference(body, repo="o/r", pr_number=9) == []


def test_huge_closing_digits_in_event_are_typed_not_a_traceback(
    run: RunFn, tmp_path: Path
) -> None:
    event = write_event(tmp_path, _event_payload(body="Closes #" + "9" * 5000))
    code, out = run(event)
    assert code == 1  # feat title without a bounded Closes ref warns
    assert "PR_BODY_LINT=WARN codes=closes_link\n" in out
    assert "Traceback" not in out

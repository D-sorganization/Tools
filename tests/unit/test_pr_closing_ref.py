"""Report-only PR body lint, vendored from Repository_Management (RM #2427)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from shared_scripts import pr_closing_ref as lint

pytestmark = pytest.mark.unit

_ENV: tuple[str, ...] = (
    *("GITHUB_REPOSITORY", "GITHUB_EVENT_NAME", "GH_TOKEN", "GITHUB_TOKEN"),
    *(
        "PR_TITLE",
        "PR_BODY_JSON",
        "PR_NUMBER",
        "PR_LABELS_JSON",
        "PR_AUTHOR",
        "GITHUB_STEP_SUMMARY",
    ),
)
RunFn = Callable[..., tuple[int, str]]


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> RunFn:
    """Run ``main`` with a clean env plus overrides; return ``(code, stdout)``."""

    def _run(**env: str) -> tuple[int, str]:
        for key in _ENV:
            monkeypatch.delenv(key, raising=False)
        defaults = {"GITHUB_REPOSITORY": "o/r", "PR_NUMBER": "9"}
        for key, value in {**defaults, **env}.items():
            monkeypatch.setenv(key, value)
        return lint.main([]), capsys.readouterr().out

    return _run


def _body(text: str) -> str:
    return json.dumps(text)


def test_valid_body_is_silent(run: RunFn) -> None:
    code, out = run(PR_TITLE="feat: x", PR_BODY_JSON=_body("Summary\n\nCloses #12\n"))
    assert (code, out) == (0, "")


def test_malformed_body_warns_and_never_fails(run: RunFn) -> None:
    code, out = run(PR_TITLE="feat: x", PR_BODY_JSON=_body("Closes #1\n\nFixes #2\n"))
    assert code == 0
    assert "::warning::expected exactly one closing line, found 2" in out
    assert "::error" not in out


def test_missing_link_warns_and_waiver_label_is_honoured(run: RunFn) -> None:
    env = {"PR_TITLE": "feat: x", "PR_BODY_JSON": _body("did stuff")}
    code, out = run(**env)
    assert code == 0
    assert "::warning::closes-link check:" in out
    assert run(**env, PR_LABELS_JSON='["closes-waiver"]') == (0, "")


@pytest.mark.parametrize(
    "env",
    [{"PR_LABELS_JSON": '["roadmap"]'}, {"GITHUB_EVENT_NAME": "merge_group"}],
)
def test_exempt_label_and_merge_group_skip(run: RunFn, env: dict[str, str]) -> None:
    assert run(PR_BODY_JSON=_body("Closes #1\n\nFixes #2\n"), **env) == (0, "")


@pytest.mark.parametrize(
    "env",
    [
        {"GITHUB_REPOSITORY": "no-slash"},
        {"PR_NUMBER": "not-a-number"},
        {"PR_BODY_JSON": "{broken"},
        {"PR_LABELS_JSON": "{broken"},
    ],
)
def test_bad_environment_warns_instead_of_failing(
    run: RunFn, env: dict[str, str]
) -> None:
    code, out = run(**env)
    assert code == 0
    assert "::warning::pr-body-lint skipped" in out


def test_findings_are_mirrored_into_the_job_summary(run: RunFn, tmp_path: Path) -> None:
    summary = tmp_path / "summary.md"
    body = _body("Closes #1\n\nFixes #2")
    assert run(PR_BODY_JSON=body, GITHUB_STEP_SUMMARY=str(summary))[0] == 0
    assert "exactly one closing line" in summary.read_text(encoding="utf-8")


def test_annotation_escaping() -> None:
    assert lint.escape_annotation("a\nb\r%") == "a%0Ab%0D%25"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("Closes #9", "itself"),
        ("Closes x/y#3", "expected o/r"),
        ("Closes #1\n\nFixes #2", "exactly one"),
        ("Closes #12\\nmore", "literal"),
    ],
)
def test_validate_flags_bad_references(body: str, expected: str) -> None:
    findings = lint.validate_closing_reference(body, repo="o/r", pr_number=9)
    assert any(expected in finding for finding in findings)


def test_multiple_closing_lines_still_report_self_and_foreign_refs() -> None:
    """The count finding must not short-circuit the per-reference findings."""
    findings = lint.validate_closing_reference(
        "Closes other/repo#5\n\nCloses #9", repo="o/r", pr_number=9
    )
    assert any("exactly one" in finding for finding in findings)
    assert any("itself" in finding for finding in findings)
    assert any("other/repo" in finding for finding in findings)


def test_validate_accepts_single_closing_line_and_refs_prose() -> None:
    for body in ("Closes #12", "Refs o/r#12", "Summary only"):
        assert lint.validate_closing_reference(body, repo="o/r", pr_number=9) == []

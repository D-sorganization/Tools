"""scripts/pre_pr.py runs the CI-parity diff-scoped mypy delta (RM#3293).

The pre-push hook must flag only what CI flags: files changed relative to the
merge base with origin/main, checked without --follow-imports=skip and with the
CI platform pinned so a Windows host agrees with the Linux CI runner.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import pre_pr


def _git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """A real git repo on main with origin/main resolved to the first commit."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "lane@example.invalid")
    _git(root, "config", "user.name", "lane")
    src = root / "src" / "pkg"
    src.mkdir(parents=True)
    (src / "base.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "seed")
    _git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    return root


def _commit_on(
    root: Path, branch: str, relpath: str, text: str, *, new: bool = False
) -> None:
    _git(root, "checkout", "-q", *(("-b",) if new else ()), branch)
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", f"touch {relpath}")


class _MypyRunner:
    """Captures mypy invocations instead of executing them."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pre_pr, "_mypy_available", lambda: True)
        monkeypatch.setattr(
            pre_pr,
            "_run",
            lambda cmd, root, env=None: (
                self.calls.append((list(cmd), dict(env or {}))) or 0
            ),
        )

    @property
    def commands(self) -> list[list[str]]:
        return [cmd for cmd, _env in self.calls]


def test_untouched_main_merge_checks_nothing(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Merging green main without touching src passes with zero mypy runs."""
    _git(repo, "checkout", "-q", "main")
    _commit_on(repo, "main", "docs/new.md", "# arrived on main\n")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _commit_on(repo, "feature", "notes.md", "branch note, no python\n", new=True)
    _git(repo, "merge", "-q", "--no-edit", "origin/main")
    runner = _MypyRunner()
    runner.install(monkeypatch)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 0
    assert runner.commands == []


def test_branch_src_file_is_checked_with_ci_flags(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A branch-owned src file lands in scope with CI's flags, never skip."""
    _commit_on(repo, "feature", "src/pkg/widget.py", "X: int = 1\n", new=True)
    runner = _MypyRunner()
    runner.install(monkeypatch)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 0
    assert len(runner.commands) == 1
    cmd = runner.commands[0]
    joined = " ".join(cmd)
    assert "src/pkg/widget.py" in joined
    assert "--follow-imports=silent" in joined
    assert "--follow-imports=skip" not in joined
    assert "--ignore-missing-imports" in joined
    assert f"--platform={pre_pr.CI_PLATFORM}" in joined
    assert runner.calls[0][1].get("MYPYPATH") == os.pathsep.join(
        ("src", "src/python/src")
    )


def test_merged_main_files_stay_out_of_scope(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the branch's own diff is checked, not files arriving from main."""
    _git(repo, "checkout", "-q", "main")
    _commit_on(repo, "main", "src/pkg/latecomer.py", "Y: int = 2\n")
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _commit_on(repo, "feature", "src/pkg/widget.py", "X: int = 1\n", new=True)
    _git(repo, "merge", "-q", "--no-edit", "origin/main")
    runner = _MypyRunner()
    runner.install(monkeypatch)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 0
    assert len(runner.commands) == 1
    joined = " ".join(runner.commands[0])
    assert "src/pkg/widget.py" in joined
    assert "latecomer" not in joined


def test_missing_origin_main_fails_closed_with_fetch_hint(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(repo, "update-ref", "-d", "refs/remotes/origin/main")
    runner = _MypyRunner()
    runner.install(monkeypatch)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 1
    assert "git fetch" in capsys.readouterr().err
    assert runner.commands == []


def test_no_merge_base_fails_closed(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An orphan branch (no common ancestor) refuses instead of checking all."""
    _git(repo, "checkout", "-q", "--orphan", "fresh")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "unrelated history")
    runner = _MypyRunner()
    runner.install(monkeypatch)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 1
    assert "merge base" in capsys.readouterr().err
    assert runner.commands == []


def test_detached_head_resolves_scope(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _commit_on(repo, "feature", "src/pkg/widget.py", "X: int = 1\n", new=True)
    head = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "checkout", "-q", "--detach", head)
    runner = _MypyRunner()
    runner.install(monkeypatch)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 0
    assert len(runner.commands) == 1
    assert "src/pkg/widget.py" in " ".join(runner.commands[0])


def test_pyproject_platform_is_respected(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit platform in [tool.mypy] wins over the CI pin."""
    _commit_on(repo, "feature", "src/pkg/widget.py", "X: int = 1\n", new=True)
    (repo / "pyproject.toml").write_text(
        '[tool.mypy]\nplatform = "darwin"\n', encoding="utf-8"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "pin platform in config")
    runner = _MypyRunner()
    runner.install(monkeypatch)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 0
    assert len(runner.commands) == 1
    joined = " ".join(runner.commands[0])
    assert "--platform" not in joined


def test_tests_and_legacy_dirs_stay_out_of_scope(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _commit_on(
        repo, "feature", "tests/test_widget.py", "def t() -> None: ...\n", new=True
    )
    _commit_on(
        repo,
        "feature",
        "src/shared/python/model_generation/tests/test_physics_validation.py",
        "def p() -> None: ...\n",
    )
    _commit_on(repo, "feature", "src/electrode_advisor/legacy.py", "Z: int = 3\n")
    runner = _MypyRunner()
    runner.install(monkeypatch)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 0
    assert runner.commands == []


def test_git_diff_failure_raises_instead_of_empty_scope(repo: Path) -> None:
    """A failed git diff is unknown scope, not an empty (passing) scope."""
    with pytest.raises(RuntimeError, match="git diff failed"):
        pre_pr.changed_python_files("0" * 40, repo)


def test_mypy_delta_fails_closed_when_diff_scope_unknown(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_mypy_delta must not exit 0 when the changed-file scope is unknown."""

    def broken_diff(_base_sha: str, _root: Path) -> tuple[list[str], list[str]]:
        raise RuntimeError("git diff failed: unknown revision")

    monkeypatch.setattr(pre_pr, "changed_python_files", broken_diff)
    assert pre_pr.run_mypy_delta(repo, "origin/main") == 1
    assert "git diff failed" in capsys.readouterr().err


def test_mypy_only_runs_exactly_the_mypy_delta(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hook mode skips conflict scan, policy and ruff (other hooks own those)."""
    seen: dict[str, int] = {}
    monkeypatch.setattr(
        pre_pr,
        "run_conflict_marker_check",
        lambda _root: seen.__setitem__("markers", 1) or 0,
    )
    monkeypatch.setattr(
        pre_pr, "_run_policy", lambda _root, _base: seen.__setitem__("policy", 1) or 0
    )

    def fake_delta(root: Path, base_ref: str) -> int:
        seen["mypy"] = 1
        return 0

    monkeypatch.setattr(pre_pr, "run_mypy_delta", fake_delta)
    assert pre_pr.main(["--repository-root", str(repo), "--mypy-only"]) == 0
    assert seen == {"mypy": 1}

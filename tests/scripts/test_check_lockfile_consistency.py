"""Tests for scripts/check_lockfile_consistency.py (RM#3193 Phase 0 audit).

Regression coverage for the dependency supply-chain contract: the committed
lockfiles must stay internally consistent, agree with the declarations they
lock, and never name a non-registry (VCS/direct-URL/editable) source.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_lockfile_consistency import (
    LockfileAuditError,
    main,
    run_audit,
)

ROOT = Path(__file__).resolve().parents[2]

_ROOT_PKG_TAIL = 'source = {editable = "."}\n'


def _write(repo: Path, name: str, body: str) -> None:
    repo.joinpath(name).write_text(body, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A minimal repo whose declarations and locks are fully consistent."""
    _write(
        tmp_path,
        "pyproject.toml",
        '[project]\nname = "widget-lib"\nversion = "1.0.0"\n'
        'dependencies = ["numpy>=1.24.0"]\n'
        'optional-dependencies = {test = ["pytest>=7.0"]}\n',
    )
    _write(
        tmp_path,
        "uv.lock",
        "version = 1\nrevision = 3\n\n"
        '[[package]]\nname = "numpy"\nversion = "2.3.5"\n'
        'source = {registry = "https://pypi.org/simple"}\n\n'
        '[[package]]\nname = "pytest"\nversion = "8.0.0"\n'
        'source = {registry = "https://pypi.org/simple"}\n\n'
        '[[package]]\nname = "widget-lib"\nversion = "1.0.0"\n'
        + _ROOT_PKG_TAIL
        + "[package.metadata]\n"
        "requires-dist = ["
        '{name = "numpy", specifier = ">=1.24.0"}, '
        '{name = "pytest", marker = "extra == \'test\'", '
        'specifier = ">=7.0"}]\n'
        'provides-extras = ["test"]\n',
    )
    _write(tmp_path, "requirements.txt", "numpy>=1.26.0,<3.0\n")
    _write(tmp_path, "requirements-lock.txt", "# comment\nnumpy==2.0.0\n")
    _write(tmp_path, "requirements-rate-pyqt.txt", "numpy==2.0.0\n")
    _write(tmp_path, "requirements-heavy.txt", "numpy>=1.24.0\n")
    return tmp_path


def test_consistent_repo_passes(repo: Path) -> None:
    assert run_audit(repo) == []
    assert main(["--root", str(repo)]) == 0


def test_lock_range_pin_is_rejected(repo: Path) -> None:
    _write(repo, "requirements-lock.txt", "numpy>=2.0.0\n")
    problems = [str(v) for v in run_audit(repo)]
    assert any("exact" in p and "numpy" in p for p in problems)
    assert main(["--root", str(repo)]) == 1


def test_lock_pin_outside_declared_range_is_rejected(repo: Path) -> None:
    # Mirrors Tools #4014: the lock contradicting the file it locks.
    _write(repo, "requirements.txt", "numpy>=3.0\n")
    problems = [str(v) for v in run_audit(repo)]
    assert any("numpy" in p and "2.0.0" in p for p in problems)


def test_duplicate_lock_names_are_rejected(repo: Path) -> None:
    _write(repo, "requirements-lock.txt", "numpy==2.0.0\nnumpy==2.1.0\n")
    problems = [str(v) for v in run_audit(repo)]
    assert any("duplicate" in p.lower() and "numpy" in p for p in problems)


def test_vcs_direct_and_editable_sources_are_rejected(repo: Path) -> None:
    _write(
        repo,
        "requirements.txt",
        "numpy>=1.26.0,<3.0\n"
        "helper @ git+https://github.com/example/helper.git\n"
        "local @ https://example.com/pkg.whl\n"
        "-e ../sibling\n",
    )
    problems = [str(v) for v in run_audit(repo)]
    assert sum("registry" in p for p in problems) >= 3


def test_unpinned_requirement_is_rejected(repo: Path) -> None:
    _write(repo, "requirements.txt", "numpy>=1.26.0,<3.0\nrequests\n")
    problems = [str(v) for v in run_audit(repo)]
    assert any("requests" in p and "specifier" in p for p in problems)


def test_cross_lock_pin_conflict_is_rejected(repo: Path) -> None:
    # requirements-rate-pyqt.txt documents that it mirrors the CI lock.
    _write(repo, "requirements-rate-pyqt.txt", "numpy==2.1.0\n")
    problems = [str(v) for v in run_audit(repo)]
    assert any("numpy" in p and "rate" in p for p in problems)


def test_stale_uv_lock_declaration_is_rejected(repo: Path) -> None:
    _write(
        repo,
        "pyproject.toml",
        '[project]\nname = "widget-lib"\nversion = "1.0.0"\n'
        'dependencies = ["numpy>=1.24.0", "pandas>=2.0"]\n'
        'optional-dependencies = {test = ["pytest>=7.0"]}\n',
    )
    problems = [str(v) for v in run_audit(repo)]
    assert any("uv.lock" in p and "pandas" in p for p in problems)


def test_uv_lock_unsatisfied_resolution_is_rejected(repo: Path) -> None:
    _write(
        repo,
        "uv.lock",
        "version = 1\nrevision = 3\n\n"
        '[[package]]\nname = "numpy"\nversion = "1.0.0"\n'
        'source = {registry = "https://pypi.org/simple"}\n\n'
        '[[package]]\nname = "pytest"\nversion = "8.0.0"\n'
        'source = {registry = "https://pypi.org/simple"}\n\n'
        '[[package]]\nname = "widget-lib"\nversion = "1.0.0"\n'
        + _ROOT_PKG_TAIL
        + "[package.metadata]\n"
        "requires-dist = ["
        '{name = "numpy", specifier = ">=1.24.0"}, '
        '{name = "pytest", marker = "extra == \'test\'", '
        'specifier = ">=7.0"}]\n'
        'provides-extras = ["test"]\n',
    )
    problems = [str(v) for v in run_audit(repo)]
    assert any("numpy" in p and "1.0.0" in p for p in problems)


def test_missing_uv_lock_fails_closed(repo: Path) -> None:
    repo.joinpath("uv.lock").unlink()
    with pytest.raises(LockfileAuditError):
        run_audit(repo)
    assert main(["--root", str(repo)]) == 1


def test_shipped_tools_lockfiles_are_consistent() -> None:
    """Regression gate: the real repo must pass its own dependency audit."""
    violations = run_audit(ROOT)
    assert not violations, "\n".join(str(v) for v in violations)


_DOC_PATH = ROOT / "docs" / "development" / "DEPENDENCIES.md"
_DOC_COMMAND_RE = re.compile(r"`([^`]+check_lockfile_consistency[^`]*)`")


def test_documented_invocation_actually_runs() -> None:
    """The command DEPENDENCIES.md tells contributors to run must exit 0.

    The audit imports its siblings as ``scripts.*``, so the file form dies on
    ``ModuleNotFoundError: No module named 'scripts'``; only the ``-m`` form
    puts the repository root on the import path.
    """
    mentioned = _DOC_COMMAND_RE.findall(_DOC_PATH.read_text(encoding="utf-8"))
    tails = [
        parts[1:] for parts in (cmd.split() for cmd in mentioned) if len(parts) > 1
    ]
    assert tails, "DEPENDENCIES.md no longer documents a runnable audit invocation"
    for tail in tails:
        result = subprocess.run(
            [sys.executable, *tail],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"{' '.join(tail)!r} failed:\n{result.stderr}"

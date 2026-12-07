"""Tests for scripts/check_lockfile_consistency.py (RM#3193 Phase 0 audit).

Regression coverage for the dependency supply-chain contract: the committed
lockfiles must stay internally consistent, agree with the declarations they
lock, and never name a non-registry (VCS/direct-URL/editable) source.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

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


# Lowest release that clears every advisory reported against the version this
# repository locked before RM#3193 Phase 0. Keyed by normalized name.
_ADVISORY_FLOORS = {
    "certifi": ("2026.10.18", "CVE-2026-144304"),
    "filelock": ("4.3.0", "CVE-2026-112940"),
    "mcp": ("1.30.0", "CVE-2026-115563"),
    "pillow": ("13.0.0", "CVE-2026-112398"),
    "pypdf": ("6.21.4", "CVE-2026-119203"),
    "setuptools": ("84.1.0", "GHSA-xmj3-9gf7-h52w"),
    "tornado": ("6.6.1", "CVE-2026-126347"),
}
_PIN_RE = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)\s*==\s*(?P<version>[^\s;#]+)")


def _pins_above_floors(pins: dict[str, str], artifact: str) -> list[str]:
    """Return ``artifact`` pins that sit below their patched advisory floor."""
    stale: list[str] = []
    for name, version in sorted(pins.items()):
        floor = _ADVISORY_FLOORS.get(name)
        if floor is None:
            continue
        required, advisory = floor
        if Version(version) < Version(required):
            stale.append(f"{artifact}: {name}=={version} < {required} ({advisory})")
    return stale


def _requirements_lock_pins() -> dict[str, str]:
    text = (ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
    pins: dict[str, str] = {}
    for raw in text.splitlines():
        match = _PIN_RE.match(raw.split("#")[0].strip())
        if match:
            pins.setdefault(match["name"].lower().replace("_", "-"), match["version"])
    return pins


def _uv_lock_pins() -> dict[str, str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    pins: dict[str, str] = {}
    for package in lock["package"]:
        name = str(package.get("name", "")).lower().replace("_", "-")
        version = str(package.get("version", ""))
        if name and version:
            # Keep the lowest fork: that is the release a resolve may install.
            known = pins.get(name)
            if known is None or Version(version) < Version(known):
                pins[name] = version
    return pins


def test_requirements_lock_meets_advisory_floors() -> None:
    """CI audits ``requirements.txt`` only, so this exact pin file is unguarded.

    It floated behind the advisory patches while ``pypdf>=6.21.1`` in the
    declared file already resolved to a patched release.
    """
    stale = _pins_above_floors(_requirements_lock_pins(), "requirements-lock.txt")
    assert not stale, "\n".join(stale)


def test_uv_lock_meets_advisory_floors() -> None:
    """``uv.lock`` is the reproducible install set; none of it may be vulnerable."""
    stale = _pins_above_floors(_uv_lock_pins(), "uv.lock")
    assert not stale, "\n".join(stale)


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

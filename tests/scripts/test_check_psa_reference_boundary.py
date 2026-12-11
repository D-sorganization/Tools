"""Tests for scripts/check_psa_reference_boundary.py (Tools#6321 boundary gate)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.check_psa_reference_boundary import (
    INTERNAL_REFERENCE_PREFIX,
    PUBLIC_REFERENCE_ALLOWLIST,
    boundary_offenders,
    main,
    tracked_repository_paths,
)

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git executable required"
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _track(repo: Path, *relative_paths: str) -> None:
    for relative in relative_paths:
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"{relative}\n", encoding="utf-8")
    _git(repo, "add", "--", *relative_paths)
    _git(repo, "commit", "-q", "-m", "track")


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _track(repo, "README.md", "src/pkg/module.py", "tests/test_module.py")
    return repo


def test_boundary_offenders_flags_nested_internal_reference_files() -> None:
    internal = (
        f"{INTERNAL_REFERENCE_PREFIX}PSA Control Narrative.docx",
        f"{INTERNAL_REFERENCE_PREFIX}archive/design basis.pdf",
    )
    public = (
        "src/shared/python/sidekick/process_calculators/psa_package/psa_model.py",
        "src/shared/python/sidekick/process_calculators/psa_package/References_public/notes.md",
    )

    assert boundary_offenders((*public, *internal)) == tuple(sorted(internal))


def test_boundary_offenders_honours_an_explicit_public_allowlist() -> None:
    allowed = f"{INTERNAL_REFERENCE_PREFIX}open_standard.md"

    assert boundary_offenders((allowed,)) == (allowed,)
    assert boundary_offenders((allowed,), allowlist=frozenset({allowed})) == ()


def test_tracked_repository_paths_lists_every_tracked_file(git_repo: Path) -> None:
    assert tracked_repository_paths(git_repo) == (
        "README.md",
        "src/pkg/module.py",
        "tests/test_module.py",
    )


def test_main_passes_when_no_internal_reference_is_tracked(
    git_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--root", str(git_repo)]) == 0

    assert "passed" in capsys.readouterr().out


def test_main_fails_and_names_the_internal_reference(
    git_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    offender = f"{INTERNAL_REFERENCE_PREFIX}ICR PSA Logic Summary.docx"
    _track(git_repo, offender)

    assert main(["--root", str(git_repo)]) == 1

    captured = capsys.readouterr()
    assert f"- {offender}" in captured.err
    assert "Tools_Private" in captured.err


def test_list_prints_only_paths_under_the_boundary(
    git_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    offender = f"{INTERNAL_REFERENCE_PREFIX}PSA System PFD.jpg"
    _track(git_repo, offender)

    assert main(["--root", str(git_repo), "--list"]) == 0

    assert capsys.readouterr().out.splitlines() == [offender]


def test_this_repository_tracks_no_internal_reference_documents() -> None:
    """Hygiene: the public tree must stay free of the moved PSA documents."""

    assert boundary_offenders(tracked_repository_paths(ROOT)) == ()
    assert PUBLIC_REFERENCE_ALLOWLIST == frozenset()


def test_gate_is_wired_into_pre_commit_and_topology_check() -> None:
    pre_commit = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    topology = (ROOT / "scripts" / "check_repo_topology.py").read_text(encoding="utf-8")

    assert "python scripts/check_psa_reference_boundary.py" in pre_commit
    assert "check_psa_reference_boundary" in topology

"""Tests for scripts/check_psa_reference_boundary.py (Tools#6321 boundary gate)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.check_psa_reference_boundary import (
    INTERNAL_REFERENCE_PREFIX,
    PSA_PACKAGE_REL,
    PUBLIC_REFERENCE_ALLOWLIST,
    boundary_offenders,
    check_psa_package_boundary,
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


def _seed_clean_psa_package(tmp_path: Path) -> Path:
    pkg = tmp_path / PSA_PACKAGE_REL
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "sweep_plot.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (pkg / "ui").mkdir()
    (pkg / "ui" / "icon.svg").write_text("<svg></svg>", encoding="utf-8")
    (pkg / "README.md").write_text(
        "# PSA Package\n\n![Sweep](sweep_plot.png)\n\nSee root LICENSE.\n",
        encoding="utf-8",
    )
    (pkg / "pyproject.toml").write_text(
        '[project]\nname = "psa-package"\nlicense = "MIT"\n'
        'authors = [{name = "UpstreamDrift Team"}]\n',
        encoding="utf-8",
    )
    return pkg


@pytest.mark.parametrize("directory", ["References", "references"])
def test_rejects_references_directory_case_insensitive(
    tmp_path: Path, directory: str
) -> None:
    pkg = _seed_clean_psa_package(tmp_path)
    nested = pkg / directory
    nested.mkdir()
    (nested / "note.md").write_text("x\n", encoding="utf-8")

    violations = check_psa_package_boundary(tmp_path)

    assert sum("PSA-01" in violation for violation in violations) == 1
    assert any("References" in violation for violation in violations)


def test_rejects_stray_pfd_jpg_and_office_binaries_in_package_root(
    tmp_path: Path,
) -> None:
    pkg = _seed_clean_psa_package(tmp_path)
    (pkg / "PSA System PFD.jpg").write_bytes(b"\xff\xd8\xff")
    (pkg / "Control Narrative.docx").write_bytes(b"PK\x03\x04")
    (pkg / "Design Basis for PSA Unit.pdf").write_bytes(b"%PDF-1.4")

    violations = check_psa_package_boundary(tmp_path)

    assert any("PSA-02" in v and "PSA System PFD.jpg" in v for v in violations)
    assert any("PSA-03" in v and "PSA System PFD.jpg" in v for v in violations)
    assert any("PSA-02" in v and "Control Narrative.docx" in v for v in violations)
    assert any(
        "PSA-03" in v and "Design Basis for PSA Unit.pdf" in v for v in violations
    )
    assert not any("sweep_plot.png" in v or "icon.svg" in v for v in violations)


def test_rejects_internal_only_readme_and_proprietary_pyproject(
    tmp_path: Path,
) -> None:
    pkg = _seed_clean_psa_package(tmp_path)
    (pkg / "README.md").write_text(
        "Internal use only. Contact administrator for distribution permissions.\n",
        encoding="utf-8",
    )
    (pkg / "pyproject.toml").write_text(
        '[project]\nlicense = {text = "Proprietary"}\n'
        'authors = [{name = "Internal", email = "internal@example.com"}]\n',
        encoding="utf-8",
    )

    violations = check_psa_package_boundary(tmp_path)

    assert any("PSA-04-INTERNAL-USE" in v for v in violations)
    assert any("PSA-04-DIST-PERM" in v for v in violations)
    assert any("PSA-04-PROPRIETARY-LIC" in v for v in violations)
    assert any("PSA-04-INTERNAL-EMAIL" in v for v in violations)


def test_rejects_broken_local_links_in_readme_and_html(tmp_path: Path) -> None:
    pkg = _seed_clean_psa_package(tmp_path)
    (pkg / "README.md").write_text(
        "See [PFD](PSA System PFD.jpg) and [External](https://example.com).\n"
        "![Sweep](sweep_plot.png) and [Anchor](#usage).\n",
        encoding="utf-8",
    )
    (pkg / "psa_calculator.html").write_text(
        '<img src="References/foo.jpg">\n'
        '<a href="https://example.com">ok</a>\n'
        '<a href="#top">ok</a>\n',
        encoding="utf-8",
    )

    violations = check_psa_package_boundary(tmp_path)

    assert any(
        "PSA-05" in v and "PSA System PFD.jpg" in v and "README.md" in v
        for v in violations
    )
    assert any(
        "PSA-05" in v and "References/foo.jpg" in v and "psa_calculator.html" in v
        for v in violations
    )
    assert not any(
        "example.com" in v or "#usage" in v or "#top" in v for v in violations
    )
    assert not any("sweep_plot.png" in v for v in violations)


def test_main_fails_on_package_boundary_violation(
    git_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pkg = git_repo / PSA_PACKAGE_REL
    pkg.mkdir(parents=True)
    (pkg / "PSA System PFD.jpg").write_bytes(b"\xff\xd8\xff")

    assert main(["--root", str(git_repo)]) == 1

    assert "PSA-02" in capsys.readouterr().err


def test_live_repo_psa_package_boundary_is_clean() -> None:
    violations = check_psa_package_boundary(ROOT)

    assert violations == [], "PSA public/private boundary violations:\n" + "\n".join(
        violations
    )

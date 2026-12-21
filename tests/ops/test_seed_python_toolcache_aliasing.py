"""The tool-cache seed never deletes or replaces a cache it does not own (#6476).

Exact-head review 6449855703 showed that a destination reaching the source cache
(same directory, or a link to it) lost its entries when the seed rejected or
republished them. The destination must be the job's own tree, and the only trees
the script deletes are the ones it created in the same run.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from tests.ops.test_seed_python_toolcache import (
    FAKE_PYTHON,
    SEED,
    _markers,
    _output,
    _run_seed,
    _shadow_command,
    _write_fake_python,
    nix_only,
)

ENTRY = Path("Python") / "3.12.11" / "x64"
EXIT_DESTINATION_SHARED = 8
UNUSABLE_PYTHON = "#!/usr/bin/env bash\nexit 1\n"


def _tree_state(root: Path) -> list[tuple[str, int, bytes]]:
    """Name, inode and content of everything under root, links not followed."""
    return sorted(
        (
            item.relative_to(root).as_posix(),
            item.lstat().st_ino,
            item.read_bytes() if item.is_file() else b"",
        )
        for item in root.rglob("*")
    )


def _alias_destination(form: str, src: Path, dst: Path) -> Path:
    """Build a destination that reaches the source cache; return its root."""
    if form == "same-root":
        return src
    if form == "inside-source":
        return src / "job"
    linked = {
        "linked-root": Path(),
        "linked-python": ENTRY.parent.parent,
        "linked-version": ENTRY.parent,
        "linked-entry": ENTRY,
    }[form]
    link = dst / linked
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(src / linked, target_is_directory=True)
    return dst


def test_script_only_deletes_directories_it_created() -> None:
    """``rm -rf`` may name this run's mktemp trees and nothing else."""
    deletions = [
        line.strip()
        for line in SEED.read_text(encoding="utf-8").splitlines()
        if "rm -rf" in line and not line.lstrip().startswith("#")
    ]

    assert deletions
    assert [line for line in deletions if "published" in line] == []


@nix_only
@pytest.mark.parametrize("body", [FAKE_PYTHON, UNUSABLE_PYTHON], ids=["ok", "bad"])
@pytest.mark.parametrize(
    "form",
    [
        "same-root",
        "inside-source",
        "linked-root",
        "linked-python",
        "linked-version",
        "linked-entry",
    ],
)
def test_destination_aliasing_the_source_is_refused_untouched(
    tmp_path: Path, form: str, body: str
) -> None:
    """Review 6449855703: a rejected entry deleted an aliased source cache."""
    src = tmp_path / "shared"
    _write_fake_python(src / ENTRY, body=body)
    (src / ENTRY.parent / "x64.complete").write_text("shared", encoding="utf-8")
    dst = _alias_destination(form, src, tmp_path / "job")
    before = _tree_state(src)

    result = _run_seed(src, dst)

    assert _tree_state(src) == before, "the shared cache must survive the seed"
    assert result.returncode == EXIT_DESTINATION_SHARED, _output(result)
    assert "::error::" in _output(result)


@nix_only
def test_destination_linked_to_another_cache_is_refused(tmp_path: Path) -> None:
    """A linked destination may be shared even when it is not the source."""
    src = tmp_path / "shared"
    other = tmp_path / "other-runner"
    _write_fake_python(src / ENTRY)
    _write_fake_python(other / ENTRY)
    dst = tmp_path / "job"
    dst.symlink_to(other, target_is_directory=True)
    before = _tree_state(other)

    result = _run_seed(src, Path(f"{dst}{os.sep}"))

    assert _tree_state(other) == before
    assert result.returncode == EXIT_DESTINATION_SHARED, _output(result)


@nix_only
def test_rejected_entry_keeps_the_copy_already_in_the_job_tree(tmp_path: Path) -> None:
    """The old copy stops resolving (no marker) but its content is not deleted."""
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    _write_fake_python(src / ENTRY, body=UNUSABLE_PYTHON)
    _write_fake_python(dst / ENTRY)
    (dst / ENTRY.parent / "x64.complete").touch()
    before = _tree_state(dst / ENTRY)

    result = _run_seed(src, dst)

    assert result.returncode == 4, _output(result)
    assert _tree_state(dst / ENTRY) == before
    assert _markers(dst) == []


@nix_only
def test_replaced_copy_is_set_aside_not_deleted(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    _write_fake_python(src / ENTRY)
    (dst / ENTRY).mkdir(parents=True)
    (dst / ENTRY / "earlier.txt").write_text("earlier", encoding="utf-8")

    result = _run_seed(src, dst)

    assert result.returncode == 0, _output(result)
    assert not (dst / ENTRY / "earlier.txt").exists()
    assert len(list(dst.glob(".superseded-*/earlier.txt"))) == 1


@nix_only
def test_failed_publish_restores_the_previous_copy(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    _write_fake_python(src / ENTRY)
    _write_fake_python(dst / ENTRY)
    before = _tree_state(dst / ENTRY)
    real_mv = shutil.which("mv")
    stub = (
        "#!/usr/bin/env bash\n"
        'case "$*" in *.seed-*) exit 1 ;; esac\n'
        f'exec {real_mv} "$@"\n'
    )

    with _shadow_command(tmp_path, "mv", stub):
        result = _run_seed(src, dst)

    assert result.returncode == 7, _output(result)
    assert _tree_state(dst / ENTRY) == before
    assert _markers(dst) == []

"""Parity between the cached tools_core wheel and the sources it was built from."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import tools_core_wheel_cache

WHEEL_NAME = "tools_core-0.1.0-cp311-cp311-linux_x86_64.whl"


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def source_tree(tmp_path: Path) -> Path:
    """A miniature checkout with a tracked path dependency."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8")
    crate = tmp_path / "rust_core" / "math-primitives"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text(
        "[package]\nname = 'math-primitives'\n", encoding="utf-8"
    )
    (crate / "src" / "lib.rs").write_text(
        "pub fn value() -> u32 { 1 }\n", encoding="utf-8"
    )
    _git(tmp_path, "add", "--", "Cargo.toml", "rust_core")
    return tmp_path


def _wheel_dir(root: Path) -> Path:
    wheel_dir = root / "wheels"
    wheel_dir.mkdir()
    (wheel_dir / WHEEL_NAME).write_text("wheel", encoding="utf-8")
    return wheel_dir


def test_fingerprint_changes_when_math_primitives_sources_change(
    source_tree: Path,
) -> None:
    before = tools_core_wheel_cache.fingerprint(source_tree)
    (source_tree / "rust_core" / "math-primitives" / "src" / "lib.rs").write_text(
        "pub fn value() -> u32 { 2 }\n", encoding="utf-8"
    )

    assert tools_core_wheel_cache.fingerprint(source_tree) != before


def test_fingerprint_ignores_the_generated_cargo_lockfile(
    source_tree: Path,
) -> None:
    """``Cargo.lock`` is git-ignored and only exists after the build.

    Hashing it made the save key differ from the restore key and no restore
    ever matched (Repository_Management#2894).
    """
    before = tools_core_wheel_cache.fingerprint(source_tree)
    (source_tree / "Cargo.lock").write_text("# generated\n", encoding="utf-8")

    assert tools_core_wheel_cache.fingerprint(source_tree) == before


def test_check_keeps_a_wheel_built_from_the_current_sources(
    source_tree: Path,
) -> None:
    wheel_dir = _wheel_dir(source_tree)
    tools_core_wheel_cache.write(wheel_dir, source_tree)

    assert tools_core_wheel_cache.check(wheel_dir, source_tree) is True
    assert (wheel_dir / WHEEL_NAME).is_file()


def test_check_discards_a_wheel_built_from_different_sources(
    source_tree: Path,
) -> None:
    wheel_dir = _wheel_dir(source_tree)
    tools_core_wheel_cache.write(wheel_dir, source_tree)
    (source_tree / "rust_core" / "math-primitives" / "src" / "lib.rs").write_text(
        "pub fn value() -> u32 { 3 }\n", encoding="utf-8"
    )

    assert tools_core_wheel_cache.check(wheel_dir, source_tree) is False
    assert not list(wheel_dir.glob("*.whl"))


def test_check_discards_a_wheel_without_a_fingerprint(
    source_tree: Path,
) -> None:
    wheel_dir = _wheel_dir(source_tree)

    assert tools_core_wheel_cache.check(wheel_dir, source_tree) is False
    assert not list(wheel_dir.glob("*.whl"))

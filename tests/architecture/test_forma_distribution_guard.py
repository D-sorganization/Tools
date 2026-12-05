"""Regression tests for the Forma GPL-3.0 distribution guard (ADR-0051, #6267)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scripts import check_forma_distribution_guard as guard

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write(root: Path, rel: str, data: bytes | str = b"x") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.write_bytes(data)


def test_clean_tree_has_no_violations(tmp_path: Path) -> None:
    _write(tmp_path, "src/pkg/module.py", "print('hello')\n")
    assert guard.scan(tmp_path) == []


@pytest.mark.parametrize(
    "rel",
    [
        "forma",
        "forma.exe",
        "bin/forma",
        "tools/forma-linux-x86_64-musl.tar.gz",
        "vendor/forma-3d-mcp/server.js",
        "vendor/forma_3d_mcp.py",
        "dist/forma-3d-mcp-0.4.5.whl",
    ],
)
def test_forbidden_artifact_names_are_flagged(tmp_path: Path, rel: str) -> None:
    _write(tmp_path, rel)
    violations = guard.scan(tmp_path)
    assert [v.path for v in violations] == [rel]
    assert violations[0].rule == "artifact-name"


def test_pinned_checksums_are_flagged_even_when_renamed(tmp_path: Path) -> None:
    _write(tmp_path, "assets/renamed.bin", b"payload")
    digest = hashlib.sha256(b"payload").hexdigest()
    violations = guard.scan(tmp_path, blocked_sha256={digest})
    assert [(v.path, v.rule) for v in violations] == [
        ("assets/renamed.bin", "pinned-checksum")
    ]


def test_copied_gpl_skill_text_is_flagged(tmp_path: Path) -> None:
    text = (
        "# Forma skill\nUse forma to build CAD.\n"
        "SPDX-License-Identifier: GPL-3.0-only\n"
    )
    _write(tmp_path, ".claude/skills/cad/SKILL.md", text)
    violations = guard.scan(tmp_path)
    assert [(v.path, v.rule) for v in violations] == [
        (".claude/skills/cad/SKILL.md", "gpl-skill-text")
    ]


def test_gpl_text_without_forma_is_not_flagged(tmp_path: Path) -> None:
    _write(tmp_path, "LICENSES/GPL.txt", "GNU GENERAL PUBLIC LICENSE Version 3\n")
    assert guard.scan(tmp_path) == []


def test_forma_mention_without_gpl_text_is_not_flagged(tmp_path: Path) -> None:
    _write(tmp_path, "docs/notes.md", "We call forma out-of-process.\n")
    assert guard.scan(tmp_path) == []


def test_allowlisted_governance_files_may_mention_markers(tmp_path: Path) -> None:
    text = "forma GNU GENERAL PUBLIC LICENSE\n"
    for rel in guard.ALLOWLIST:
        _write(tmp_path, rel, text)
    assert guard.scan(tmp_path) == []


def test_packaging_trees_are_scanned_on_disk(tmp_path: Path) -> None:
    _write(tmp_path, "build/lib/pkg/forma", b"\x7fELF")
    _write(tmp_path, "dist/pkg.egg-info/forma-3d-mcp", b"z")
    paths = sorted(v.path for v in guard.scan(tmp_path))
    assert paths == ["build/lib/pkg/forma", "dist/pkg.egg-info/forma-3d-mcp"]


def test_scan_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        guard.scan(tmp_path / "does-not-exist")


def test_scan_rejects_non_path_root() -> None:
    with pytest.raises(TypeError):
        guard.scan("not-a-path")  # type: ignore[arg-type]


def test_main_exit_codes(tmp_path: Path) -> None:
    assert guard.main(["--root", str(tmp_path)]) == 0
    _write(tmp_path, "forma")
    assert guard.main(["--root", str(tmp_path)]) == 1


def test_adr_pins_release_and_checksums() -> None:
    adr = next((REPO_ROOT / "docs" / "adr").glob("ADR-0051-*.md"))
    text = adr.read_text(encoding="utf-8")
    for digest in guard.PINNED_SHA256:
        assert digest in text
    for needle in ("v0.4.5", "GPL-3.0", "--unit m --strict --no-fs", "Tier-1"):
        assert needle in text
    assert "rm -f ~/.local/bin/forma*" in text


def test_repository_is_free_of_forma_artifacts() -> None:
    assert guard.scan(REPO_ROOT) == []

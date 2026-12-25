"""Workspace file tools must fail closed at the filesystem boundary."""

import os
from pathlib import Path

import pytest

from shared.python.ai.tool_registry import ToolRegistry
from shared.python.ai.tools.file_ops import register_file_tools


def tools(root: Path, **limits):
    registry = ToolRegistry()
    register_file_tools(registry, root, **limits)
    return {
        name: registry.get_tool(name).handler
        for name in ("read_file", "list_directory")
    }


def test_root_is_required():
    with pytest.raises(TypeError):
        register_file_tools(ToolRegistry())


def test_relative_paths_use_workspace_not_cwd(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "note").write_text("inside", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    handlers = tools(root)
    assert handlers["read_file"]("note") == "inside"
    assert "note" in handlers["list_directory"]()


@pytest.mark.parametrize("name", ["read_file", "list_directory"])
def test_traversal_and_absolute_escape(tmp_path, name):
    root = tmp_path / "workspace"
    root.mkdir()
    (tmp_path / "secret").write_text("SECRET", encoding="utf-8")
    handler = tools(root)[name]
    for path in ("../secret", str(tmp_path / "secret"), "../workspace"):
        assert handler(path).startswith("Error:")


def test_byte_and_entry_caps(tmp_path):
    (tmp_path / "large").write_bytes(b"x" * 9)
    (tmp_path / "small").write_bytes(b"ok")
    handlers = tools(tmp_path, max_bytes=8, max_entries=1)
    assert handlers["read_file"]("large").startswith("Error:")
    assert handlers["read_file"]("small") == "ok"
    assert handlers["list_directory"]().startswith("Error:")


@pytest.mark.parametrize("limits", [{"max_bytes": 0}, {"max_entries": -1}])
def test_limits_must_be_positive(tmp_path, limits):
    with pytest.raises(ValueError):
        tools(tmp_path, **limits)


def test_symlink_escape_and_swap_after_registration(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("SECRET", encoding="utf-8")
    handlers = tools(root)
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import subprocess

        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True
        )
    assert handlers["read_file"]("link/secret").startswith("Error:")
    assert handlers["list_directory"]("link").startswith("Error:")
    assert "SECRET" not in handlers["list_directory"]()


def test_replaced_workspace_root_is_refused(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    handlers = tools(root)
    root.rename(tmp_path / "old")
    try:
        root.symlink_to(tmp_path / "old", target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import subprocess

        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(root), str(tmp_path / "old")], check=True
        )
    assert handlers["list_directory"]().startswith("Error:")

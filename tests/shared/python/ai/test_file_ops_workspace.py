"""Workspace file tools must fail closed at the filesystem boundary."""

import os
from pathlib import Path

import pytest

from shared.python.ai.tool_registry import ToolRegistry
from shared.python.ai.tools.file_ops import register_file_tools


def tools(root: Path, **limits):
    registry = ToolRegistry()
    register_file_tools(registry, root, **limits)
    names = ("read_file", "list_directory")
    return {name: registry.get_tool(name).handler for name in names}


def test_root_defaults_to_cwd_without_env(tmp_path, monkeypatch):
    (tmp_path / "note").write_text("inside", encoding="utf-8")
    monkeypatch.delenv("SIDEKICK_FILE_TOOLS_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    registry = ToolRegistry()
    register_file_tools(registry)
    handler = registry.get_tool("read_file").handler
    assert handler("note") == "inside"
    assert handler("../secret").startswith("Error:")


@pytest.mark.skipif(os.name != "nt", reason="Windows reparse mutation sharing")
def test_pinned_directory_refuses_write_handles(tmp_path):
    import ctypes
    from ctypes import wintypes

    from shared.python.ai.tools.workspace_io import open_workspace

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    word, pointer = wintypes.DWORD, wintypes.HANDLE
    create.argtypes = [wintypes.LPCWSTR, word, word, pointer, word, word, pointer]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    with open_workspace(tmp_path, ".", directory=True):
        handle = create(str(tmp_path), 0x40000000, 3, None, 3, 0x02000000, None)
        refused = handle == wintypes.HANDLE(-1).value
        if not refused:
            close(handle)
        assert refused, "A write handle could mutate pinned directory reparse data"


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
    assert tools(tmp_path, max_entries=1)["list_directory"]().startswith("Error:")


@pytest.mark.skipif(os.name != "nt", reason="Windows path normalization")
@pytest.mark.parametrize("path", [".. /secret", "../secret", "note:stream"])
def test_windows_aliases_are_refused(tmp_path, path):
    assert tools(tmp_path)["read_file"](path).startswith("Error:")


def test_file_content_starting_with_error_marker_is_returned(tmp_path):
    content = "Error: disk full at sector 7\nrest of log"
    (tmp_path / "log.txt").write_bytes(content.encode("utf-8"))
    assert tools(tmp_path)["read_file"]("log.txt") == content


def test_read_boundary_and_invalid_text(tmp_path):
    (tmp_path / "exact").write_bytes(b"12345678")
    (tmp_path / "binary").write_bytes(b"\xff")
    handler = tools(tmp_path, max_bytes=8)["read_file"]
    assert handler("exact") == "12345678"
    assert handler("binary").startswith("Error:")
    assert handler(".").startswith("Error:")


@pytest.mark.skipif(os.name != "nt", reason="Windows ancestor locking")
@pytest.mark.parametrize(
    "tool,operation", [("read_file", "open"), ("list_directory", "scandir")]
)
def test_ancestors_are_pinned_at_io_time(tmp_path, monkeypatch, tool, operation):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "note").write_text("safe", encoding="utf-8")
    handler = tools(root)[tool]
    original = getattr(os, operation)
    observed = []

    def attempt_swap(*args, **kwargs):
        with pytest.raises(OSError):
            root.rename(tmp_path / "moved")
        observed.append(True)
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, operation, attempt_swap)
        result = handler("note" if tool == "read_file" else ".")
    assert observed
    assert not result.startswith("Error:")


INVALID_LIMITS = (0, -1, True, False, float("nan"), float("inf"), 8.0, "10", None)


@pytest.mark.parametrize("limit", INVALID_LIMITS)
@pytest.mark.parametrize("name", ["max_bytes", "max_entries"])
def test_limits_must_be_positive(tmp_path, name, limit):
    with pytest.raises(ValueError):
        tools(tmp_path, **{name: limit})


@pytest.mark.parametrize("bad_path", [None, 123, 1.5, True, b"note", Path("note")])
@pytest.mark.parametrize("name", ["read_file", "list_directory"])
def test_non_string_paths_fail_closed(tmp_path, name, bad_path):
    (tmp_path / "note").write_text("inside", encoding="utf-8")
    assert tools(tmp_path)[name](bad_path).startswith("Error:")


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

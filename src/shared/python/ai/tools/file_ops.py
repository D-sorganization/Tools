"""Bounded, workspace-confined read-only file tools for AI agents (#6524).

Paths are confined to explicitly configured roots (``allowed_roots``, the
``SIDEKICK_FILE_TOOLS_ROOT`` environment variable, else the cwd at
registration). IO goes through :mod:`workspace_io`, which pins every path
component without following links, so a model (or text injected into its
context) cannot escape the roots via traversal, symlinks/junctions, or
reparse swaps after registration.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from pathlib import Path
from typing import cast

from shared.python.ai.tool_registry import ToolCategory, ToolRegistry
from shared.python.ai.tools.workspace_io import open_workspace

DEFAULT_MAX_BYTES = 1_048_576
DEFAULT_MAX_ENTRIES = 1_000

#: Environment variable listing the allowed roots, separated by ``os.pathsep``.
FILE_TOOLS_ROOT_ENV = "SIDEKICK_FILE_TOOLS_ROOT"

_ACCESS_DENIED = "Error: Access denied: path is outside the allowed project root."
_UNAVAILABLE = "Error: Workspace file unavailable, unsafe, non-text or over limit."
_DIR_UNAVAILABLE = "Error: Workspace directory unavailable, unsafe or over limit."


class WorkspaceFiles:
    """Read-only workspace capability with positive byte and entry limits."""

    def __init__(self, root: Path, max_bytes: int, max_entries: int) -> None:
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("workspace_root must be a directory")
        if any(type(cap) is not int or cap <= 0 for cap in (max_bytes, max_entries)):
            raise ValueError("File-tool limits must be positive integers")
        self.max_bytes = max_bytes
        self.max_entries = max_entries

    def read_file(self, file_path: str) -> str | None:
        """Read a regular workspace file only when its bytes fit the cap.

        Returns None when the file is unavailable, unsafe, non-text or over
        the cap, so legitimate content is never mistaken for a failure.
        """
        try:
            with open_workspace(self.root, file_path, directory=False) as descriptor:
                assert isinstance(descriptor, int)
                metadata = os.fstat(descriptor)
                if not stat.S_ISREG(metadata.st_mode):
                    raise ValueError("Not a regular file")
                if metadata.st_size > self.max_bytes:
                    raise ValueError("File byte limit exceeded")
                data = bytearray()
                while len(data) <= self.max_bytes:
                    chunk = os.read(descriptor, self.max_bytes + 1 - len(data))
                    if not chunk:
                        break
                    data.extend(chunk)
                if len(data) > self.max_bytes:
                    raise ValueError("File byte limit exceeded")
                return data.decode("utf-8")
        except (OSError, TypeError, ValueError):
            return None

    def list_directory(self, directory_path: str = ".") -> str | None:
        """List entries without following child links or exceeding either cap.

        Returns None when the directory is unavailable, unsafe or over a cap.
        """
        try:
            with open_workspace(self.root, directory_path, directory=True) as target:
                items: list[str] = []
                total_bytes = 0
                with os.scandir(target) as entries:
                    for entry in entries:
                        kind = (
                            "<DIR>" if entry.is_dir(follow_symlinks=False) else "<FILE>"
                        )
                        item = f"{kind:6} {entry.name}"
                        total_bytes += len(item.encode("utf-8")) + 1
                        if (
                            len(items) >= self.max_entries
                            or total_bytes > self.max_bytes
                        ):
                            raise ValueError("Directory limit exceeded")
                        items.append(item)
                return "\n".join(sorted(items))
        except (OSError, TypeError, ValueError):
            return None


def _explicit_roots(allowed_roots: object) -> list[str | Path]:
    """Normalise caller-supplied roots; one path is one root, not its characters.

    Typed ``object`` because the bytes case is exactly what the annotation on
    the public function forbids and a caller may still pass.
    """
    if isinstance(allowed_roots, (bytes, bytearray)):
        raise TypeError("allowed_roots must be str or Path values, not bytes")
    if isinstance(allowed_roots, (str, Path)):
        return [allowed_roots]
    return list(cast("Iterable[str | Path]", allowed_roots))


def _configured_roots(
    allowed_roots: str | Path | Iterable[str | Path] | None,
) -> list[Path]:
    """Resolve the allowed roots: explicit, else environment, else the cwd.

    Raises:
        TypeError: If a root is given as bytes.
        ValueError: If explicit roots are given but none is usable. Only the
            unset case falls back to the working directory.
    """
    if allowed_roots is None:
        raw = os.environ.get(FILE_TOOLS_ROOT_ENV, "")
        from_env = [part for part in raw.split(os.pathsep) if part.strip()]
        roots = [Path(root).expanduser().resolve() for root in from_env]
        return roots or [Path.cwd().resolve()]
    usable = [root for root in _explicit_roots(allowed_roots) if str(root).strip()]
    if not usable:
        raise ValueError("allowed_roots was given but names no directory")
    return [Path(root).expanduser().resolve() for root in usable]


def _resolved_inside(raw_path: object, roots: list[Path]) -> bool:
    """True when ``raw_path`` is a plausible in-root path.

    Tool arguments come from a model and are not type-checked upstream, so
    anything that is not a NUL-free string resolving inside a root is denied.
    Relative paths are taken from the first root.
    """
    if type(raw_path) is not str or "\x00" in raw_path:
        return False
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = roots[0] / candidate
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return any(resolved == root or root in resolved.parents for root in roots)


def register_file_tools(
    registry: ToolRegistry,
    allowed_roots: str | Path | Iterable[str | Path] | None = None,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_entries: int = DEFAULT_MAX_ENTRIES,
) -> None:
    """Register bounded file tools confined to ``allowed_roots``.

    Args:
        registry: Registry to add ``read_file`` and ``list_directory`` to.
        allowed_roots: Directories the tools may read; a single positional
            path is one root. Defaults to ``FILE_TOOLS_ROOT_ENV``, and to the
            working directory at registration time when that is unset.
            Callers that must never follow the cwd pass an explicit root.
        max_bytes: Byte cap for reads and listings; positive int only.
        max_entries: Entry cap for listings; positive int only.

    Raises:
        TypeError: If a root is given as bytes.
        ValueError: If ``allowed_roots`` is given but names no directory, or
            a limit is not a positive integer.
    """
    roots = _configured_roots(allowed_roots)
    workspaces = [WorkspaceFiles(root, max_bytes, max_entries) for root in roots]

    def _read(file_path: str) -> str:
        """Read a file inside an allowed root, else deny."""
        if not _resolved_inside(file_path, roots):
            return _ACCESS_DENIED
        for workspace in workspaces:
            result = workspace.read_file(file_path)
            if result is not None:
                return result
        return _UNAVAILABLE

    def _list(directory_path: str = ".") -> str:
        """List a directory inside an allowed root, else deny."""
        if not _resolved_inside(directory_path, roots):
            return _ACCESS_DENIED
        for workspace in workspaces:
            result = workspace.list_directory(directory_path)
            if result is not None:
                return result
        return _DIR_UNAVAILABLE

    for name, handler in (("read_file", _read), ("list_directory", _list)):
        registry.register(
            name=name,
            description=handler.__doc__ or name,
            category=ToolCategory.CONFIGURATION,
            expertise_level=1,
        )(handler)

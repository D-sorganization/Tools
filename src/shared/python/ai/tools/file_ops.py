"""Bounded, workspace-confined read-only file tools for AI agents."""

import os
import stat
from pathlib import Path

from shared.python.ai.tool_registry import ToolCategory, ToolRegistry
from shared.python.ai.tools.workspace_io import open_workspace

DEFAULT_MAX_BYTES = 1_048_576
DEFAULT_MAX_ENTRIES = 1_000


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

    def read_file(self, file_path: str) -> str:
        """Read a regular workspace file only when its bytes fit the cap."""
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
            return "Error: Workspace file unavailable, unsafe, non-text or over limit."

    def list_directory(self, directory_path: str = ".") -> str:
        """List entries without following child links or exceeding either cap."""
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
            return "Error: Workspace directory unavailable, unsafe or over limit."


def register_file_tools(
    registry: ToolRegistry,
    workspace_root: Path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_entries: int = DEFAULT_MAX_ENTRIES,
) -> None:
    """Register bounded file tools relative to an explicit root, never cwd."""
    workspace = WorkspaceFiles(workspace_root, max_bytes, max_entries)
    for name, handler in (
        ("read_file", workspace.read_file),
        ("list_directory", workspace.list_directory),
    ):
        registry.register(
            name=name,
            description=handler.__doc__ or name,
            category=ToolCategory.CONFIGURATION,
            expertise_level=1,
        )(handler)

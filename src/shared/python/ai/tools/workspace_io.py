"""Open workspace objects without following links or racing path replacement."""

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, cast


@contextmanager
def _windows_handle(path: Path) -> Iterator[int]:
    """Pin an object against rename/delete and reject every reparse point."""
    import ctypes
    from ctypes import wintypes

    # WinDLL/WinError/get_last_error exist only on Windows; view ctypes as
    # Any so mypy on POSIX (CI quality gate) sees no missing attributes.
    ctypes_any: Any = cast(Any, ctypes)
    win_dll: Any = ctypes_any.WinDLL
    win_error: Any = ctypes_any.WinError
    get_last_error: Any = ctypes_any.get_last_error
    kernel = win_dll("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    info = kernel.GetFileInformationByHandleEx
    info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    # GENERIC_READ; share read/write but NEVER delete; OPEN_EXISTING;
    # BACKUP_SEMANTICS (directories) | OPEN_REPARSE_POINT (never follow).
    handle = create(str(path), 0x80000000, 3, None, 3, 0x02200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise win_error(get_last_error())
    try:
        attributes = (wintypes.DWORD * 2)()
        if not info(handle, 9, attributes, ctypes.sizeof(attributes)):
            raise win_error(get_last_error())
        if attributes[0] & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT
            raise PermissionError("Workspace links are refused")
        yield handle
    finally:
        close(handle)


@contextmanager
def open_workspace(
    root: Path, requested: str, *, directory: bool
) -> Iterator[int | Path]:
    """Yield a pinned directory or file descriptor; caller owns no handles.

    Preconditions: root is absolute and trusted, requested stays lexically below
    it. Every path component is opened without link following. Windows pins
    all ancestors without delete sharing; POSIX traverses directory descriptors.
    """
    if type(requested) is not str:
        raise TypeError("Workspace path must be a string")
    candidate = Path(requested)
    if ".." in candidate.parts or candidate.drive and not candidate.is_absolute():
        raise PermissionError("Workspace traversal is refused")
    candidate = candidate if candidate.is_absolute() else root / candidate
    relative = candidate.relative_to(root)
    if any(":" in part for part in relative.parts):
        raise PermissionError("Alternate streams are refused")
    if os.name == "nt" and any(part.rstrip(" .") != part for part in relative.parts):
        raise PermissionError("Windows path aliases are refused")
    with ExitStack() as stack:
        if os.name == "nt":
            # Pin from the volume down so ancestor junction swaps cannot redirect
            # the subsequent path-based scandir or read open on Windows.
            current = Path(candidate.anchor)
            for part in candidate.parts[1:]:
                current /= part
                stack.enter_context(_windows_handle(current))
            if directory:
                yield candidate
            else:
                fd = os.open(candidate, os.O_RDONLY | os.O_BINARY)
                stack.callback(os.close, fd)
                yield fd
        else:
            platform_flags = vars(os)
            flags = (
                os.O_RDONLY
                | platform_flags["O_NOFOLLOW"]
                | platform_flags["O_NONBLOCK"]
            )
            directory_flag = platform_flags["O_DIRECTORY"]
            fd = os.open(root.anchor, flags | directory_flag)
            stack.callback(os.close, fd)
            parts = (*root.parts[1:], *relative.parts)
            for index, part in enumerate(parts):
                is_directory = directory or index < len(parts) - 1
                fd = os.open(
                    part, flags | (directory_flag if is_directory else 0), dir_fd=fd
                )
                stack.callback(os.close, fd)
            yield fd

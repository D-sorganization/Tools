"""Warn about eager checkout-only imports in the ud-tools wheel (#6555).

Read NUL-delimited repository paths on stdin. Never import candidate code.
"""

from __future__ import annotations

import ast
import os
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TextIO

_SHARED = Path("src/shared/python")
_CHECKOUT = "src"
# Alongside src, include only the four checkout shims verified against
# the wheel and the production imports corrected in Tools #3497.
_CHECKOUT_ROOTS = frozenset(
    {
        _CHECKOUT,
        "humanoid_character_builder",
        "model_generation",
        "programmatic_pid",
        "rotation_transforms",
    }
)
_ESCAPES = {"%": "%25", "\r": "%0D", "\n": "%0A", ":": "%3A", ",": "%2C"}


def import_lines(source: bytes | str) -> list[int]:
    """Return lines with direct module-body imports requiring the checkout root.

    Raises:
        SyntaxError: The source is not a valid Python module.
    """
    return [line for line, _ in _checkout_imports(source)]


def _checkout_imports(source: bytes | str) -> list[tuple[int, str]]:
    """Group offending roots by statement so aliases cannot inflate the count."""
    findings = []
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Import):
            modules = [alias.name for alias in statement.names]
        elif isinstance(statement, ast.ImportFrom) and not statement.level:
            modules = [statement.module or ""]
        else:
            continue
        missing = _CHECKOUT_ROOTS.intersection(
            name.partition(".")[0] for name in modules
        )
        if missing:
            findings.append((statement.lineno, ", ".join(sorted(missing))))
    return findings


def _in_scope(path: Path) -> bool:
    return (
        path.is_relative_to(_SHARED)
        and ".." not in path.parts
        and "tests" not in path.parts
        and path.suffix == ".py"
        and not path.name.startswith("test_")
        and not path.name.endswith("_test.py")
    )


def _annotation_path(path: Path) -> str:
    # Escape workflow command properties independently of shell quoting.
    value = path.as_posix()
    for token, escape in _ESCAPES.items():
        value = value.replace(token, escape)
    return value


def _warning(names: str) -> str:
    if names == _CHECKOUT:
        return (
            "The ud-tools wheel does not ship the src namespace. "
            "Use an installed package or a relative import."
        )
    return (
        f"The ud-tools wheel does not ship {names} at the top level. "
        "Import from shared.python or use a relative import."
    )


def report(root: Path, paths: Iterable[Path], output: TextIO) -> int:
    """Report scoped imports under root, returning zero during shadow rollout.

    Paths must be repository relative. Count incomplete scans separately so
    unreadable source cannot serve as evidence for promotion.
    """
    start = time.monotonic()
    scanned = warnings = skipped = 0
    for path in filter(_in_scope, paths):
        target = root / path
        try:
            if target.resolve() != target.absolute() or not target.is_file():
                skipped += 1
                continue
            findings = _checkout_imports(target.read_bytes())
        except (OSError, SyntaxError, ValueError, RuntimeError):
            skipped += 1
            continue
        scanned += 1
        for line, names in findings:
            warnings += 1
            output.write(
                f"::warning file={_annotation_path(path)},line={line}::"
                f"{_warning(names)} See Tools #6555.\n"
            )
    elapsed = time.monotonic() - start
    output.write(
        f"wheel_import_advisory scanned={scanned} warnings={warnings} "
        f"skipped={skipped} seconds={elapsed:.6f}\n"
    )
    return 0


if __name__ == "__main__":
    entries = sys.stdin.buffer.read().split(b"\0")
    paths = (Path(os.fsdecode(entry)) for entry in entries if entry)
    sys.exit(report(Path.cwd(), paths, sys.stdout))

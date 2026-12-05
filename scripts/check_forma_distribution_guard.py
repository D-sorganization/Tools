#!/usr/bin/env python3
"""Fail if GPL-3.0 Forma artifacts appear in the repository or packaging trees.

Governed by ADR-0051 (#6267). Forma is a GPL-3.0 CAD generator that the fleet
runs strictly out-of-process, installed per user under ``~/.local/bin``. The
MIT-licensed Tools distribution must never contain it, so this guard fails
closed on three signals:

1. ``artifact-name``: a file named like the Forma binary, its release tarball,
   or the ``forma-3d-mcp`` server.
2. ``pinned-checksum``: a file whose SHA-256 equals a pinned v0.4.5 digest,
   even if it was renamed.
3. ``gpl-skill-text``: a text file that mentions Forma *and* carries GPL licence
   text, which is the signature of a copied GPL Forma Skill.

Tracked files are scanned (via ``git ls-files``) together with on-disk
packaging trees (``dist``, ``build``, ``*.egg-info``), because those are
usually untracked yet are exactly what ships.

Usage::

    python scripts/check_forma_distribution_guard.py [--root PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["ALLOWLIST", "PINNED_SHA256", "Violation", "main", "scan"]

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]

# Forma v0.4.5 receipts recorded in ADR-0051 (tarball, installed binary).
PINNED_SHA256: tuple[str, ...] = (
    "a4c382c4588bb89127f3a5661ea2afa042b1fc3ac605b951d950fda4316863ef",
    "f746dc80c35120c52539c4c85950b7e877a770a447d2eabd75e1937aa2159e31",
)

# Governance files that legitimately name the markers they police.
ALLOWLIST: frozenset[str] = frozenset(
    {
        "docs/adr/ADR-0051-forma-out-of-process-cad-generator.md",
        "scripts/check_forma_distribution_guard.py",
        "tests/architecture/test_forma_distribution_guard.py",
    }
)

PACKAGING_DIR_NAMES = frozenset({"dist", "build"})
PACKAGING_DIR_SUFFIX = ".egg-info"
SKIPPED_DIR_NAMES = frozenset({".git", "node_modules", ".venv", ".worktrees"})
MAX_TEXT_BYTES = 1_000_000  # a skill document is small; skip large blobs

ARTIFACT_NAME = re.compile(
    r"^(?:forma(?:\.exe)?|forma-(?:linux|macos|darwin|windows)[\w.-]*"
    r"|forma[-_]3d[-_]mcp[\w.-]*)$",
    re.IGNORECASE,
)
FORMA_WORD = re.compile(r"\bforma\b", re.IGNORECASE)
GPL_TEXT = re.compile(
    r"GNU\s+GENERAL\s+PUBLIC\s+LICENSE|SPDX-License-Identifier:\s*A?GPL-3",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Violation:
    """One forbidden artifact: repo-relative posix ``path`` and the ``rule``."""

    path: str
    rule: str


def _git_tracked(root: Path) -> list[Path] | None:
    """Return tracked files, or ``None`` when ``root`` is not a git checkout."""
    if not (root / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=False
    )
    if proc.returncode != 0:
        return None
    names = [n for n in proc.stdout.decode("utf-8").split("\0") if n]
    return [root / n for n in names]


def _walk(base: Path) -> Iterable[Path]:
    for path in sorted(base.rglob("*")):
        rel_parts = path.relative_to(base).parts
        if SKIPPED_DIR_NAMES.intersection(rel_parts):
            continue
        if path.is_file():
            yield path


def _packaging_files(root: Path) -> Iterable[Path]:
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if child.name in PACKAGING_DIR_NAMES or child.name.endswith(
            PACKAGING_DIR_SUFFIX
        ):
            yield from _walk(child)


def _candidates(root: Path) -> list[Path]:
    tracked = _git_tracked(root)
    if tracked is None:
        return list(_walk(root))
    seen = {p for p in tracked if p.is_file()}
    seen.update(_packaging_files(root))
    return sorted(seen)


def _classify(path: Path, rel: str, blocked: frozenset[str]) -> str | None:
    if any(ARTIFACT_NAME.match(part) for part in rel.split("/")):
        return "artifact-name"
    if path.stat().st_size > MAX_TEXT_BYTES:
        return "pinned-checksum" if _digest(path) in blocked else None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() in blocked:
        return "pinned-checksum"
    text = data.decode("utf-8", errors="ignore")
    if FORMA_WORD.search(text) and GPL_TEXT.search(text):
        return "gpl-skill-text"
    return None


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def scan(root: Path, blocked_sha256: Iterable[str] = PINNED_SHA256) -> list[Violation]:
    """Return every forbidden Forma artifact under ``root``.

    Preconditions: ``root`` is an existing directory ``Path``.
    Raises ``TypeError`` for a non-``Path`` root and ``ValueError`` if the
    directory does not exist. Output is sorted, hence deterministic.
    """
    if not isinstance(root, Path):
        raise TypeError("root must be a pathlib.Path")
    if not root.is_dir():
        raise ValueError(f"root is not a directory: {root}")
    blocked = frozenset(blocked_sha256)
    violations: list[Violation] = []
    for path in _candidates(root):
        rel = path.relative_to(root).as_posix()
        if rel in ALLOWLIST:
            continue
        rule = _classify(path, rel, blocked)
        if rule is not None:
            violations.append(Violation(rel, rule))
    return sorted(violations, key=lambda v: (v.path, v.rule))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: exit 1 when any forbidden artifact is found."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    violations = scan(args.root.resolve())
    for violation in violations:
        logger.error("%s: %s (ADR-0051)", violation.rule, violation.path)
    if violations:
        return 1
    logger.info("forma distribution guard: clean")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())

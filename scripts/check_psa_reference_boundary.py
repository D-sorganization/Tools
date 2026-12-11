#!/usr/bin/env python3
"""Fail when internal PSA process-design references are tracked in public Tools.

Boundary gate for Tools#6321. The employer PSA design basis, control
narrative, PFD, status update, logic summary, lessons-learned notes and
sensitivity notebook are internal documents that live in ``Tools_Private``.
They were removed from the public tree; this check makes sure they cannot be
re-added silently under
``src/shared/python/sidekick/process_calculators/psa_package/References/``.

Public-safe reference material may be added to ``PUBLIC_REFERENCE_ALLOWLIST``
deliberately, with the reasoning in the PR. Everything else under the boundary
must stay private.

Usage::

    python scripts/check_psa_reference_boundary.py          # gate this repo
    python scripts/check_psa_reference_boundary.py --list   # show boundary paths
    python scripts/check_psa_reference_boundary.py --root X # gate another checkout
"""

from __future__ import annotations

import argparse
import shutil
import subprocess  # nosec B404 - fixed Git executable and argv only.
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Directory that must not carry internal/employer PSA process-design documents
# in the public repository. Git tracks files, so the boundary is a path prefix.
INTERNAL_REFERENCE_PREFIX = (
    "src/shared/python/sidekick/process_calculators/psa_package/References/"
)

# Public-safe references may be listed here deliberately. Keep it empty unless
# a document is genuinely publishable and the PR explains why.
PUBLIC_REFERENCE_ALLOWLIST: frozenset[str] = frozenset()


def tracked_repository_paths(root: Path) -> tuple[str, ...]:
    """Return every tracked path in ``root``, in Git's index order."""

    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is required to list tracked repository paths")
    result = subprocess.run(  # nosec B603 - fixed Git argv, no shell.
        [git, "-C", str(root), "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    return tuple(
        record for record in result.stdout.decode("utf-8").split(chr(0)) if record
    )


def boundary_offenders(
    paths: Iterable[str],
    allowlist: frozenset[str] = PUBLIC_REFERENCE_ALLOWLIST,
) -> tuple[str, ...]:
    """Return tracked paths under the private boundary that are not allowlisted."""

    return tuple(
        sorted(
            path
            for path in paths
            if path.startswith(INTERNAL_REFERENCE_PREFIX) and path not in allowlist
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="repository checkout to inspect (default: this repository)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print tracked paths under the boundary and exit 0",
    )
    args = parser.parse_args(argv)

    paths = tracked_repository_paths(args.root.resolve())
    if args.list:
        for path in paths:
            if path.startswith(INTERNAL_REFERENCE_PREFIX):
                sys.stdout.write(f"{path}\n")
        return 0

    offenders = boundary_offenders(paths)
    if offenders:
        sys.stderr.write(
            "PSA reference boundary check failed. Internal PSA reference "
            "documents are tracked in public Tools; publish them in "
            "Tools_Private instead (Tools#6321):\n"
        )
        for path in offenders:
            sys.stderr.write(f"- {path}\n")
        return 1

    sys.stdout.write(
        "PSA reference boundary check passed "
        "(no internal reference documents tracked).\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

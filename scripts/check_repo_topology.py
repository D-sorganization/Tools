#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    "src",
    "tests",
    "docs",
    "scripts",
    "config",
    "docs/architecture/CANONICAL_TOPOLOGY.md",
]


def _root_allowlist_offenders() -> tuple[str, ...]:
    """Tracked top-level entries missing from scripts/check_root_allowlist.py."""

    try:
        from scripts import check_root_allowlist as root_allowlist
    except ImportError:  # direct script execution puts scripts/ on sys.path
        import check_root_allowlist as root_allowlist  # type: ignore[no-redef]

    return root_allowlist.disallowed_entries(
        root_allowlist.tracked_top_level_entries(ROOT)
    )


def _psa_reference_boundary_offenders() -> tuple[str, ...]:
    """Internal PSA artifacts left in the public psa_package tree (#6321)."""

    try:
        from scripts import check_psa_reference_boundary as psa_boundary
    except ImportError:  # direct script execution puts scripts/ on sys.path
        import check_psa_reference_boundary as psa_boundary  # type: ignore[no-redef]

    return (
        *psa_boundary.boundary_offenders(psa_boundary.tracked_repository_paths(ROOT)),
        *psa_boundary.check_psa_package_boundary(ROOT),
    )


def main() -> int:
    missing = [p for p in REQUIRED if not (ROOT / p).exists()]
    if missing:
        sys.stderr.write("Repository topology check failed. Missing required paths:\n")
        for path in missing:
            sys.stderr.write(f"- {path}\n")
        return 1

    offenders = _root_allowlist_offenders()
    if offenders:
        sys.stderr.write(
            "Repository topology check failed. Tracked top-level entries not in "
            "scripts/check_root_allowlist.py ROOT_ALLOWLIST (#4917):\n"
        )
        for entry in offenders:
            sys.stderr.write(f"- {entry}\n")
        return 1

    reference_offenders = _psa_reference_boundary_offenders()
    if reference_offenders:
        sys.stderr.write(
            "Repository topology check failed. Internal PSA reference documents "
            "tracked in public Tools; publish them in Tools_Private (#6321):\n"
        )
        for path in reference_offenders:
            sys.stderr.write(f"- {path}\n")
        return 1

    sys.stdout.write("Repository topology check passed.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

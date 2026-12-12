#!/usr/bin/env python3
"""Fail when internal PSA process-design references are tracked in public Tools.

Boundary gate for Tools#6321. The employer PSA design basis, control
narrative, PFD, status update, logic summary, lessons-learned notes and
sensitivity notebook are internal documents that live in ``Tools_Private``.
They were removed from the public tree; this check makes sure they cannot be
re-added silently under
``src/shared/python/sidekick/process_calculators/psa_package/References/``.

The gate also covers the rest of the public ``psa_package/`` surface
(PSA-02..PSA-05): internal binary/office documents, relocated artifact names,
proprietary metadata markers and broken local links.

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
import re
import shutil
import subprocess  # nosec B404 - fixed Git executable and argv only.
import sys
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

# Directory that must not carry internal/employer PSA process-design documents
# in the public repository. Git tracks files, so the boundary is a path prefix.
INTERNAL_REFERENCE_PREFIX = (
    "src/shared/python/sidekick/process_calculators/psa_package/References/"
)

PSA_PACKAGE_REL = Path("src/shared/python/sidekick/process_calculators/psa_package")
FORBIDDEN_DIR_SEGMENT = "references"
FORBIDDEN_EXTENSIONS = frozenset(
    {
        ".doc",
        ".docx",
        ".pdf",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".vsd",
        ".vsdx",
        ".dwg",
        ".dxf",
        ".jpg",
        ".jpeg",
        ".msg",
        ".eml",
    }
)
FORBIDDEN_FILENAME_PATTERNS = (
    re.compile(r"psa\s+system\s+pfd", re.IGNORECASE),
    re.compile(r"design\s+basis\s+for\s+psa", re.IGNORECASE),
    re.compile(r"icr\s+psa\s+logic", re.IGNORECASE),
    re.compile(r"psa\s+control\s+narrative", re.IGNORECASE),
    re.compile(r"psa\s+status\s+update", re.IGNORECASE),
    re.compile(r"psa_email_lessons_learned", re.IGNORECASE),
    re.compile(r"psa_stage_removal_sensitivity", re.IGNORECASE),
)
FORBIDDEN_CONTENT_PATTERNS = (
    ("PSA-04-INTERNAL-USE", re.compile(r"internal\s+use\s+only", re.IGNORECASE)),
    (
        "PSA-04-DIST-PERM",
        re.compile(
            r"contact\s+administrator\s+for\s+distribution\s+permissions",
            re.IGNORECASE,
        ),
    ),
    ("PSA-04-INTERNAL-EMAIL", re.compile(r"internal@example\.com", re.IGNORECASE)),
    (
        "PSA-04-PROPRIETARY-LIC",
        re.compile(r"license\s*=\s*\{[^}]*[\"']Proprietary[\"']", re.IGNORECASE),
    ),
    ("PSA-04-REF-PATH", re.compile(r"psa_package/References", re.IGNORECASE)),
    (
        "PSA-04-STRAY-PFD-REF",
        re.compile(r"PSA\s+System\s+PFD\.jpg", re.IGNORECASE),
    ),
)
TEXT_SCAN_SUFFIXES = frozenset(
    {".md", ".toml", ".py", ".html", ".ipynb", ".json", ".txt"}
)
LINK_SCAN_SUFFIXES = frozenset({".md", ".html"})
SKIP_DIR_NAMES = frozenset({"__pycache__", ".ipynb_checkpoints"})
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HTML_ATTR_RE = re.compile(r"""(?:href|src)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
EXTERNAL_PREFIXES = ("#", "http://", "https://", "mailto:", "data:", "javascript:")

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


def _is_external_or_anchor(target: str) -> bool:
    text = target.strip()
    return not text or text.lower().startswith(EXTERNAL_PREFIXES)


def _link_violations(path: Path, rel_posix: str, text: str) -> list[str]:
    pattern = MD_LINK_RE if path.suffix.lower() == ".md" else HTML_ATTR_RE
    violations: list[str] = []
    for match in pattern.finditer(text):
        raw_target = match.group(1)
        if _is_external_or_anchor(raw_target):
            continue
        target = unquote(raw_target.split("#", 1)[0].split("?", 1)[0].strip())
        if not target:
            continue
        if FORBIDDEN_DIR_SEGMENT in {part.lower() for part in Path(target).parts}:
            violations.append(
                f"[PSA-05] Link targets private References/ path "
                f"'{raw_target}' in {rel_posix}"
            )
            continue
        if not (path.parent / target).resolve().exists():
            violations.append(
                f"[PSA-05] Broken local link '{raw_target}' in {rel_posix}"
            )
    return violations


def check_psa_package_boundary(repo_root: Path) -> list[str]:
    """Return every public/private boundary violation under ``psa_package/``.

    Postcondition: an empty list means the public package carries no private
    PSA reference paths, internal document types, relocated artifact names,
    proprietary metadata markers or broken local links.
    """

    violations: list[str] = []
    package_dir = repo_root / PSA_PACKAGE_REL
    if not package_dir.is_dir():
        return [f"[PSA-00] Expected directory missing: {PSA_PACKAGE_REL.as_posix()}"]

    reported_reference_paths: list[Path] = []
    for path in sorted(package_dir.rglob("*")):
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        rel_to_package = path.relative_to(package_dir)
        rel_posix = path.relative_to(repo_root).as_posix()

        if any(part.lower() == FORBIDDEN_DIR_SEGMENT for part in rel_to_package.parts):
            if any(
                path.is_relative_to(reported) for reported in reported_reference_paths
            ):
                continue
            reported_reference_paths.append(path)
            violations.append(
                f"[PSA-01] Forbidden References/ path in public Tools: {rel_posix}"
            )
            continue
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix in FORBIDDEN_EXTENSIONS:
            violations.append(
                f"[PSA-02] Forbidden internal/binary document extension "
                f"({path.suffix}): {rel_posix}"
            )
        if any(pat.search(path.name) for pat in FORBIDDEN_FILENAME_PATTERNS):
            violations.append(
                f"[PSA-03] Forbidden internal PSA artifact filename: {rel_posix}"
            )
        if suffix not in TEXT_SCAN_SUFFIXES:
            continue

        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for code, pattern in FORBIDDEN_CONTENT_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        f"[{code}] Forbidden internal/proprietary reference "
                        f"in {rel_posix}:{lineno}"
                    )
        if suffix in LINK_SCAN_SUFFIXES:
            violations.extend(_link_violations(path, rel_posix, text))

    return violations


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

    root = args.root.resolve()
    paths = tracked_repository_paths(root)
    if args.list:
        for path in paths:
            if path.startswith(INTERNAL_REFERENCE_PREFIX):
                sys.stdout.write(f"{path}\n")
        return 0

    offenders = boundary_offenders(paths)
    package_violations = (
        check_psa_package_boundary(root) if (root / PSA_PACKAGE_REL).is_dir() else []
    )
    if offenders or package_violations:
        sys.stderr.write(
            "PSA reference boundary check failed. Internal PSA reference "
            "documents are tracked in public Tools; publish them in "
            "Tools_Private instead (Tools#6321):\n"
        )
        for path in offenders:
            sys.stderr.write(f"- {path}\n")
        for violation in package_violations:
            sys.stderr.write(f"- {violation}\n")
        return 1

    sys.stdout.write(
        "PSA reference boundary check passed "
        "(no internal reference documents tracked).\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

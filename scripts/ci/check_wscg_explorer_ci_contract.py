#!/usr/bin/env python3
"""Check that the repository can run the WSCG Explorer Vitest suite (Tools#6415).

The WSCG Explorer physics and UI tests live in ``tests/web/wscg_explorer`` and
run with the Vitest and TypeScript that CI installs from
``src/rate_of_closure/web/package.json``. This validator checks that contract
statically, without Node:

* ``repo_root`` is a directory and the package manifest exists and parses;
* ``tests/web/wscg_explorer`` holds at least one ``*.test.ts`` file;
* ``vitest`` and ``typescript`` are declared with a pinned specifier (not
  ``*``, ``latest``, ``x`` or empty);
* a package script runs ``tsc --noEmit``.

Every failure raises :class:`WscgCiContractError`. No check uses ``assert``, so
the validator fails closed under ``python -O``.

Usage::

    python3 scripts/ci/check_wscg_explorer_ci_contract.py [--repo-root PATH]

Exit status 0 on success (the report goes to stdout), 1 on a contract failure
(the reason goes to stderr).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

PACKAGE_JSON = Path("src/rate_of_closure/web/package.json")
TEST_DIR = Path("tests/web/wscg_explorer")
UNPINNED_SPECS = frozenset({"", "*", "x", "latest", "next"})
_DEPENDENCY_SECTIONS = ("devDependencies", "dependencies")
_DESCRIPTION = "Check that the repository can run the WSCG Explorer Vitest suite."


class WscgCiContractError(ValueError):
    """Raised when the WSCG Explorer CI contract does not hold."""


@dataclass(frozen=True)
class WscgCiContractReport:
    """Postcondition of a successful check; ``test_files`` is never empty."""

    vitest_spec: str
    ts_spec: str
    test_files: tuple[str, ...]
    has_typecheck_script: bool


def _load_package(path: Path) -> Mapping[str, object]:
    if not path.is_file():
        raise WscgCiContractError(f"package.json not found: {path}")
    try:
        package = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WscgCiContractError(f"package.json unreadable: {path}: {exc}") from exc
    if not isinstance(package, dict):
        raise WscgCiContractError(f"package.json is not a JSON object: {path}")
    return package


def _pinned_spec(package: Mapping[str, object], name: str) -> str:
    for section in _DEPENDENCY_SECTIONS:
        deps = package.get(section)
        if isinstance(deps, dict) and name in deps:
            raw = deps[name]
            if not isinstance(raw, str):
                raise WscgCiContractError(
                    f"{name} specifier in {section} must be a string, got {raw!r}"
                )
            spec = raw.strip()
            if spec.lower() in UNPINNED_SPECS:
                raise WscgCiContractError(
                    f"{name} uses an unpinned specifier {raw!r} in {section}"
                )
            return spec
    raise WscgCiContractError(f"{name} is not declared in package.json")


def _has_typecheck_script(package: Mapping[str, object]) -> bool:
    scripts = package.get("scripts")
    if not isinstance(scripts, dict):
        return False
    return any(
        "tsc" in str(command).split() and "--noEmit" in str(command).split()
        for command in scripts.values()
    )


def validate_wscg_ci_contract(
    repo_root: Path | str, package_json: Path = PACKAGE_JSON
) -> WscgCiContractReport:
    """Validate the WSCG Explorer CI contract rooted at ``repo_root``.

    Raises:
        WscgCiContractError: on any missing or unpinned prerequisite.

    Returns:
        A frozen report with at least one test file.
    """
    root = Path(repo_root)
    if not root.is_dir():
        raise WscgCiContractError(f"repo_root is not a directory: {root}")
    package = _load_package(root / package_json)
    test_dir = root / TEST_DIR
    test_files = tuple(
        path.relative_to(root).as_posix()
        for path in sorted(test_dir.glob("*.test.ts"))
        if path.is_file()
    )
    if not test_files:
        raise WscgCiContractError(f"no *.test.ts file in {TEST_DIR.as_posix()}")
    vitest_spec = _pinned_spec(package, "vitest")
    ts_spec = _pinned_spec(package, "typescript")
    if not _has_typecheck_script(package):
        raise WscgCiContractError("no package.json script runs tsc --noEmit")
    return WscgCiContractReport(
        vitest_spec=vitest_spec,
        ts_spec=ts_spec,
        test_files=test_files,
        has_typecheck_script=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; see the module docstring for the exit status."""
    # ``python -OO`` strips docstrings, so do not derive the description from one.
    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    args = parser.parse_args(argv)
    try:
        report = validate_wscg_ci_contract(args.repo_root)
    except WscgCiContractError as exc:
        sys.stderr.write(f"WSCG Explorer CI contract failed: {exc}\n")
        return 1
    sys.stdout.write(
        f"vitest={report.vitest_spec} typescript={report.ts_spec} "
        f"typecheck_script={report.has_typecheck_script}\n"
    )
    for test_file in report.test_files:
        sys.stdout.write(f"test_file={test_file}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

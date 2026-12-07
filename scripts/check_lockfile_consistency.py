"""RM#3193 Phase 0 lockfile dependency audit for the MIT core.

Four committed dependency artifacts must never drift apart, and nothing
enforced that until now: ``pyproject.toml``, ``requirements.txt``, the exact
pin files (``requirements-lock.txt``, ``requirements-rate-pyqt.txt``) and the
machine-managed ``uv.lock``. All checks fail closed with exit 1:

* lockfile lines are one exact ``name==version`` pin, no duplicates;
* pins satisfy the bounds declared for the same package elsewhere, and the
  two pin files agree on every shared name (DEPENDENCIES.md says the rate-pyqt
  file "mirrors" the CI lock);
* every declared requirement carries a version specifier;
* no dependency is sourced outside the Python package registry (VCS, direct
  URL, editable or ``tool.uv.sources`` pins - pip-audit and the license
  deny-list only understand registry coordinates);
* ``uv.lock`` root metadata still matches ``pyproject.toml`` and every
  declared package resolves to versions inside its declared bounds.

Unparseable lines are violations, not skips, so malformed input cannot bypass
the gate (name-only checks live in ``check_license_denylist.py``).
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet

from scripts.check_license_denylist import normalize_name

logger = logging.getLogger(__name__)

MANIFEST_RELPATH = Path("pyproject.toml")
DECLARED_RELPATH = Path("requirements.txt")
LOCKFILE_RELPATH = Path("requirements-lock.txt")
RATE_PYQT_RELPATH = Path("requirements-rate-pyqt.txt")
HEAVY_RELPATH = Path("requirements-heavy.txt")
UV_LOCK_RELPATH = Path("uv.lock")

EXACT_PIN_FILES = (LOCKFILE_RELPATH, RATE_PYQT_RELPATH)
SPECIFIER_REQUIRED_FILES = (DECLARED_RELPATH, *EXACT_PIN_FILES)
REQUIREMENTS_FILES = (DECLARED_RELPATH, HEAVY_RELPATH, *EXACT_PIN_FILES)

VCS_SCHEMES = ("git+", "hg+", "svn+", "bzr+")
NON_REGISTRY_SOURCE_KEYS = ("git", "url", "path")
_NOT_REGISTRY = "is not sourced from the package registry"
REPO_ROOT = Path(__file__).resolve().parents[1]

# A (normalized name, canonical specifier, extras) dependency coordinate.
Coordinate = tuple[str, str, frozenset[str]]


class LockfileAuditError(Exception):
    """An audit input is missing or unusable (fail closed)."""


@dataclass(frozen=True)
class Violation:
    """A lockfile finding, rendered as ``file: message``."""

    file: str
    message: str

    def __str__(self) -> str:
        return f"{self.file}: {self.message}"


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LockfileAuditError(f"cannot read {path.name}: {exc!r}") from exc


def _requirement_lines(path: Path) -> list[tuple[int, str]]:
    """Return (lineno, text) for non-blank, non-comment lines."""
    entries = []
    for number, raw in enumerate(_read_text(path).splitlines(), start=1):
        text = re.sub(r"(^|\s)#.*$", "", raw).strip()
        if text:
            entries.append((number, text))
    return entries


def _try_requirement(text: str) -> Requirement | None:
    try:
        return Requirement(text)
    except InvalidRequirement:
        return None


def _load_manifest(root: Path) -> dict[str, object]:
    """Parse pyproject.toml; fail closed when absent or malformed."""
    path = root / MANIFEST_RELPATH
    try:
        data = tomllib.loads(_read_text(path))
    except tomllib.TOMLDecodeError as exc:
        raise LockfileAuditError(f"{path.name} is not valid TOML: {exc}") from exc
    if not isinstance(data.get("project"), dict):
        raise LockfileAuditError(f"{path.name} has no [project] table")
    return data


def _manifest_specs(manifest: dict[str, object]) -> list[tuple[str, str]]:
    """Return (spec_text, source_label) for every declared dependency."""
    project = manifest["project"]
    assert isinstance(project, dict)  # guaranteed by _load_manifest
    specs = [(str(s), "dependencies") for s in project.get("dependencies", [])]
    extras = project.get("optional-dependencies", {})
    if isinstance(extras, dict):
        for extra, items in extras.items():
            specs.extend((str(s), f"extra[{extra}]") for s in items)
    return specs


def _audit_exact_pins(root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for relpath in EXACT_PIN_FILES:
        seen: dict[str, str] = {}
        for number, text in _requirement_lines(root / relpath):
            prefix = f"line {number}"
            req = _try_requirement(text)
            if req is None:
                violations.append(
                    Violation(relpath.name, f"{prefix}: {text!r} is unparseable")
                )
                continue
            name = normalize_name(req.name)
            if name in seen:
                violations.append(
                    Violation(relpath.name, f"{prefix}: duplicate pin {name}")
                )
            ops = {spec.operator for spec in req.specifier}
            if req.url is not None or ops != {"=="}:
                violations.append(
                    Violation(
                        relpath.name, f"{prefix}: {name} needs one exact '==' pin"
                    )
                )
            if req.specifier:
                seen.setdefault(name, text)
    return violations


def _pins_by_name(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for _, text in _requirement_lines(path):
        req = _try_requirement(text)
        if req is None:
            continue
        for spec in req.specifier:
            if spec.operator == "==":
                pins.setdefault(normalize_name(req.name), spec.version)
    return pins


def _audit_lock_against_declarations(root: Path) -> list[Violation]:
    declared = {
        normalize_name(req.name): req.specifier
        for text in (t for _, t in _requirement_lines(root / DECLARED_RELPATH))
        if (req := _try_requirement(text)) is not None
    }
    return [
        Violation(
            LOCKFILE_RELPATH.name,
            f"pin {name}=={version} violates '{declared[name]}'",
        )
        for name, version in _pins_by_name(root / LOCKFILE_RELPATH).items()
        if name in declared and version not in declared[name]
    ]


def _audit_cross_locks(root: Path) -> list[Violation]:
    ci_lock = _pins_by_name(root / LOCKFILE_RELPATH)
    rate_lock = _pins_by_name(root / RATE_PYQT_RELPATH)
    return [
        Violation(
            RATE_PYQT_RELPATH.name,
            f"{name}=={rate_lock[name]} conflicts with {LOCKFILE_RELPATH.name} "
            f"pin {name}=={ci_lock[name]}",
        )
        for name in sorted(set(ci_lock) & set(rate_lock))
        if ci_lock[name] != rate_lock[name]
    ]


def _line_source_violation(relpath: Path, number: int, text: str) -> Violation | None:
    """Reject any requirements-file line not sourced from the registry."""
    prefix = f"line {number}"
    req = _try_requirement(text)
    if any(scheme in text.lower() for scheme in VCS_SCHEMES):
        detail = f"VCS scheme {text!r}"
    elif text.startswith(("-e", "--editable")):
        detail = "editable install"
    elif req is None and not text.startswith("-"):
        return Violation(relpath.name, f"{prefix}: {text!r} is unparseable")
    elif req is not None and req.url is not None:
        detail = f"direct reference {req.url!r}"
    else:
        return None
    return Violation(relpath.name, f"{prefix}: {detail} {_NOT_REGISTRY}")


def _audit_registry_only(root: Path, manifest: dict[str, object]) -> list[Violation]:
    violations = [
        found
        for relpath in REQUIREMENTS_FILES
        for number, text in _requirement_lines(root / relpath)
        if (found := _line_source_violation(relpath, number, text)) is not None
    ]
    for spec, source in _manifest_specs(manifest):
        req = _try_requirement(spec)
        if req is not None and req.url is not None:
            violations.append(
                Violation(
                    MANIFEST_RELPATH.name,
                    f"{source}: direct reference {req.url!r} {_NOT_REGISTRY}",
                )
            )
    return violations + _audit_uv_sources(manifest)


def _audit_uv_sources(manifest: dict[str, object]) -> list[Violation]:
    """Reject [tool.uv.sources] entries that pin outside the registry."""
    tool = manifest.get("tool", {})
    sources = tool.get("uv", {}).get("sources", {}) if isinstance(tool, dict) else {}
    if not isinstance(sources, dict):
        return []
    return [
        Violation(
            MANIFEST_RELPATH.name,
            f"tool.uv.sources entry for {package} {_NOT_REGISTRY}",
        )
        for package, binding in sources.items()
        if isinstance(binding, dict) and NON_REGISTRY_SOURCE_KEYS & binding.keys()
    ]


def _audit_specifiers(root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for relpath in SPECIFIER_REQUIRED_FILES:
        for number, text in _requirement_lines(root / relpath):
            req = _try_requirement(text) if not text.startswith("-") else None
            if req is not None and not req.specifier and req.url is None:
                message = f"line {number}: {req.name} lacks a version specifier"
                violations.append(Violation(relpath.name, message))
    return violations


def _declared_contract(manifest: dict[str, object]) -> set[Coordinate]:
    contract = set()
    for spec, _ in _manifest_specs(manifest):
        req = _try_requirement(spec)
        if req is not None:
            spec_str, extras = str(req.specifier), frozenset(req.extras)
            contract.add((normalize_name(req.name), spec_str, extras))
    return contract


def _load_uv_lock_packages(root: Path) -> list[dict[str, object]]:
    path = root / UV_LOCK_RELPATH
    try:
        lock = tomllib.loads(_read_text(path))
    except tomllib.TOMLDecodeError as exc:
        raise LockfileAuditError(f"{path.name} is not valid TOML: {exc}") from exc
    packages = lock.get("package")
    if not isinstance(packages, list):
        raise LockfileAuditError(f"{path.name} has no [[package]] entries")
    return [p for p in packages if isinstance(p, dict)]


def _is_editable_root(package: dict[str, object]) -> bool:
    source = package.get("source")
    return isinstance(source, dict) and "editable" in source


def _uv_lock_root_package(packages: Sequence[dict[str, object]]) -> dict[str, object]:
    """Return the single editable-root entry that carries requires-dist."""
    roots = [p for p in packages if _is_editable_root(p)]
    if len(roots) != 1:
        raise LockfileAuditError(
            f"uv.lock must contain exactly one editable root package (found {len(roots)})"
        )
    return roots[0]


def _locked_contract(root_package: dict[str, object]) -> set[Coordinate]:
    metadata = root_package.get("metadata")
    requires = metadata.get("requires-dist") if isinstance(metadata, dict) else None
    if not isinstance(requires, list):
        raise LockfileAuditError("uv.lock root package has no metadata.requires-dist")
    contract = set()
    for entry in requires:
        if isinstance(entry, dict) and "name" in entry:
            spec = str(SpecifierSet(str(entry.get("specifier", ""))))
            extras = frozenset(str(x) for x in entry.get("extras", []))
            contract.add((normalize_name(str(entry["name"])), spec, extras))
    return contract


def _audit_uv_resolutions(
    packages: Sequence[dict[str, object]], declared: set[Coordinate]
) -> list[Violation]:
    versions: dict[str, list[str]] = {}
    for package in packages:
        name = normalize_name(str(package.get("name", "")))
        version = str(package.get("version", ""))
        if name and version:
            versions.setdefault(name, []).append(version)
    violations: list[Violation] = []
    for name, spec, _ in sorted(declared):
        resolved = versions.get(name, [])
        if not resolved:
            message = f"declared package {name} is not resolved anywhere in the lock"
            violations.append(Violation(UV_LOCK_RELPATH.name, message))
            continue
        bad = sorted(v for v in resolved if v not in SpecifierSet(spec))
        if bad:
            joined = ", ".join(bad)
            message = f"resolved {name} {joined} violates the declared bound {spec!r}"
            violations.append(Violation(UV_LOCK_RELPATH.name, message))
    return violations


def _audit_uv_lock(root: Path, manifest: dict[str, object]) -> list[Violation]:
    packages = _load_uv_lock_packages(root)
    declared = _declared_contract(manifest)
    locked = _locked_contract(_uv_lock_root_package(packages))
    violations = [
        Violation(
            UV_LOCK_RELPATH.name,
            f"pyproject declares {name}{_extras_label(extras)} {spec!r} but the "
            "uv.lock root metadata is stale; regenerate with 'uv lock'",
        )
        for name, spec, extras in sorted(declared - locked)
    ]
    violations += [
        Violation(
            UV_LOCK_RELPATH.name,
            f"uv.lock root metadata declares {name}{_extras_label(extras)} "
            f"{spec!r}, absent from pyproject.toml",
        )
        for name, spec, extras in sorted(locked - declared)
    ]
    return violations + _audit_uv_resolutions(packages, declared)


def _extras_label(extras: Iterable[str]) -> str:
    joined = ",".join(sorted(extras))
    return f"[{joined}]" if joined else ""


def run_audit(root: Path) -> list[Violation]:
    """Audit the dependency artifacts under ``root``; return findings."""
    manifest = _load_manifest(root)
    violations = _audit_exact_pins(root)
    violations += _audit_lock_against_declarations(root)
    violations += _audit_cross_locks(root)
    violations += _audit_registry_only(root, manifest)
    violations += _audit_specifiers(root)
    violations += _audit_uv_lock(root, manifest)
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    try:
        violations = run_audit(args.root)
    except LockfileAuditError as exc:
        logger.error("lockfile audit could not run: %s", exc)
        return 1
    for violation in violations:
        logger.error("%s", violation)
    if violations:
        return 1
    logger.info("lockfile consistency audit passed")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())

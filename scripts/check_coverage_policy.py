#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any, TypedDict

import defusedxml.ElementTree as ET

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _strict_float(value: Any, name: str) -> float:
    """Return ``value`` as float, rejecting bool and non-numeric input (Tools #6320)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def coverage_floor(pyproject: Path = PYPROJECT) -> float:
    """Return the single repo-wide floor: ``[tool.coverage.report] fail_under``.

    This is the only place the floor is declared (Tools #4913); CI enforces it
    through ``coverage report`` on the combined full-suite data and this script
    reads it so the policy gate can never disagree with pytest-cov. Fails
    closed: a missing, bool, non-numeric, or out-of-range floor is an error,
    never a silent 0 (Tools #6320).
    """
    with pyproject.open("rb") as handle:
        data = tomllib.load(handle)
    report = data.get("tool", {}).get("coverage", {}).get("report", {})
    if "fail_under" not in report:
        raise ValueError(
            "pyproject [tool.coverage.report] fail_under is missing; "
            "the coverage floor must be declared there (Tools #4913)"
        )
    floor = _strict_float(report["fail_under"], "fail_under")
    if not 0.0 < floor <= 100.0:
        raise ValueError(f"fail_under must be in (0, 100], got {floor}")
    return floor


def validate_policy(
    policy: dict[str, Any], baseline: dict[str, Any], floor: float
) -> list[str]:
    """Return fail-closed config errors for the policy/baseline/floor trio.

    A baseline below ``floor`` must never lower the gate, ``max_total_drop``
    must be a bounded non-negative drop, and every per-package ratchet must
    be in (0, 100] (Tools #6320).
    """
    failures: list[str] = []
    if "minimum_total_percent" in policy:
        failures.append(
            "minimum_total_percent must not be declared in the policy file; "
            "the floor is pyproject [tool.coverage.report] fail_under (Tools #4913)"
        )
    try:
        baseline_total = _strict_float(
            baseline.get("total_percent"), "baseline total_percent"
        )
    except ValueError as exc:
        failures.append(str(exc))
        baseline_total = 0.0
    else:
        if not 0.0 <= baseline_total <= 100.0:
            failures.append(f"baseline total_percent {baseline_total} outside [0, 100]")
        elif baseline_total < floor:
            failures.append(
                f"baseline total_percent {baseline_total}% below floor {floor}%; "
                "the baseline must never lower the required floor"
            )
    try:
        max_drop = _strict_float(
            policy.get("max_total_drop_percent"), "max_total_drop_percent"
        )
    except ValueError as exc:
        failures.append(str(exc))
    else:
        if not 0.0 <= max_drop <= 100.0:
            failures.append(f"max_total_drop_percent {max_drop} outside [0, 100]")
    tracked = policy.get("tracked_packages", {})
    if not isinstance(tracked, dict):
        failures.append("tracked_packages must be an object")
    else:
        for package, threshold in tracked.items():
            try:
                value = _strict_float(threshold, f"tracked_packages[{package!r}]")
            except ValueError as exc:
                failures.append(str(exc))
                continue
            if not 0.0 < value <= 100.0:
                failures.append(
                    f"tracked package {package} threshold {value} outside (0, 100]"
                )
    return failures


class CoverageStats(TypedDict):
    total_percent: float
    package_percent: dict[str, float]


def _pct(x: float) -> float:
    return round(x * 100.0, 2)


def _coverage_path_candidates(filename: str, sources: list[str]) -> set[str]:
    """Return normalized coverage paths that may match repo-relative policies."""
    normalized = filename.replace("\\", "/")
    candidates = {normalized}
    cwd = Path.cwd()
    for source in sources:
        source_path = Path(source)
        combined = source_path / filename
        try:
            candidates.add(combined.resolve().relative_to(cwd).as_posix())
        except (OSError, ValueError):
            candidates.add(str(combined).replace("\\", "/"))
    return candidates


def _effective_total_floor(min_total: float, baseline_total: float) -> float:
    """Return the enforced total floor.

    The pyproject floor is the binding minimum; a stale or edited baseline
    below it is a config error (see ``validate_policy``), never a lowering
    of the gate (Tools #6320).
    """
    return min_total


def parse_coverage(coverage_file: Path, tracked_prefixes: list[str]) -> CoverageStats:
    root = ET.parse(coverage_file).getroot()
    total_line_rate = float(root.attrib.get("line-rate", "0"))
    sources = [
        source.text
        for source in root.findall(".//sources/source")
        if source.text is not None
    ]

    per_prefix = {p: {"covered": 0, "valid": 0} for p in tracked_prefixes}

    for cls in root.findall(".//class"):
        filename = cls.attrib.get("filename", "")
        path_candidates = _coverage_path_candidates(filename, sources)
        lines = cls.findall("./lines/line")
        valid = len(lines)
        covered = sum(1 for ln in lines if int(ln.attrib.get("hits", "0")) > 0)
        for prefix in tracked_prefixes:
            if any(
                path == prefix or path.startswith(f"{prefix}/")
                for path in path_candidates
            ):
                per_prefix[prefix]["covered"] += covered
                per_prefix[prefix]["valid"] += valid

    package_pct: dict[str, float] = {}
    for prefix, stats in per_prefix.items():
        valid = stats["valid"]
        package_pct[prefix] = _pct((stats["covered"] / valid) if valid else 0.0)

    return {"total_percent": _pct(total_line_rate), "package_percent": package_pct}


def _changed_tracked_packages(
    changed_files: Path | None,
    tracked_packages: dict[str, Any],
) -> set[str] | None:
    """Return tracked packages touched by this change, or None for full enforcement."""
    if changed_files is None:
        return None
    if not changed_files.exists():
        return set()

    changed = [
        line.strip().replace("\\", "/")
        for line in changed_files.read_text(encoding="utf-8").splitlines()
    ]
    return {
        package
        for package in tracked_packages
        if any(path == package or path.startswith(f"{package}/") for path in changed)
    }


def _should_enforce_total_coverage(changed_tracked_packages: set[str] | None) -> bool:
    """Return whether total coverage floors apply for this policy run."""
    return changed_tracked_packages is None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage-file", default="coverage.xml")
    ap.add_argument("--policy-file", default="config/coverage_policy.json")
    ap.add_argument("--baseline-file", default="config/coverage_baseline.json")
    ap.add_argument(
        "--pyproject",
        default=str(PYPROJECT),
        help="pyproject.toml carrying [tool.coverage.report] fail_under (the floor).",
    )
    ap.add_argument("--output-json", default="coverage_trend.json")
    ap.add_argument(
        "--changed-files",
        default=None,
        help=(
            "Optional newline-delimited changed-file list. When provided, "
            "per-package thresholds are enforced only for tracked packages "
            "touched by the change."
        ),
    )
    args = ap.parse_args()

    policy: dict[str, Any] = json.loads(
        Path(args.policy_file).read_text(encoding="utf-8")
    )
    baseline: dict[str, Any] = json.loads(
        Path(args.baseline_file).read_text(encoding="utf-8")
    )

    policy_packages = policy.get("tracked_packages", {})
    tracked_packages = policy_packages if isinstance(policy_packages, dict) else {}
    tracked = [str(package) for package in tracked_packages]
    changed_tracked_packages = _changed_tracked_packages(
        Path(args.changed_files) if args.changed_files else None,
        tracked_packages,
    )
    current = parse_coverage(Path(args.coverage_file), tracked)

    try:
        min_total = coverage_floor(Path(args.pyproject))
    except ValueError as exc:
        sys.stderr.write(f"Coverage policy failed:\n- {exc}\n")
        return 1
    config_failures = validate_policy(policy, baseline, min_total)
    if config_failures:
        sys.stderr.write("Coverage policy failed:\n")
        for item in config_failures:
            sys.stderr.write(f"- {item}\n")
        return 1
    max_drop = _strict_float(
        policy.get("max_total_drop_percent"), "max_total_drop_percent"
    )
    baseline_total = _strict_float(
        baseline.get("total_percent"), "baseline total_percent"
    )

    failures: list[str] = []
    total = current["total_percent"]
    effective_min_total = _effective_total_floor(min_total, baseline_total)
    if _should_enforce_total_coverage(changed_tracked_packages):
        if total < effective_min_total:
            failures.append(
                f"total coverage {total}% below effective minimum "
                f"{effective_min_total}% (target {min_total}%)"
            )
        if total < (baseline_total - max_drop):
            failures.append(
                f"total coverage {total}% regressed beyond allowed drop ({baseline_total}% -> {baseline_total - max_drop}%)"
            )

    pkg_current = current["package_percent"]
    for pkg, threshold in tracked_packages.items():
        if changed_tracked_packages is not None and pkg not in changed_tracked_packages:
            continue
        cur = float(pkg_current.get(pkg, 0.0))
        if cur < float(threshold):
            failures.append(
                f"package {pkg} coverage {cur}% below threshold {threshold}%"
            )

    Path(args.output_json).write_text(
        json.dumps(current, indent=2) + "\n", encoding="utf-8"
    )

    sys.stdout.write("Coverage policy evaluation:\n")
    sys.stdout.write(f"- total: {total}%\n")
    for pkg, value in pkg_current.items():
        sys.stdout.write(f"- {pkg}: {value}%\n")
    if changed_tracked_packages is not None:
        packages = ", ".join(sorted(changed_tracked_packages)) or "none"
        sys.stdout.write(f"- changed tracked packages: {packages}\n")
        sys.stdout.write(
            "- total coverage floor: skipped for changed-file scoped run\n"
        )

    if failures:
        sys.stderr.write("Coverage policy failed:\n")
        for item in failures:
            sys.stderr.write(f"- {item}\n")
        return 1

    sys.stdout.write("Coverage policy passed.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

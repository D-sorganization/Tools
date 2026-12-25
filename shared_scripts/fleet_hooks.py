#!/usr/bin/env python3
"""Portable fleet hook checks used by Repository_Management templates.

The checks in this module are intentionally fast and deterministic. They are
meant to catch failures that should never reach CI, while leaving matrix,
container, integration, and deployment checks to GitHub Actions.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import ModuleType

logger = logging.getLogger(__name__)

ROOT = Path.cwd()

# Root entries exempt from the scratch-suffix check in check_root_clutter.
ROOT_ALLOWLIST = {
    ".gitignore",
    ".pre-commit-config.yaml",
    "AGENTS.md",
    "CLAUDE.md",
    "LICENSE",
    "Makefile",
    "README.md",
    "SPEC.md",
    "pyproject.toml",
    "requirements.txt",
    "uv.lock",
    # Legitimate root entries in any Rust-bearing repo (issue #4486). These are
    # inert under the current deny-scratch default — none of them carries a
    # scratch suffix — and exist so the allowlist is already correct if the
    # stricter deny-unless-allowlisted default is ever adopted.
    "Cargo.toml",
    "Cargo.lock",
    "target",
}
ROOT_SCRATCH_SUFFIXES = {".log", ".tmp", ".bak", ".zip", ".7z"}

DEFAULT_MAX_BYTES = 1_000_000
DEFAULT_MAX_SOURCE_LINES = 1500
OVERSIZED_FILE_BYTE_BASELINES = {
    # Public API baseline for Sidekick AST verification (tracked in Tools #3032).
    # As new subpackages are added (such as mocap #4714, #4727), this tracked AST file
    # scales with the total public symbol surface.
    "tests/sidekick_api_baseline.json": 1_120_000,
    # Public API baseline for swing_sim AST verification.
    "tests/api_baselines/swing_sim_api_baseline.json": 1_100_000,
    # SPEC.md specification document with full fleet-wide changelog history.
    "SPEC.md": 1_200_000,
}
OVERSIZED_SOURCE_LINE_BASELINES = {
    # Legacy MATLAB GUI monolith tracked by Tools #3359. It may be touched for
    # cleanup, but it must not grow beyond this frozen line-count budget.
    (
        "src/media_processing/audio_processor/matlab/audio_signal_processor/gui/"
        "MainWindow.m"
    ): 3528,
    # Legacy Modern Robotics compatibility module tracked in
    # scripts/monolith_baseline.txt. It may be touched for contract cleanup,
    # but cannot grow beyond this frozen budget without a split.
    "src/rotation_converter/modern_robotics.py": 2130,
}

SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".go",
    ".h",
    ".hpp",
    ".js",
    ".jsx",
    ".m",
    ".py",
    ".rs",
    ".ts",
    ".tsx",
}
SOURCE_PREFIXES = ("src/", "app/", "backend/", "frontend/", "scripts/")
DOC_GOVERNANCE_PREFIXES = ("docs/adr/", "docs/architecture/adr/")
DEPENDENCY_MANIFESTS = (
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
)
BANNED_WORKFLOW_TOKENS = ("d-sorg-fleet-14core",)
ALLOWED_WORKFLOW_TOKENS = {
    ("Bot-CI-Trigger.yml", "d-sorg-fleet-14core"),
    ("heavy-integration-tests.yml", "d-sorg-fleet-14core"),
    ("heavy-tests-opt-in.yml", "d-sorg-fleet-14core"),
}
BARE_EXCEPT_RE = re.compile(r"^\s*except\s*:\s*(?:#.*)?$")


def _run(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    # Decode explicitly as UTF-8 with replacement rather than inheriting the
    # locale codec. On Windows that default is cp1252, which raises
    # UnicodeDecodeError partway through any `git show`/`git diff` output
    # carrying a character it cannot map -- and SPEC.md is 3 MB of em dashes,
    # arrows and box characters. Matches Repository_Management's copy.
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _git_files(args: Sequence[str]) -> list[str]:
    result = _run(["git", *args])
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def staged_files() -> list[str]:
    return _git_files(["diff", "--cached", "--name-only", "--diff-filter=ACMR"])


def changed_files() -> list[str]:
    """Return files changed in the current event scope.

    Scope, in priority order:

    1. Staged (``git diff --cached``) — pre-commit.
    2. Working-tree diff vs ``HEAD`` (``git diff HEAD``) — pre-commit when
       the user did ``git add -p`` and left some changes unstaged.
    3. ``@{upstream}..HEAD`` — pre-push when the tracking ref is set.
    4. ``origin/main...HEAD`` — pre-push fallback when no upstream is set.

    Returns an empty list when no scope is detectable (clean tree, no
    upstream, etc.). Callers must treat empty as "nothing to check".

    The historical ``ls-files`` fallback that scanned the entire working
    tree was the leading cause of agents reaching for ``--no-verify``:
    it surfaced pre-existing grandfathered violations on every clean
    commit. It is intentionally removed — if your diff is empty, the
    hook is a no-op.
    """
    files = set(staged_files())
    files.update(_git_files(["diff", "--name-only", "--diff-filter=ACMR", "HEAD"]))
    if not files:
        files.update(
            _git_files(
                ["diff", "--name-only", "--diff-filter=ACMR", "@{upstream}..HEAD"]
            )
        )
    if not files:
        files.update(
            _git_files(
                ["diff", "--name-only", "--diff-filter=ACMR", "origin/main...HEAD"]
            )
        )
    return sorted(files)


def existing(paths: Iterable[str]) -> list[Path]:
    return [ROOT / path for path in paths if (ROOT / path).is_file()]


def rel(path: Path) -> str:
    return path.as_posix()


def repo_rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def is_source(path: str) -> bool:
    posix = path.replace("\\", "/")
    suffix = Path(posix).suffix.lower()
    return suffix in SOURCE_SUFFIXES and (
        posix.startswith(SOURCE_PREFIXES)
        or posix.startswith("tests/")
        or posix.startswith(".github/workflows/")
    )


def fail_or_warn(title: str, failures: list[str], warn_only: bool) -> int:
    if not failures:
        return 0
    label = "WARNING" if warn_only else "ERROR"
    log_fn = logger.warning if warn_only else logger.error
    log_fn("%s: %s", label, title)
    for failure in failures:
        log_fn("  - %s", failure)
    return 0 if warn_only else 1


def check_file_size(args: argparse.Namespace) -> int:
    failures: list[str] = []
    for path in existing(changed_files()):
        if ".git/" in rel(path) or "node_modules/" in rel(path):
            continue
        size = path.stat().st_size
        oversized_byte_baseline = OVERSIZED_FILE_BYTE_BASELINES.get(repo_rel(path))
        if oversized_byte_baseline is not None:
            if size > oversized_byte_baseline:
                failures.append(
                    f"{rel(path)} is {size} bytes; baseline is {oversized_byte_baseline}"
                )
        elif size > args.max_bytes:
            failures.append(f"{rel(path)} is {size} bytes; limit is {args.max_bytes}")
            continue
        if path.suffix.lower() in SOURCE_SUFFIXES:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                lines = text.count("\n") + 1
            except OSError:
                continue
            oversized_baseline = OVERSIZED_SOURCE_LINE_BASELINES.get(repo_rel(path))
            if oversized_baseline is not None:
                if lines > oversized_baseline:
                    failures.append(
                        f"{rel(path)} has {lines} lines; baseline is "
                        f"{oversized_baseline}"
                    )
                continue
            if lines > args.max_source_lines:
                failures.append(
                    f"{rel(path)} has {lines} lines; limit is {args.max_source_lines}"
                )
    return fail_or_warn("file size budget exceeded", failures, args.warn_only)


def check_spec_freshness(args: argparse.Namespace) -> int:
    spec = ROOT / "SPEC.md"
    if not spec.exists():
        return 0
    files = staged_files() or changed_files()
    source_changes = [path for path in files if is_source(path)]
    if not source_changes or "SPEC.md" in files or _has_valid_fragment(files):
        return 0
    sample = ", ".join(source_changes[:5])
    failures = [f"source/config changed without staging SPEC.md: {sample}"]
    return fail_or_warn("SPEC.md freshness boundary", failures, args.warn_only)


def _fragment_findings(files: Sequence[str]) -> tuple[int, list[str]]:
    """Validate the change fragments present in an event's changed-file scope."""
    module = _load_sibling_module("changes_fragment")
    fragments = [
        path for path in files if path.replace("\\", "/").startswith("changes/")
    ]
    if module is None:
        return len(fragments), (
            ["shared_scripts/changes_fragment.py was not shipped to this repository"]
            if fragments
            else []
        )
    in_scope = [
        path
        for path in fragments
        if module.is_fragment_path(path) and (ROOT / path).is_file()
    ]
    failures = [
        f"{path}: {finding}"
        for path in in_scope
        for finding in module.validate_fragment_file(ROOT / path)
    ]
    return len(in_scope), failures


def _has_valid_fragment(files: Sequence[str]) -> bool:
    """A valid fragment replaces the direct SPEC edit for a source change."""
    count, failures = _fragment_findings(files)
    return count > 0 and not failures


def _load_sibling_module(name: str) -> ModuleType | None:
    """Load an optional shared validator next to this vendored hook module."""
    module_path = Path(__file__).with_name(f"{name}.py")
    if not module_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"_fleet_{name}", module_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_spec_changelog() -> ModuleType | None:
    """Load the portable change-log helper, or ``None`` if it was not shipped."""
    return _load_sibling_module("spec_changelog")


def _spec_text_at(ref: str) -> str | None:
    result = _run(["git", "show", f"{ref}:SPEC.md"])
    return result.stdout if result.returncode == 0 else None


def _changelog_base_ref() -> str:
    """The ref whose SPEC.md counts as "before" this change.

    ``changed_files()`` reports either the working-tree diff against ``HEAD``
    or, on a clean tree, a committed range (``@{upstream}..HEAD``, else
    ``origin/main...HEAD``). ``HEAD`` is the correct baseline only in the first
    case: once the change is committed, ``HEAD`` *is* the new file, so
    comparing SPEC.md against itself finds no added row and the check fails on
    a change that plainly added one. A CI checkout is always clean, so taking
    ``HEAD`` unconditionally would fail the gate on every pull request.
    """
    override = os.environ.get("FLEET_HOOK_FROM_REF")
    if override:
        return override
    if staged_files() or _git_files(["diff", "--name-only", "HEAD"]):
        return "HEAD"
    for candidate in ("@{upstream}", "origin/main"):
        result = _run(["git", "merge-base", candidate, "HEAD"])
        base = result.stdout.strip()
        if result.returncode == 0 and base:
            return base
    return "HEAD"


def check_spec_changelog(args: argparse.Namespace) -> int:
    """Enforce PR-keyed SPEC.md change-log rows (Repository_Management#1520).

    Rows are ``| YYYY-MM-DD | #<pr> | summary |``. There is no serial version
    to collide on and no header field to keep in lockstep, so two concurrent
    pull requests cannot conflict by construction. What is still enforced:

    * the table parses and every row is well formed;
    * a PR key is never reused (a second row for the same pull request means
      somebody copied a row instead of editing their own);
    * a change that touches source/config **and** SPEC.md actually adds a row,
      which is the requirement the old gate existed to impose.
    """
    spec = ROOT / "SPEC.md"
    if not spec.exists():
        return 0
    module = _load_spec_changelog()
    if module is None:
        return fail_or_warn(
            "SPEC.md change-log checker missing",
            ["shared_scripts/spec_changelog.py was not shipped to this repository"],
            True,
        )

    failures: list[str] = []
    after = spec.read_text(encoding="utf-8")
    try:
        changelog = module.parse_changelog(after)
    except module.SpecChangelogError as exc:
        return fail_or_warn(
            "SPEC.md change-log boundary",
            [f"SPEC.md: {exc}"],
            args.warn_only,
        )

    failures.extend(module.validate(changelog))

    files = staged_files() or changed_files()
    if "SPEC.md" in files and any(is_source(path) for path in files):
        before = _spec_text_at(_changelog_base_ref())
        if before is not None and not module.rows_added(before, after):
            failures.append(
                "SPEC.md was edited alongside source/config changes but no "
                "change-log row was added. Add one row for your pull request: "
                "| YYYY-MM-DD | #<pr> | summary |"
            )

    return fail_or_warn("SPEC.md change-log boundary", failures, args.warn_only)


def check_adr_readme(args: argparse.Namespace) -> int:
    files = staged_files() or changed_files()
    adr_changes = [
        path
        for path in files
        if path.endswith(".md")
        and any(
            path.replace("\\", "/").startswith(prefix)
            for prefix in DOC_GOVERNANCE_PREFIXES
        )
        and not path.endswith("README.md")
    ]
    if not adr_changes:
        return 0
    readmes = [prefix + "README.md" for prefix in DOC_GOVERNANCE_PREFIXES]
    if any((ROOT / readme).exists() and readme in files for readme in readmes):
        return 0
    failures = [f"ADR changed without staging ADR README: {', '.join(adr_changes[:5])}"]
    return fail_or_warn("ADR README sync boundary", failures, args.warn_only)


def check_workflow_inventory(args: argparse.Namespace) -> int:
    workflow_dir = ROOT / ".github" / "workflows"
    if not workflow_dir.exists():
        return 0
    failures: list[str] = []
    for path in sorted(workflow_dir.glob("*.y*ml")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for token in BANNED_WORKFLOW_TOKENS:
                if token in line and (path.name, token) not in ALLOWED_WORKFLOW_TOKENS:
                    failures.append(f"{rel(path)}:{line_no} contains {token!r}")
    return fail_or_warn("workflow inventory drift", failures, args.warn_only)


def check_error_handling(args: argparse.Namespace) -> int:
    failures: list[str] = []
    for path in existing(changed_files()):
        if path.suffix.lower() != ".py":
            continue
        for line_no, line in enumerate(
            path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
        ):
            if BARE_EXCEPT_RE.match(line):
                failures.append(f"{rel(path)}:{line_no} uses bare except")
    return fail_or_warn("error-handling ratchet failed", failures, args.warn_only)


def check_root_clutter(args: argparse.Namespace) -> int:
    """Reject scratch/output files staged at the repo root.

    Note the direction of the test: this is *deny-scratch*, not
    *deny-unless-allowlisted*. ``ROOT_ALLOWLIST`` therefore only exempts an
    entry from the suffix check below — it is not the set of things permitted
    at the root. Inverting that default would newly reject 30-40 tracked,
    ordinary root files (``.gitattributes``, ``.gitmodules``, ``.editorconfig``,
    ...) in every fleet repo; see issue #4486 for the measurements and for the
    ``--warn-only`` rollout that any such change needs.
    """
    failures: list[str] = []
    for path in staged_files():
        posix = path.replace("\\", "/")
        if "/" in posix or posix in ROOT_ALLOWLIST:
            continue
        if Path(posix).suffix.lower() in ROOT_SCRATCH_SUFFIXES:
            failures.append(f"{posix} looks like root-level scratch/output")
    return fail_or_warn("repo root clutter", failures, args.warn_only)


def check_dependency_direction(args: argparse.Namespace) -> int:
    """Catch obvious shared/provider direction mistakes.

    This is intentionally light. Repo-specific architecture tests should own the
    full dependency graph.
    """
    failures: list[str] = []
    for path in existing(changed_files()):
        posix = rel(path)
        if "src/shared/" not in posix or path.suffix.lower() != ".py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        banned = (
            "from tools",
            "import tools",
            "from gasification",
            "from upstream_drift",
        )
        for token in banned:
            if token in text:
                failures.append(
                    f"{posix} appears to import downstream package {token!r}"
                )
    return fail_or_warn("dependency direction ratchet failed", failures, args.warn_only)


MAX_PIP_AUDIT_IGNORE_WINDOW_DAYS = 14


class PipAuditIgnoreError(ValueError):
    """Raised when a CI pip-audit ignore is malformed, undated, or expired."""


@dataclass(frozen=True)
class PipAuditIgnore:
    """Validated, time-bounded ``--ignore-vuln`` waiver from the CI workflow."""

    vuln_id: str
    added: date
    expires: date
    reason: str
    comment_block: tuple[str, ...]


def _extract_pip_audit_step(workflow_text: str) -> str:
    _, sep, after = workflow_text.partition("- name: Security Scan (pip-audit)")
    return after.partition("- name:")[0] if sep else ""


def _raw_pip_audit_ignore_ids(step: str) -> list[str]:
    command_lines = "\n".join(
        line for line in step.splitlines() if not line.strip().startswith("#")
    )
    return re.findall(r"--ignore-vuln(?:\s+|=)\s*([^\s\\]+)", command_lines)


def _extract_comment_paragraph(lines: Sequence[str], anchor: int) -> tuple[str, ...]:
    def _is_text_comment(idx: int) -> bool:
        stripped = lines[idx].strip()
        return stripped.startswith("#") and stripped != "#"

    start = anchor
    while start > 0 and _is_text_comment(start - 1):
        start -= 1
    end = anchor + 1
    while end < len(lines) and _is_text_comment(end):
        end += 1
    return tuple(lines[start:end])


def _find_dated_ignore_line(
    lines: Sequence[str], vuln: str
) -> tuple[int, str, str] | None:
    date_text = r"\d{4}-\d{2}-\d{2}"
    pattern = re.compile(
        rf"{re.escape(vuln)}.*?(?:added|since|dated)\s+({date_text}).*?"
        rf"(?:expires?|until)\s+({date_text})",
        re.IGNORECASE,
    )
    for idx, line in enumerate(lines):
        if line.strip().startswith("#") and (match := pattern.search(line)):
            return idx, match.group(1), match.group(2)
    return None


def _validate_ignore_args(today: date | None, max_window_days: int) -> None:
    """Reject non-integer windows (bool/float/str/NaN/inf) and non-date today."""
    if type(max_window_days) is not int or max_window_days < 0:
        raise ValueError("max_window_days must be a non-negative integer")
    if today is not None and type(today) is not date:
        raise ValueError("today must be a datetime.date or None")


def _parse_ignore_entry(
    step: str, vuln: str, *, today: date | None, max_window_days: int
) -> PipAuditIgnore:
    vuln_id_re = re.compile(r"^(?:CVE-\d{4}-\d{4,7}|GHSA(?:-[a-z0-9]{4}){3})$")
    if not vuln_id_re.fullmatch(vuln):
        raise PipAuditIgnoreError(
            f"{vuln}: only concrete CVE/GHSA ids may be ignored (no wildcards)"
        )
    lines = step.splitlines()
    found = _find_dated_ignore_line(lines, vuln)
    if found is None:
        raise PipAuditIgnoreError(
            f"{vuln}: missing or undated justification comment "
            "(expected added and expires YYYY-MM-DD dates)"
        )
    anchor, added_text, expires_text = found
    try:
        added = date.fromisoformat(added_text)
        expires = date.fromisoformat(expires_text)
    except ValueError as exc:
        raise PipAuditIgnoreError(f"{vuln}: invalid date in ignore comment") from exc
    if not 0 <= (expires - added).days <= max_window_days:
        raise PipAuditIgnoreError(
            f"{vuln}: window {added} to {expires} is not within {max_window_days} days"
        )
    if today is not None and added > today:
        raise PipAuditIgnoreError(
            f"{vuln}: ignore added {added} is in the future (today {today}); "
            "not yet active"
        )
    if today is not None and today > expires:
        raise PipAuditIgnoreError(f"{vuln}: ignore expired on {expires}; remove it")
    block = _extract_comment_paragraph(lines, anchor)
    reason = ""
    for line in block:
        if match := re.match(r"\s*#\s*Reason:\s*(\S.*)", line):
            reason = match.group(1).strip()
            break
    return PipAuditIgnore(vuln, added, expires, reason, block)


def parse_pip_audit_ignores(
    step: str,
    *,
    today: date | None = None,
    max_window_days: int = MAX_PIP_AUDIT_IGNORE_WINDOW_DAYS,
) -> list[PipAuditIgnore]:
    """Parse and validate every ``--ignore-vuln`` entry in *step*.

    Preconditions: ``step`` is a string, ``max_window_days`` is an
    ``int`` >= 0 (bool/float/str/NaN/inf rejected), and ``today`` is a
    ``datetime.date`` or None.
    Postconditions: returns one validated entry per declared flag in order.
    """
    if not isinstance(step, str):
        raise ValueError("step must be a string")
    _validate_ignore_args(today, max_window_days)
    raw_ids = _raw_pip_audit_ignore_ids(step)
    if len(raw_ids) != len(set(raw_ids)):
        raise PipAuditIgnoreError("duplicate --ignore-vuln entries")
    entries = [
        _parse_ignore_entry(step, vuln, today=today, max_window_days=max_window_days)
        for vuln in raw_ids
    ]
    assert len(entries) == len(raw_ids)
    return entries


def pip_audit_ignore_violations(
    step: str,
    today: date | None = None,
    *,
    max_window_days: int = MAX_PIP_AUDIT_IGNORE_WINDOW_DAYS,
) -> list[str]:
    """Return one message per invalid, undated, or expired ignore in *step*."""
    if not isinstance(step, str):
        raise ValueError("step must be a string")
    _validate_ignore_args(today, max_window_days)
    raw_ids = _raw_pip_audit_ignore_ids(step)
    violations = (
        ["duplicate --ignore-vuln entries"] if len(raw_ids) != len(set(raw_ids)) else []
    )
    for vuln in raw_ids:
        try:
            _parse_ignore_entry(
                step, vuln, today=today, max_window_days=max_window_days
            )
        except PipAuditIgnoreError as exc:
            violations.append(str(exc))
    return violations


def load_ci_pip_audit_ignores(
    root: Path | None = None, *, today: date | None = None
) -> list[PipAuditIgnore]:
    """Load and validate ignores from ``.github/workflows/ci-standard.yml``."""
    workflow = (
        (ROOT if root is None else root) / ".github" / "workflows" / "ci-standard.yml"
    )
    if not workflow.exists():
        return []
    try:
        text = workflow.read_text(encoding="utf-8")
    except OSError:
        logger.warning("could not read %s for pip-audit ignores", workflow)
        return []
    step = _extract_pip_audit_step(text)
    if not step:
        return []
    return parse_pip_audit_ignores(step, today=date.today() if today is None else today)


def _ci_pip_audit_ignores(*, today: date | None = None) -> list[str]:
    return [entry.vuln_id for entry in load_ci_pip_audit_ignores(ROOT, today=today)]


def check_dependency_audit(args: argparse.Namespace) -> int:
    if shutil.which("pip-audit") is None:
        return fail_or_warn(
            "pip-audit unavailable",
            ["install pip-audit or run through the pre-commit hook environment"],
            args.warn_only,
        )
    manifests = [path for path in DEPENDENCY_MANIFESTS if (ROOT / path).exists()]
    if not manifests:
        return 0
    if (ROOT / "requirements.txt").exists():
        cmd = ["pip-audit", "-r", "requirements.txt", "--progress-spinner", "off"]
    else:
        cmd = ["pip-audit", "--progress-spinner", "off"]
    try:
        ignores = _ci_pip_audit_ignores()
    except PipAuditIgnoreError as exc:
        return fail_or_warn(
            "invalid pip-audit ignore in CI workflow",
            [str(exc)],
            args.warn_only,
        )
    for vuln in ignores:
        cmd.extend(["--ignore-vuln", vuln])
    result = _run(cmd)
    if result.returncode == 0:
        return 0
    output = (result.stdout + result.stderr).strip()
    return fail_or_warn("Python dependency audit failed", [output], args.warn_only)


CHECKS = {
    "file-size": check_file_size,
    "spec-freshness": check_spec_freshness,
    "spec-changelog": check_spec_changelog,
    "adr-readme": check_adr_readme,
    "workflow-inventory": check_workflow_inventory,
    "error-handling": check_error_handling,
    "root-clutter": check_root_clutter,
    "dependency-direction": check_dependency_direction,
    "dependency-audit": check_dependency_audit,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", nargs="+", choices=sorted(CHECKS) + ["fast", "push"])
    parser.add_argument("--warn-only", action="store_true")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument(
        "--max-source-lines",
        type=int,
        default=DEFAULT_MAX_SOURCE_LINES,
    )
    args = parser.parse_args(argv)

    selected: list[str] = []
    for check in args.checks:
        if check == "fast":
            selected.extend(
                [
                    "file-size",
                    "spec-freshness",
                    "spec-changelog",
                    "adr-readme",
                    "workflow-inventory",
                    "error-handling",
                    "root-clutter",
                    "dependency-direction",
                ]
            )
        elif check == "push":
            selected.extend(["fast", "dependency-audit"])
        else:
            selected.append(check)
    if "fast" in selected:
        selected.remove("fast")
        selected.extend(
            [
                "file-size",
                "spec-freshness",
                "spec-changelog",
                "adr-readme",
                "workflow-inventory",
                "error-handling",
                "root-clutter",
                "dependency-direction",
            ]
        )

    status = 0
    for check in dict.fromkeys(selected):
        status |= CHECKS[check](args)
    if status == 0:
        logger.info("Fleet hook checks passed.")
    return status


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    raise SystemExit(main())

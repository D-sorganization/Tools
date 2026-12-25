"""Offline retention-window, expiry and staleness gate for ai_backend wheels.

Refs #5684. Consumes a captured Actions artifact snapshot (what
``gh api /repos/.../actions/artifacts`` emits, joined to the native matrix
ledger) and asks whether every retained native Windows/macOS wheel still sits in
a retention window that is long enough, self-consistent and not about to be
silently deleted. Exit codes: 0 passed, 1 findings, 2 contract or schema error.
Checks are explicit ``if not cond: _reject(...)`` because the gate runs under
``python -O``, where ``assert`` disappears. Verdicts are recomputed from the
timestamps and wheel tags: a record that self-reports ``expired: false`` is
never believed, since the job that wrote that field is the job that benefits
from a pass. A non-compliant retention window suppresses that artifact's
expiry/staleness verdicts -- a record that can never reach its retention floor
already failed, and recounting it would inflate the backlog the warning window
measures. An absent OS family is a finding rather than a smaller matrix, and a
runner label must belong to an authorized native pool, so neither a shortened
snapshot nor an unknown build host can read as compliant.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NoReturn

SUPPORTED_PYTHON_TAGS: tuple[str, ...] = ("cp310", "cp311", "cp312", "cp313")
SCHEMA_VERSION: int = 1
HONEST_OPEN_BLOCKER: str = "MISSING_NATIVE_RUNNER_CAPACITY"
WINDOWS_PLATFORM: str = "win_amd64"
NATIVE_OS_FAMILIES: tuple[str, ...] = ("windows", "darwin")
CELL_OS_FAMILIES: dict[str, str] = {"windows": "windows", "macos": "darwin"}
CELL_STATUSES: tuple[str, ...] = ("OPEN", "RETAINED")
SECONDS_PER_DAY: float = 86400.0
DEFAULT_MIN_RETENTION_DAYS: int = 90
DEFAULT_WARN_BEFORE_EXPIRY_DAYS: float = 14.0
DEFAULT_MAX_AGE_DAYS: float = 76.0
DEFAULT_WINDOW_TOLERANCE_DAYS: float = 1.0
# Runner pools whose hosts may attest a native Windows/Darwin wheel build.
# Membership is an allowlist: a label that no registered pool owns is refused,
# so an unregistered or renamed pool can never turn a foreign build into
# retained native evidence. Extend deliberately when a pool is registered.
AUTHORIZED_RUNNER_STEMS: dict[str, tuple[str, ...]] = {
    "windows": ("d-sorg-win", "fleet-win"),
    "macos": ("d-sorg-mac", "fleet-mac"),
}
# Tokens that describe a host which is not the native machine (#5684): a
# container, emulator or Linux box cannot evidence a native wheel even when it
# carries an authorized pool stem.
_REFUSED_RUNNER_TOKENS: frozenset[str] = frozenset(
    {"docker", "podman", "qemu", "wsl", "vm", "kvm", "emul", "linux", "ubuntu"}
)
_LABEL_TOKEN_SPLIT = re.compile(r"[._-]+")
# A runner label is a lowercase slug: uppercase, whitespace, "/" or any other
# separator would otherwise evade the refused-token split below.
_RUNNER_LABEL_SHAPE = re.compile(r"[a-z0-9][a-z0-9._-]*")

_WheelTag = tuple[str, str, str]
NUMERIC = "INVALID_NUMERIC_FIELD"
TIMESTAMP = "INVALID_TIMESTAMP"
SCHEMA = "INVALID_SCHEMA"
SPOOF = "CROSS_COMPILED_OR_LINUX_RENAMED"
DRIFT = "WHEEL_METADATA_TAG_MISMATCH"
NO_METADATA = "MISSING_RETENTION_METADATA"
TOO_SHORT = "RETENTION_WINDOW_TOO_SHORT"
INCONSISTENT = "RETENTION_WINDOW_INCONSISTENT"
EXPIRED = "ARTIFACT_EXPIRED"
SOON = "EXPIRING_SOON"
STALE = "ARTIFACT_STALE"
BAD_OPEN = "INVALID_OPEN_CELL"
INCOMPLETE = "INCOMPLETE_INTERPRETER_MATRIX"
MISSING_FAMILY = "MISSING_OS_FAMILY"
MATLAB_RUNNER = "FORBIDDEN_MATLAB_RUNNER"
HOSTED_RUNNER = "FORBIDDEN_HOSTED_RUNNER"
UNAUTHORIZED_RUNNER = "UNAUTHORIZED_RUNNER_LABEL"
IDENTITY = "CELL_ARTIFACT_IDENTITY_MISMATCH"

_MACOS_PLATFORM = re.compile(r"^macosx_\d+_\d+_(arm64|x86_64|universal2)$")
_MATLAB_PATTERN = re.compile(r"matlab", re.IGNORECASE)
_HOSTED_PATTERN = re.compile(r"^(ubuntu|windows|macos)-", re.IGNORECASE)
# Linux-rename markers; "any"/"none" are refused by the tag-shape check instead.
_LINUX_MARKERS: tuple[str, ...] = ("manylinux", "musllinux", "linux_", "_linux")


class RetentionGateContractError(ValueError):
    """Raised when the snapshot or the policy violates this gate's inputs."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"[{code}] {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """Thresholds for the retention floor, the expiry warning and staleness."""

    min_retention_days: int = DEFAULT_MIN_RETENTION_DAYS
    warn_before_expiry_days: float = DEFAULT_WARN_BEFORE_EXPIRY_DAYS
    max_age_days: float = DEFAULT_MAX_AGE_DAYS
    window_consistency_tol_days: float = DEFAULT_WINDOW_TOLERANCE_DAYS

    def __post_init__(self) -> None:
        floor = _require_int(self.min_retention_days, "min_retention_days", 1)
        warn = _require_float(self.warn_before_expiry_days, "warn window")
        if warn < 0.0 or warn >= float(floor):
            _reject(NUMERIC, "warn window must lie in [0, min_retention_days)")
        if _require_float(self.max_age_days, "max_age_days") <= 0.0:
            _reject(NUMERIC, "max_age_days must be > 0")
        if _require_float(self.window_consistency_tol_days, "tolerance") < 0.0:
            _reject(NUMERIC, "tolerance must be >= 0")


@dataclass(frozen=True, slots=True, order=True)
class RetentionFinding:
    """One deterministic defect addressed to a cell target or a family."""

    target_id: str
    code: str
    detail: str


_Verdict = tuple[str, str, str, bool, list[RetentionFinding]]


@dataclass(frozen=True, slots=True)
class RetentionGateReport:
    """Flat DTO for CI; ``passed`` is true only when no finding was recorded."""

    passed: bool
    evaluated_at_utc: str
    retained_count: int
    open_count: int
    expiring_soon_count: int
    findings: tuple[RetentionFinding, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)


def _reject(code: str, detail: str) -> NoReturn:
    raise RetentionGateContractError(code, detail)


def _found(target: str, code: str, detail: str) -> RetentionFinding:
    return RetentionFinding(target, code, detail)


def _require_int(value: object, field: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _reject(NUMERIC, f"{field} must be an int >= {minimum}, got {value!r}")
    _require_float(value, field)
    return value


def _require_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _reject(NUMERIC, f"{field} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        _reject(NUMERIC, f"{field} is too large to be a finite number")
    if not math.isfinite(number):
        _reject(NUMERIC, f"{field} must be finite, got {value!r}")
    return number


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _reject(SCHEMA, f"{field} must be a non-empty string")
    return value.strip()


def _text(record: Mapping[str, Any], key: str, target: str) -> str:
    return _require_str(record.get(key), f"{target} {key}")


def _count(record: Mapping[str, Any], key: str, target: str) -> int:
    return _require_int(record.get(key), f"{target} {key}", 1)


def _require_utc(moment: object, field: str) -> dt.datetime:
    if not isinstance(moment, dt.datetime) or moment.tzinfo is None:
        _reject(TIMESTAMP, f"{field} must be timezone-aware")
    if moment.utcoffset() != dt.timedelta(0):
        _reject(TIMESTAMP, f"{field} must be UTC")
    return moment


def _parse_utc(raw: object, field: str) -> dt.datetime:
    if not isinstance(raw, str) or not raw.strip():
        _reject(TIMESTAMP, f"{field} must be an ISO-8601 string")
    # Python 3.10 rejects the trailing "Z" that the Actions API emits.
    text = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        moment = dt.datetime.fromisoformat(text)
    except ValueError:
        _reject(TIMESTAMP, f"{field} is not ISO-8601: {raw!r}")
    return _require_utc(moment, field)


def _days(start: dt.datetime, end: dt.datetime) -> float:
    return (end - start).total_seconds() / SECONDS_PER_DAY


def _split_tag(raw: str) -> _WheelTag | None:
    parts = raw.removesuffix(".whl").split("-")
    return (parts[-3], parts[-2], parts[-1]) if len(parts) >= 3 else None


def _native_violation(tag: _WheelTag | None, claimed: str, os_name: str) -> str:
    """Return why ``tag`` is not native Windows/Darwin evidence, "" if it is."""
    if tag is None:
        return "the wheel tag has no python-abi-platform triple"
    python_tag, abi_tag, platform = tag
    if python_tag != claimed:
        return f"the cell claims {claimed}, the wheel is {python_tag}"
    if python_tag not in SUPPORTED_PYTHON_TAGS or abi_tag != python_tag:
        return f"{python_tag}-{abi_tag} is not a cp310-cp313 abi pair"
    windows = platform == WINDOWS_PLATFORM
    if not windows and _MACOS_PLATFORM.match(platform) is None:
        return f"{platform} is not a Windows/Darwin platform tag"
    family = os_name.lower()
    if family not in NATIVE_OS_FAMILIES or (family == "windows") is not windows:
        return f"os_family '{os_name}' contradicts platform '{platform}'"
    return ""


def _family_of(target: str) -> str:
    return target.partition("-")[0]


def _authorized_runner_label(family: str, label: str) -> bool:
    """Return True only for a lowercase label owned by an authorized pool."""
    if _RUNNER_LABEL_SHAPE.fullmatch(label) is None:
        return False
    tokens = [token for token in _LABEL_TOKEN_SPLIT.split(label) if token]
    if any(token.lower() in _REFUSED_RUNNER_TOKENS for token in tokens):
        return False
    for stem in AUTHORIZED_RUNNER_STEMS.get(family, ()):
        if label == stem or (
            label.startswith(f"{stem}-") and len(label) > len(stem) + 1
        ):
            return True
    return False


def _governance_findings(
    target: str, record: Mapping[str, Any]
) -> list[RetentionFinding]:
    label = _text(record, "runner_label", target)
    if _MATLAB_PATTERN.search(label):
        return [_found(target, MATLAB_RUNNER, f"reserved runner '{label}'")]
    if _HOSTED_PATTERN.match(label):
        return [_found(target, HOSTED_RUNNER, f"hosted spending '{label}'")]
    family = _family_of(target)
    if _authorized_runner_label(family, label):
        return []
    detail = f"'{label}' is not an authorized {family or 'native'} runner label"
    return [_found(target, UNAUTHORIZED_RUNNER, detail)]


def _authenticity_findings(
    target: str, record: Mapping[str, Any]
) -> list[RetentionFinding]:
    filename = _text(record, "wheel_filename", target)
    metadata = _text(record, "wheel_metadata_tag", target)
    claimed = _text(record, "python_tag", target)
    os_name = _text(record, "os_family", target)
    wheel_tag = _split_tag(filename)
    reasons: list[str] = []
    if record.get("cross_compiled") is True:
        reasons.append("the record reports cross_compiled")
    lowered = f"{filename} {metadata}".lower()
    markers = [marker for marker in _LINUX_MARKERS if marker in lowered]
    if markers:
        reasons.append(f"linux tag marker(s) {markers}")
    violation = _native_violation(wheel_tag, claimed, os_name)
    if violation:
        reasons.append(violation)
    findings: list[RetentionFinding] = []
    if reasons:
        findings.append(_found(target, SPOOF, f"'{filename}': {'; '.join(reasons)}"))
    if wheel_tag != _split_tag(metadata):
        findings.append(_found(target, DRIFT, f"dist-info tag '{metadata}'"))
    return findings


def _identity_findings(
    target: str, record: Mapping[str, Any]
) -> list[RetentionFinding]:
    """Bind the artifact to the cell it is credited to in the matrix."""
    interpreter = target.rpartition("-")[2]
    family = CELL_OS_FAMILIES.get(target.partition("-")[0])
    python_tag = _text(record, "python_tag", target)
    os_name = _text(record, "os_family", target)
    if python_tag == interpreter and os_name.lower() == family:
        return []
    detail = f"artifact is {os_name}/{python_tag}, not this cell's platform"
    return [_found(target, IDENTITY, detail)]


def _validity_findings(
    target: str, age: float, left: float, policy: RetentionPolicy
) -> tuple[list[RetentionFinding], bool]:
    if left <= 0.0:
        detail = f"validity ended {-left:.2f}d ago, window is half-open"
        return [_found(target, EXPIRED, detail)], False
    warn = policy.warn_before_expiry_days
    limit = policy.max_age_days
    soon = left <= warn
    findings: list[RetentionFinding] = []
    if soon:
        findings.append(_found(target, SOON, f"{left:.2f}d left, warns at {warn}d"))
    if age > limit:
        findings.append(_found(target, STALE, f"{age:.2f}d old, limit {limit}d"))
    return findings, soon


def _window_findings(
    target: str, record: Mapping[str, Any], now: dt.datetime, policy: RetentionPolicy
) -> tuple[list[RetentionFinding], bool]:
    created_at = record.get("created_at")
    expires_at = record.get("expires_at")
    declared = record.get("retention_days")
    if created_at is None or expires_at is None or declared is None:
        detail = "created_at, expires_at and retention_days must be explicit"
        return [_found(target, NO_METADATA, detail)], False
    created = _parse_utc(created_at, f"{target} created_at")
    expires = _parse_utc(expires_at, f"{target} expires_at")
    days = _count(record, "retention_days", target)
    if expires <= created:
        _reject(TIMESTAMP, f"{target} expires_at must follow created_at")
    if created > now:
        _reject(TIMESTAMP, f"{target} created_at is after the evaluation instant")
    span = _days(created, expires)
    floor = policy.min_retention_days
    if days < floor or span < float(floor):
        detail = f"{days}d declared, {span:.2f}d span, floor is {floor}d"
        return [_found(target, TOO_SHORT, detail)], False
    if abs(span - float(days)) > policy.window_consistency_tol_days:
        detail = f"{days}d declared but timestamps span {span:.2f}d"
        return [_found(target, INCONSISTENT, detail)], False
    return _validity_findings(target, _days(created, now), _days(now, expires), policy)


def _evaluate_cell(
    cell: Mapping[str, Any], now: dt.datetime, policy: RetentionPolicy
) -> _Verdict:
    target = _require_str(cell.get("target_id"), "cells[].target_id")
    head, separator, tail = target.rpartition("-")
    family, interpreter = (head or target, tail if separator else "")
    status = _require_str(cell.get("status"), f"{target} status").upper()
    if status not in CELL_STATUSES:
        _reject(SCHEMA, f"{target} status must be OPEN or RETAINED")
    if status == "OPEN":
        artifact_free = cell.get("artifact") is None
        honest = artifact_free and cell.get("blocker_code") == HONEST_OPEN_BLOCKER
        if honest:
            return (status, family, interpreter, False, [])
        detail = f"OPEN cells need no artifact and blocker {HONEST_OPEN_BLOCKER}"
        return (status, family, interpreter, False, [_found(target, BAD_OPEN, detail)])
    record = cell.get("artifact")
    if not isinstance(record, Mapping):
        _reject(SCHEMA, f"{target} is RETAINED without an artifact record")
    _count(record, "artifact_id", target)
    findings = _governance_findings(target, record)
    findings.extend(_authenticity_findings(target, record))
    findings.extend(_identity_findings(target, record))
    window, soon = _window_findings(target, record, now, policy)
    findings.extend(window)
    return (status, family, interpreter, soon, findings)


def _matrix_findings(families: Mapping[str, set[str]]) -> list[RetentionFinding]:
    required = set(SUPPORTED_PYTHON_TAGS)
    findings: list[RetentionFinding] = []
    declared = {_family_of(name) for name in families}
    for missing in sorted(set(CELL_OS_FAMILIES) - declared):
        detail = f"no {missing} cells were captured in this snapshot"
        findings.append(_found(missing, MISSING_FAMILY, detail))
    for name, seen in sorted(families.items()):
        if not required <= seen:
            detail = f"covers {sorted(seen)}, needs {sorted(required)}"
            findings.append(_found(name, INCOMPLETE, detail))
    return findings


def _require_cells(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    version = _require_int(payload.get("schema_version"), "schema_version", 0)
    if version != SCHEMA_VERSION:
        _reject(SCHEMA, f"schema_version must be {SCHEMA_VERSION}")
    cells = payload.get("cells")
    if not isinstance(cells, (list, tuple)) or not cells:
        _reject(SCHEMA, "cells must be a non-empty sequence of objects")
    if not all(isinstance(cell, Mapping) for cell in cells):
        _reject(SCHEMA, "every cells[] entry must be an object")
    targets = [str(cell.get("target_id")).strip() for cell in cells]
    if len(set(targets)) != len(targets):
        _reject(SCHEMA, "cells[].target_id values must be unique")
    return [dict(cell) for cell in cells]


def evaluate_retention_snapshot(
    payload: Mapping[str, Any],
    *,
    now_utc: dt.datetime,
    policy: RetentionPolicy | None = None,
) -> RetentionGateReport:
    """Recompute every retention verdict for ``payload`` at ``now_utc``.

    Raises :class:`RetentionGateContractError` when the snapshot or policy is
    untrustworthy and records findings (never raises) for retention defects.
    ``payload`` is never mutated and findings are sorted, so equal input
    always prints equal JSON.
    """
    now = _require_utc(now_utc, "now_utc")
    active = policy or RetentionPolicy()
    findings: list[RetentionFinding] = []
    families: dict[str, set[str]] = {}
    retained = opened = soon = 0
    for cell in _require_cells(payload):
        status, family, interpreter, expiring, found = _evaluate_cell(cell, now, active)
        findings.extend(found)
        retained += status == "RETAINED"
        opened += status == "OPEN"
        soon += expiring
        families.setdefault(family, set()).add(interpreter)
    findings.extend(_matrix_findings(families))
    ordered = tuple(sorted(findings))
    return RetentionGateReport(
        passed=not ordered,
        evaluated_at_utc=now.isoformat(),
        retained_count=retained,
        open_count=opened,
        expiring_soon_count=soon,
        findings=ordered,
    )


def _error_document(detail: str, code: str) -> str:
    body = {"kind": "contract_error", "code": code, "detail": detail, "passed": False}
    return json.dumps(body, sort_keys=True, allow_nan=False)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate over ``--input`` at ``--now-utc``; print one JSON document."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--input", required=True, type=Path, help="snapshot JSON")
    parser.add_argument("--now-utc", required=True, help="evaluation instant, ISO-8601")
    args = parser.parse_args(argv)
    try:
        loaded = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            _reject(SCHEMA, "the snapshot root must be an object")
        report = evaluate_retention_snapshot(
            loaded, now_utc=_parse_utc(args.now_utc, "now_utc")
        )
    except (RetentionGateContractError, OSError, ValueError) as exc:
        code = getattr(exc, "code", SCHEMA)
        detail = getattr(exc, "detail", str(exc))
        sys.stdout.write(_error_document(detail, code) + "\n")
        return 2
    sys.stdout.write(report.to_json() + "\n")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())

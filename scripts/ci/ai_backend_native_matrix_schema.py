"""Non-CLI evidence-document schema for the 3x4 ai_backend wheel matrix (#5684).

This module validates the matrix *evidence document* shape (including BLOCKED
cells for unprovisioned runners) and recomputes cell counts strictly from
validated cells. It has no CLI entrypoint and cannot issue a closure verdict:
:mod:`scripts.ci.validate_ai_backend_native_matrix` supplies the canonical
policy and remains the sole receipt- and manifest-backed closure authority.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

SCHEMA_VERSION: int = 1
SYS_PLATFORMS: dict[str, str] = {
    "linux": "linux",
    "windows": "win32",
    "macos": "darwin",
}
MIN_WHEEL_SIZE_BYTES: int = 1024
# GitHub Releases caps a single asset at 2 GiB, so a larger wheel cannot be
# distributed; the bound also keeps arbitrary-precision ints out of reports.
MAX_WHEEL_SIZE_BYTES: int = 2**31 - 1
BLOCKER_CODE_MISSING_CAPACITY: str = "MISSING_NATIVE_RUNNER_CAPACITY"
BLOCKED_NULL_FIELDS: tuple[str, ...] = (
    "sys_platform",
    "wheel_tag",
    "runner_label",
    "runner_arch",
    "sha256",
    "size_bytes",
    "parity_max_abs_diff",
    "parity_max_rel_diff",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class MatrixPolicy:
    """Canonical gate policy injected by ``validate_ai_backend_native_matrix``."""

    required_oses: tuple[str, ...]
    required_pythons: tuple[str, ...]
    max_parity_abs_diff: float
    max_parity_rel_diff: float
    platform_tag_is_supported: Callable[[str, object, object], bool]
    runner_label_is_native: Callable[[str, object], bool]

    def expected_cell_keys(self) -> frozenset[tuple[str, str]]:
        """Return the exact OS x Python matrix bijection keys."""
        return frozenset(
            (os_name, py_ver)
            for os_name in self.required_oses
            for py_ver in self.required_pythons
        )

    def python_cp_tag(self, py_ver: str) -> str:
        """Return the expected CPython ABI tag for ``py_ver``."""
        return f"cp{py_ver.replace('.', '')}"


class MatrixValidationError(ValueError):
    """Structured fail-closed contract violation for native wheel matrix evidence."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, str]:
        """Serialize error into a canonical machine-readable dictionary."""
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class CapacityBlocker:
    """Structured blocker record for an unprovisioned native OS/Python cell."""

    os: str
    python_version: str
    code: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Serialize blocker into a canonical dictionary."""
        return {
            "code": self.code,
            "os": self.os,
            "python_version": self.python_version,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class MatrixEvaluation:
    """Recomputed shape evaluation of a 3x4 evidence document (never a closure)."""

    qualified_count: int
    blocked_count: int
    all_cells_qualified: bool
    blockers: tuple[CapacityBlocker, ...]
    is_closure: bool = False

    def __post_init__(self) -> None:
        if self.is_closure is not False:
            _fail(
                "NON_AUTHORITATIVE_CLOSURE",
                "evidence-document schema evaluation cannot issue a closure verdict",
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize evaluation into a canonical JSON-ready dictionary."""
        return {
            "all_cells_qualified": self.all_cells_qualified,
            "blocked_count": self.blocked_count,
            "blockers": [b.to_dict() for b in self.blockers],
            "is_closure": False,
            "qualified_count": self.qualified_count,
        }


def _fail(code: str, detail: str) -> NoReturn:
    raise MatrixValidationError(code, detail)


def _require_int(
    name: str, val: object, *, min_v: int, max_v: int | None = None
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        _fail("INVALID_NUMERIC_FIELD", f"{name} must be a non-bool integer")
    if val < min_v or (max_v is not None and val > max_v):
        _fail("INVALID_NUMERIC_FIELD", f"{name} value {val} out of range")
    return val


def _require_finite_float(
    name: str, val: object, *, min_v: float, max_v: float
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        _fail("INVALID_NUMERIC_FIELD", f"{name} must be a finite non-bool number")
    try:
        numeric = float(val)
    except OverflowError:
        _fail("INVALID_NUMERIC_FIELD", f"{name} overflows float range")
    if not math.isfinite(numeric) or numeric < min_v or numeric > max_v:
        _fail("INVALID_NUMERIC_FIELD", f"{name} value {numeric} out of finite range")
    return numeric


def _validate_governance(payload: Mapping[str, object]) -> None:
    gov = payload.get("governance")
    if not isinstance(gov, Mapping):
        _fail("FORBIDDEN_RUNNER_POLICY", "governance must be a mapping")
    for key in ("matlab_runner_repurposed", "hosted_runners_enabled"):
        if gov.get(key) is not False:
            _fail("FORBIDDEN_RUNNER_POLICY", f"governance.{key} must be strictly False")


def _check_runner_label(os_name: str, label: object, policy: MatrixPolicy) -> str:
    if not isinstance(label, str) or not policy.runner_label_is_native(os_name, label):
        _fail("FORBIDDEN_RUNNER_POLICY", f"forbidden runner_label: {label!r}")
    return label


def _validate_wheel_tag(
    cell: Mapping[str, object], os_name: str, py_ver: str, policy: MatrixPolicy
) -> None:
    wheel_tag = cell.get("wheel_tag")
    runner_arch = cell.get("runner_arch")
    if not isinstance(wheel_tag, str) or len(wheel_tag.split("-")) != 3:
        _fail("SPOOFED_NATIVE_PROVENANCE", f"malformed wheel_tag: {wheel_tag!r}")
    py_tag, abi_tag, plat_tag = wheel_tag.split("-")
    cp_tag = policy.python_cp_tag(py_ver)
    if {"any", "none"} & {py_tag, abi_tag, plat_tag}:
        _fail("SPOOFED_NATIVE_PROVENANCE", f"pure-Python tag forbidden: {wheel_tag!r}")
    if py_tag != cp_tag or abi_tag != cp_tag:
        _fail("SPOOFED_NATIVE_PROVENANCE", f"ABI mismatch for {py_ver}: {wheel_tag!r}")
    if not policy.platform_tag_is_supported(os_name, plat_tag, runner_arch):
        _fail(
            "SPOOFED_NATIVE_PROVENANCE",
            f"platform {plat_tag!r} is not a supported {os_name} native tag",
        )


def _validate_qualified_cell(
    cell: Mapping[str, object], os_name: str, py_ver: str, policy: MatrixPolicy
) -> str:
    """Validate one QUALIFIED cell and return its wheel digest."""
    if cell.get("blocker") is not None:
        _fail("INVALID_BLOCKER_RECORD", f"qualified ({os_name}, {py_ver}) has blocker")
    expected_sys = SYS_PLATFORMS[os_name]
    if cell.get("sys_platform") != expected_sys:
        _fail("SPOOFED_NATIVE_PROVENANCE", f"sys_platform != {expected_sys!r}")
    _validate_wheel_tag(cell, os_name, py_ver, policy)
    _check_runner_label(os_name, cell.get("runner_label"), policy)
    sha = cell.get("sha256")
    if not isinstance(sha, str) or not _SHA256_RE.match(sha):
        _fail("SPOOFED_NATIVE_PROVENANCE", f"invalid sha256 for ({os_name}, {py_ver})")
    _require_int(
        "size_bytes",
        cell.get("size_bytes"),
        min_v=MIN_WHEEL_SIZE_BYTES,
        max_v=MAX_WHEEL_SIZE_BYTES,
    )
    _require_finite_float(
        "parity_max_abs_diff",
        cell.get("parity_max_abs_diff"),
        min_v=0.0,
        max_v=policy.max_parity_abs_diff,
    )
    _require_finite_float(
        "parity_max_rel_diff",
        cell.get("parity_max_rel_diff"),
        min_v=0.0,
        max_v=policy.max_parity_rel_diff,
    )
    return sha


def _validate_blocked_cell(
    cell: Mapping[str, object], os_name: str, py_ver: str
) -> CapacityBlocker:
    for field in BLOCKED_NULL_FIELDS:
        if cell.get(field) is not None:
            _fail(
                "INVALID_BLOCKER_RECORD", f"blocked ({os_name}, {py_ver}) sets {field}"
            )
    blocker = cell.get("blocker")
    if not isinstance(blocker, Mapping) or set(blocker.keys()) != {"code", "reason"}:
        _fail(
            "INVALID_BLOCKER_RECORD", f"blocked ({os_name}, {py_ver}) malformed blocker"
        )
    code, reason = blocker.get("code"), blocker.get("reason")
    if code != BLOCKER_CODE_MISSING_CAPACITY:
        _fail("INVALID_BLOCKER_RECORD", f"unsupported blocker code: {code!r}")
    if not isinstance(reason, str) or not reason.strip():
        _fail("INVALID_BLOCKER_RECORD", f"blocked ({os_name}, {py_ver}) empty reason")
    return CapacityBlocker(
        os=os_name, python_version=py_ver, code=code, reason=reason.strip()
    )


def _evaluate_cells(
    raw_cells: Sequence[object], policy: MatrixPolicy
) -> tuple[int, tuple[CapacityBlocker, ...]]:
    expected_keys = policy.expected_cell_keys()
    seen: set[tuple[str, str]] = set()
    digests: dict[str, tuple[str, str]] = {}
    qualified = 0
    blockers: list[CapacityBlocker] = []
    for cell in raw_cells:
        if not isinstance(cell, Mapping):
            _fail("INCOMPLETE_MATRIX", "every matrix cell must be a mapping")
        os_name, py_ver = cell.get("os"), cell.get("python_version")
        if not isinstance(os_name, str) or not isinstance(py_ver, str):
            _fail("INCOMPLETE_MATRIX", "cell os and python_version must be strings")
        key = (os_name, py_ver)
        if key not in expected_keys or key in seen:
            _fail("INCOMPLETE_MATRIX", f"invalid or duplicate cell key: {key!r}")
        seen.add(key)
        status = cell.get("status")
        if status == "QUALIFIED":
            digest = _validate_qualified_cell(cell, os_name, py_ver, policy)
            holder = digests.get(digest)
            if holder is not None:
                _fail(
                    "SPOOFED_NATIVE_PROVENANCE",
                    f"sha256 reused by {holder[0]}/{holder[1]} and {os_name}/{py_ver}",
                )
            digests[digest] = (os_name, py_ver)
            qualified += 1
        elif status == "BLOCKED":
            blockers.append(_validate_blocked_cell(cell, os_name, py_ver))
        else:
            _fail("INVALID_BLOCKER_RECORD", f"invalid status {status!r} for {key!r}")
    if seen != expected_keys:
        _fail("INCOMPLETE_MATRIX", "matrix does not cover exact 3x4 OS x Python keys")
    ordered = tuple(
        sorted(
            blockers,
            key=lambda b: (
                policy.required_oses.index(b.os),
                policy.required_pythons.index(b.python_version),
            ),
        )
    )
    return qualified, ordered


def validate_evidence_document(
    payload: Mapping[str, object], *, policy: MatrixPolicy
) -> MatrixEvaluation:
    """Validate a 3x4 evidence document and recompute non-closure cell counts."""
    if not isinstance(payload, Mapping):
        _fail("INCOMPLETE_MATRIX", "payload must be a mapping")
    _require_int(
        "schema_version",
        payload.get("schema_version"),
        min_v=SCHEMA_VERSION,
        max_v=SCHEMA_VERSION,
    )
    _validate_governance(payload)
    expected_count = len(policy.expected_cell_keys())
    raw_cells = payload.get("cells")
    if not isinstance(raw_cells, list) or len(raw_cells) != expected_count:
        _fail(
            "INCOMPLETE_MATRIX",
            f"cells must be a list of {expected_count} entries",
        )
    qualified, blockers = _evaluate_cells(raw_cells, policy)
    blocked = len(blockers)
    return MatrixEvaluation(
        qualified_count=qualified,
        blocked_count=blocked,
        all_cells_qualified=blocked == 0 and qualified == expected_count,
        blockers=blockers,
        is_closure=False,
    )


def _reject_json_constant(token: str) -> NoReturn:
    _fail("INVALID_NUMERIC_FIELD", f"non-finite JSON constant forbidden: {token!r}")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        _fail("INVALID_INPUT", "duplicate key in JSON object")
    return result


def load_evidence_document(input_path: Path) -> Mapping[str, object]:
    """Load an evidence-document JSON object with strict numeric and key checks."""
    try:
        data = json.loads(
            input_path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_json_object,
        )
    except MatrixValidationError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail("INVALID_INPUT", f"failed to read JSON from {input_path}: {exc}")
    if not isinstance(data, Mapping):
        _fail("INCOMPLETE_MATRIX", "JSON root must be an object")
    return data


def extract_complete_evidence_digests(
    payload: Mapping[str, object], *, policy: MatrixPolicy
) -> tuple[MatrixEvaluation, dict[tuple[str, str], str]]:
    """Validate an evidence document and return its evaluation and qualified digests."""
    evaluation = validate_evidence_document(payload, policy=policy)
    raw_cells = payload.get("cells")
    digests: dict[tuple[str, str], str] = {}
    if isinstance(raw_cells, list):
        for cell in raw_cells:
            if isinstance(cell, Mapping) and cell.get("status") == "QUALIFIED":
                digests[(str(cell["os"]), str(cell["python_version"]))] = str(
                    cell["sha256"]
                )
    return evaluation, digests


def format_evidence_precheck(
    input_path: Path, *, policy: MatrixPolicy
) -> tuple[int, str, str]:
    """Run non-authoritative evidence-document pre-check and return (rc, out, err)."""
    try:
        report = validate_evidence_document(
            load_evidence_document(input_path), policy=policy
        )
    except MatrixValidationError as exc:
        err = json.dumps(exc.to_dict(), sort_keys=True, allow_nan=False) + "\n"
        return 1, "", err
    out = json.dumps(report.to_dict(), sort_keys=True, allow_nan=False) + "\n"
    return 0, out, ""

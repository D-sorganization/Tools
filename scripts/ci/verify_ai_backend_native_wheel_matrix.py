"""Fail-closed 3x4 native wheel matrix validator for ai_backend (#5684)."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

SCHEMA_VERSION: int = 1
REQUIRED_OSES: tuple[str, ...] = ("linux", "windows", "macos")
REQUIRED_PYTHONS: tuple[str, ...] = ("3.10", "3.11", "3.12", "3.13")
EXPECTED_CELL_KEYS: frozenset[tuple[str, str]] = frozenset(
    (os_name, py_ver) for os_name in REQUIRED_OSES for py_ver in REQUIRED_PYTHONS
)
PYTHON_TO_CP_TAG: dict[str, str] = {
    py: f"cp{py.replace('.', '')}" for py in REQUIRED_PYTHONS
}
OS_PLATFORM_RULES: dict[str, tuple[str, re.Pattern[str]]] = {
    "linux": (
        "linux",
        re.compile(r"^(?:manylinux[0-9a-z_]+|linux_x86_64|linux_aarch64)$"),
    ),
    "windows": ("win32", re.compile(r"^win_amd64$")),
    "macos": ("darwin", re.compile(r"^macosx_\d+_\d+_(?:arm64|x86_64|universal2)$")),
}
MIN_WHEEL_SIZE_BYTES: int = 1024
MAX_PARITY_ABS_DIFF: float = 1e-5
BLOCKER_CODE_MISSING_CAPACITY: str = "MISSING_NATIVE_RUNNER_CAPACITY"
BLOCKED_NULL_FIELDS: tuple[str, ...] = (
    "sys_platform",
    "wheel_tag",
    "runner_label",
    "sha256",
    "size_bytes",
    "parity_max_abs_diff",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HOSTED_RUNNER_RE = re.compile(r"^(?:ubuntu|windows|macos)-", re.IGNORECASE)
_MATLAB_RUNNER_RE = re.compile(r"matlab", re.IGNORECASE)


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
    """Recomputed evaluation of the 3x4 native wheel qualification matrix."""

    qualified_count: int
    blocked_count: int
    ready_to_close: bool
    blockers: tuple[CapacityBlocker, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize evaluation into a canonical JSON-ready dictionary."""
        return {
            "blocked_count": self.blocked_count,
            "blockers": [b.to_dict() for b in self.blockers],
            "qualified_count": self.qualified_count,
            "ready_to_close": self.ready_to_close,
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


def _check_runner_label(label: object) -> str:
    if not isinstance(label, str) or not label.strip():
        _fail("FORBIDDEN_RUNNER_POLICY", "runner_label must be a non-empty string")
    if _MATLAB_RUNNER_RE.search(label) or _HOSTED_RUNNER_RE.match(label):
        _fail("FORBIDDEN_RUNNER_POLICY", f"forbidden runner_label: {label!r}")
    return label


def _validate_wheel_tag(os_name: str, py_ver: str, wheel_tag: object) -> None:
    if not isinstance(wheel_tag, str) or len(wheel_tag.split("-")) != 3:
        _fail("SPOOFED_NATIVE_PROVENANCE", f"malformed wheel_tag: {wheel_tag!r}")
    py_tag, abi_tag, plat_tag = wheel_tag.split("-")
    cp_tag = PYTHON_TO_CP_TAG[py_ver]
    if {"any", "none"} & {py_tag, abi_tag, plat_tag}:
        _fail("SPOOFED_NATIVE_PROVENANCE", f"pure-Python tag forbidden: {wheel_tag!r}")
    if py_tag != cp_tag or abi_tag != cp_tag:
        _fail("SPOOFED_NATIVE_PROVENANCE", f"ABI mismatch for {py_ver}: {wheel_tag!r}")
    if not OS_PLATFORM_RULES[os_name][1].match(plat_tag):
        _fail("SPOOFED_NATIVE_PROVENANCE", f"platform {plat_tag!r} != {os_name}")


def _validate_qualified_cell(
    cell: Mapping[str, object], os_name: str, py_ver: str
) -> None:
    if cell.get("blocker") is not None:
        _fail("INVALID_BLOCKER_RECORD", f"qualified ({os_name}, {py_ver}) has blocker")
    expected_sys = OS_PLATFORM_RULES[os_name][0]
    if cell.get("sys_platform") != expected_sys:
        _fail("SPOOFED_NATIVE_PROVENANCE", f"sys_platform != {expected_sys!r}")
    _validate_wheel_tag(os_name, py_ver, cell.get("wheel_tag"))
    _check_runner_label(cell.get("runner_label"))
    sha = cell.get("sha256")
    if not isinstance(sha, str) or not _SHA256_RE.match(sha):
        _fail("SPOOFED_NATIVE_PROVENANCE", f"invalid sha256 for ({os_name}, {py_ver})")
    _require_int("size_bytes", cell.get("size_bytes"), min_v=MIN_WHEEL_SIZE_BYTES)
    _require_finite_float(
        "parity_max_abs_diff",
        cell.get("parity_max_abs_diff"),
        min_v=0.0,
        max_v=MAX_PARITY_ABS_DIFF,
    )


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
    raw_cells: Sequence[object],
) -> tuple[int, tuple[CapacityBlocker, ...]]:
    seen: set[tuple[str, str]] = set()
    qualified = 0
    blockers: list[CapacityBlocker] = []
    for cell in raw_cells:
        if not isinstance(cell, Mapping):
            _fail("INCOMPLETE_MATRIX", "every matrix cell must be a mapping")
        os_name, py_ver = cell.get("os"), cell.get("python_version")
        if not isinstance(os_name, str) or not isinstance(py_ver, str):
            _fail("INCOMPLETE_MATRIX", "cell os and python_version must be strings")
        key = (os_name, py_ver)
        if key not in EXPECTED_CELL_KEYS or key in seen:
            _fail("INCOMPLETE_MATRIX", f"invalid or duplicate cell key: {key!r}")
        seen.add(key)
        status = cell.get("status")
        if status == "QUALIFIED":
            _validate_qualified_cell(cell, os_name, py_ver)
            qualified += 1
        elif status == "BLOCKED":
            blockers.append(_validate_blocked_cell(cell, os_name, py_ver))
        else:
            _fail("INVALID_BLOCKER_RECORD", f"invalid status {status!r} for {key!r}")
    if seen != EXPECTED_CELL_KEYS:
        _fail("INCOMPLETE_MATRIX", "matrix does not cover exact 3x4 OS x Python keys")
    ordered = tuple(
        sorted(
            blockers,
            key=lambda b: (
                REQUIRED_OSES.index(b.os),
                REQUIRED_PYTHONS.index(b.python_version),
            ),
        )
    )
    return qualified, ordered


def verify_native_wheel_matrix(payload: Mapping[str, object]) -> MatrixEvaluation:
    """Validate the 3x4 native wheel matrix and recompute qualification verdicts."""
    if not isinstance(payload, Mapping):
        _fail("INCOMPLETE_MATRIX", "payload must be a mapping")
    _require_int(
        "schema_version",
        payload.get("schema_version"),
        min_v=SCHEMA_VERSION,
        max_v=SCHEMA_VERSION,
    )
    _validate_governance(payload)
    raw_cells = payload.get("cells")
    if not isinstance(raw_cells, list) or len(raw_cells) != len(EXPECTED_CELL_KEYS):
        _fail(
            "INCOMPLETE_MATRIX",
            f"cells must be a list of {len(EXPECTED_CELL_KEYS)} entries",
        )
    qualified, blockers = _evaluate_cells(raw_cells)
    blocked = len(blockers)
    return MatrixEvaluation(
        qualified_count=qualified,
        blocked_count=blocked,
        ready_to_close=blocked == 0 and qualified == len(EXPECTED_CELL_KEYS),
        blockers=blockers,
    )


def _reject_json_constant(token: str) -> NoReturn:
    _fail("INVALID_NUMERIC_FIELD", f"non-finite JSON constant forbidden: {token!r}")


def _load_payload(input_path: Path) -> Mapping[str, object]:
    try:
        data = json.loads(
            input_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except MatrixValidationError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail("INVALID_INPUT", f"failed to read JSON from {input_path}: {exc}")
    if not isinstance(data, Mapping):
        _fail("INCOMPLETE_MATRIX", "JSON root must be an object")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint emitting canonical JSON and deterministic exit codes."""
    parser = argparse.ArgumentParser(
        description="Validate 3x4 ai_backend native wheel matrix."
    )
    parser.add_argument("--input", type=Path, required=True, help="Matrix JSON path.")
    parser.add_argument(
        "--require-complete", action="store_true", help="Exit 2 if blockers remain."
    )
    args = parser.parse_args(argv)
    try:
        report = verify_native_wheel_matrix(_load_payload(args.input))
    except MatrixValidationError as exc:
        sys.stderr.write(
            json.dumps(exc.to_dict(), sort_keys=True, allow_nan=False) + "\n"
        )
        return 1
    sys.stdout.write(
        json.dumps(report.to_dict(), sort_keys=True, allow_nan=False) + "\n"
    )
    return 2 if args.require_complete and not report.ready_to_close else 0


if __name__ == "__main__":
    raise SystemExit(main())

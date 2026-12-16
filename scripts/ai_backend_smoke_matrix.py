"""Build the ai_backend native smoke matrix manifest across CI legs (#5684).

Each native leg submits one ``CellSmokeInput``. This producer rejects spoofed
platforms or wheel tags, MATLAB or GitHub-hosted runner labels, and smoke-parity
drift, then emits the schema_version 2 manifest that
``verify_ai_backend_wheel_manifest`` consumes, filling every cell without
native evidence as honestly OPEN. Guards are ``if ...: raise`` so the contract
holds under ``python -O``; the CLI exits 0 after an atomic write, else 1 with
a JSON error on stderr.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

try:
    from scripts import verify_ai_backend_wheel_manifest as _verifier
except ImportError:  # executed as a file: scripts/ is on sys.path
    import verify_ai_backend_wheel_manifest as _verifier  # type: ignore[no-redef]

__all__ = [
    "CellSmokeInput",
    "SmokeMatrixError",
    "build_smoke_matrix_manifest",
    "main",
    "merge_smoke_manifests",
]

# The local-embeddings parity tolerance the native smoke gate allows.
PARITY_MAX_ABS_DIFF = 1e-5
DEFAULT_BOARD_APPROVAL_REF = "Repository_Management#pending"
_SLUG_BY_PLATFORM = {pair: slug for slug, pair in _verifier.REQUIRED_PLATFORMS.items()}
# A wheel's platform tag must name the native platform it claims to be built on.
_PLATFORM_TAG = {
    "linux-x86_64": re.compile(r"(manylinux\w*|musllinux\w*|linux)_x86_64"),
    "windows-win_amd64": re.compile(r"win_amd64"),
    "macos-arm64": re.compile(r"macosx_\d+_\d+_arm64"),
}


class SmokeMatrixError(RuntimeError):
    """A smoke result or manifest broke the contract; ``code`` is machine-stable."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, str]:
        """Return the error as a JSON-serialisable mapping."""
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True)
class CellSmokeInput:
    """Evidence one native CI leg reports for one (platform, python_tag) cell."""

    expected_os: str
    expected_arch: str
    python_tag: str
    runner_label: str
    observed_os: str
    observed_arch: str
    sysconfig_platform: str
    python_version: str
    wheel_filename: str
    wheel_tag: str
    sha256: str
    size_bytes: int
    qualified_at_utc: str
    tag_congruence: bool
    ai_backend_exports: bool
    rust_adapter_consumption: bool
    local_embeddings_parity: bool
    local_embeddings_max_abs_diff: float


# Postponed annotations make ``field.type`` the literal string "str".
_STR_FIELDS = tuple(f.name for f in fields(CellSmokeInput) if f.type == "str")


def _fail(code: str, detail: str) -> NoReturn:
    raise SmokeMatrixError(code, detail)


def _is_utc_timestamp(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    offset = parsed.utcoffset()
    return offset is not None and offset.total_seconds() == 0


def _utc_timestamp(value: str | None) -> str:
    if value is None:
        return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not _is_utc_timestamp(value):
        _fail("INVALID_ENVELOPE", "generated_at_utc must be a UTC ISO-8601 string")
    return value


def _validate_envelope(git_sha: object, crate_version: object) -> None:
    if not isinstance(git_sha, str) or not _verifier._GIT_SHA.fullmatch(git_sha):
        _fail("INVALID_ENVELOPE", "git_sha must be 40 lowercase hex characters")
    if not isinstance(crate_version, str) or not crate_version.strip():
        _fail("INVALID_ENVELOPE", "crate_version must be a non-empty string")


def _validate_cell_types(cell: object) -> CellSmokeInput:
    if not isinstance(cell, CellSmokeInput):
        _fail("INVALID_CELL_INPUT", "each result must be a CellSmokeInput")
    for name in _STR_FIELDS:
        value = getattr(cell, name)
        if not isinstance(value, str) or not value:
            _fail("INVALID_CELL_INPUT", f"{name} must be a non-empty string")
    if not _is_utc_timestamp(cell.qualified_at_utc):
        _fail("INVALID_CELL_INPUT", "qualified_at_utc must be UTC ISO-8601")
    return cell


def _validate_runner_label(label: str) -> None:
    if _verifier._FORBIDDEN_RUNNER.search(label):
        _fail("FORBIDDEN_RUNNER_LABEL", f"{label!r} is not an approved runner")


def _validate_wheel_filename(name: str) -> None:
    if Path(name).name != name or "\\" in name or not name.endswith(".whl"):
        _fail("INVALID_WHEEL_FILENAME", f"{name!r} must be a bare .whl file name")


def _spoof_problem(cell: CellSmokeInput, slug: str) -> str:
    """Return the first provenance disagreement, or ``""`` when none."""
    parts = cell.wheel_tag.split("-")
    py_tag, abi_tag, platform_tag = parts if len(parts) == 3 else ("", "", "")
    pattern = _PLATFORM_TAG[slug]
    dotted = f"{cell.python_tag[2]}.{cell.python_tag[3:]}."
    checks = (
        (cell.observed_os == cell.expected_os, "observed os differs"),
        (cell.observed_arch == cell.expected_arch, "observed arch differs"),
        (py_tag == abi_tag == cell.python_tag, "wheel_tag python/abi tag differs"),
        (
            all(pattern.fullmatch(tag) for tag in platform_tag.split(".")),
            "wheel_tag platform differs",
        ),
        (
            cell.wheel_filename.endswith(f"-{cell.wheel_tag}.whl"),
            "wheel_filename disagrees with wheel_tag",
        ),
        (cell.python_version.startswith(dotted), "python_version differs"),
    )
    return next((problem for ok, problem in checks if not ok), "")


def _validate_cell_non_spoofing(cell: CellSmokeInput) -> str:
    """Prove the evidence is native to its cell; return the canonical target_id."""
    slug = _SLUG_BY_PLATFORM.get((cell.expected_os, cell.expected_arch))
    if slug is None or cell.python_tag not in _verifier.PYTHON_TAGS:
        _fail("UNKNOWN_TARGET", f"{cell.expected_os}/{cell.expected_arch}")
    target_id = f"{slug}-{cell.python_tag}"
    problem = _spoof_problem(cell, slug)
    if problem:
        _fail("SPOOFED_PLATFORM_OR_TAG", f"{target_id}: {problem}")
    return target_id


def _is_tolerance(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and 0.0 <= value <= PARITY_MAX_ABS_DIFF


def _validate_smoke_parity(cell: CellSmokeInput) -> None:
    size = cell.size_bytes
    checks = (
        (
            all(getattr(cell, name) is True for name in _verifier.SMOKE_CHECKS),
            "every smoke check must be exactly true",
        ),
        (
            isinstance(size, int)
            and not isinstance(size, bool)
            and size >= _verifier.MIN_WHEEL_BYTES,
            "size_bytes must be an int of at least MIN_WHEEL_BYTES",
        ),
        (bool(_verifier._SHA256.fullmatch(cell.sha256)), "sha256 must be 64 hex"),
        (_is_tolerance(cell.local_embeddings_max_abs_diff), "parity diff too large"),
    )
    problem = next((problem for ok, problem in checks if not ok), "")
    if problem:
        _fail("SMOKE_PARITY_VIOLATION", problem)


def _make_open_target(target_id: str, cell: tuple[str, str, str]) -> dict[str, Any]:
    expected_os, expected_arch, python_tag = cell
    return {
        "target_id": target_id,
        "status": "OPEN",
        "expected_os": expected_os,
        "expected_arch": expected_arch,
        "python_tag": python_tag,
        "runner_label": None,
        "observed": None,
        "blocker": {
            "code": _verifier.OPEN_BLOCKER_CODE,
            "detail": "no native runner evidence for this cell",
        },
    }


def _make_qualified_target(cell: CellSmokeInput, target_id: str) -> dict[str, Any]:
    observed = {
        "os": cell.observed_os,
        "arch": cell.observed_arch,
        "sysconfig_platform": cell.sysconfig_platform,
        "python_version": cell.python_version,
        "wheel_filename": cell.wheel_filename,
        "wheel_tag": cell.wheel_tag,
        "sha256": cell.sha256,
        "size_bytes": cell.size_bytes,
        "qualified_at_utc": cell.qualified_at_utc,
        "local_embeddings_max_abs_diff": float(cell.local_embeddings_max_abs_diff),
        "smoke_checks": {name: True for name in _verifier.SMOKE_CHECKS},
    }
    return {
        "target_id": target_id,
        "status": "QUALIFIED",
        "expected_os": cell.expected_os,
        "expected_arch": cell.expected_arch,
        "python_tag": cell.python_tag,
        "runner_label": cell.runner_label,
        "observed": observed,
        "blocker": None,
    }


def _qualify_results(results: Sequence[CellSmokeInput]) -> dict[str, dict[str, Any]]:
    """Validate every native result; return QUALIFIED targets keyed by target_id."""
    qualified: dict[str, dict[str, Any]] = {}
    for raw in results:
        cell = _validate_cell_types(raw)
        _validate_runner_label(cell.runner_label)
        _validate_wheel_filename(cell.wheel_filename)
        target_id = _validate_cell_non_spoofing(cell)
        _validate_smoke_parity(cell)
        if target_id in qualified:
            _fail("DUPLICATE_CELL_RESULT", f"{target_id} reported twice")
        qualified[target_id] = _make_qualified_target(cell, target_id)
    return qualified


def _assemble(
    envelope: dict[str, Any], qualified: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    """Emit the 12-cell manifest and prove the consumer accepts it (postcondition)."""
    targets = [
        qualified.get(target_id) or _make_open_target(target_id, cell)
        for target_id, cell in sorted(_verifier._expected_cells().items())
    ]
    manifest = {
        **envelope,
        "schema_version": _verifier.SCHEMA_VERSION,
        "governance": {
            "matlab_runner_repurposed": False,
            "hosted_runners_enabled": False,
        },
        "targets": targets,
    }
    try:
        json.dumps(manifest, sort_keys=True, allow_nan=False)
        _verifier.verify_manifest_payload(manifest)
    except ValueError as exc:
        raise SmokeMatrixError("INVALID_ENVELOPE", str(exc)) from exc
    except _verifier.ManifestVerificationError as exc:
        raise SmokeMatrixError(exc.code, exc.detail) from exc
    return manifest


def build_smoke_matrix_manifest(
    results: Sequence[CellSmokeInput],
    *,
    git_sha: str,
    crate_version: str,
    generated_at_utc: str | None = None,
    board_approval_ref: str = DEFAULT_BOARD_APPROVAL_REF,
) -> dict[str, Any]:
    """Build a schema_version 2 manifest from native smoke results.

    Preconditions: ``git_sha`` is 40 lowercase hex, ``crate_version`` is
    non-empty, and each result is native, unspoofed and smoke-parity clean.
    Postcondition: exactly 12 targets sorted by ``target_id``, each QUALIFIED or
    honestly OPEN, accepted by ``verify_manifest_payload``. Inputs are not mutated.
    Raises ``SmokeMatrixError`` with a machine-stable ``code`` on any breach.
    """
    _validate_envelope(git_sha, crate_version)
    envelope = {
        "git_sha": git_sha,
        "crate_version": crate_version,
        "generated_at_utc": _utc_timestamp(generated_at_utc),
        "board_approval_ref": board_approval_ref,
    }
    return _assemble(envelope, _qualify_results(results))


def merge_smoke_manifests(
    base_manifest: Mapping[str, Any],
    incoming_results: Sequence[CellSmokeInput],
    *,
    expected_git_sha: str | None = None,
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Merge another CI leg's native results into an existing manifest.

    OPEN cells upgrade to QUALIFIED; a QUALIFIED cell is never downgraded and
    conflicting evidence for it raises ``DUPLICATE_CELL_RESULT``. A base built
    for another commit raises ``GIT_SHA_MISMATCH``. ``base_manifest`` is not
    mutated.
    """
    base: dict[str, Any] = json.loads(json.dumps(base_manifest))
    try:
        _verifier.verify_manifest_payload(base)
    except _verifier.ManifestVerificationError as exc:
        raise SmokeMatrixError(exc.code, exc.detail) from exc
    if expected_git_sha is not None and base["git_sha"] != expected_git_sha:
        _fail("GIT_SHA_MISMATCH", f"base {base['git_sha']} != {expected_git_sha}")
    _validate_envelope(base["git_sha"], base.get("crate_version"))
    prior = {t["target_id"]: t for t in base["targets"] if t["status"] == "QUALIFIED"}
    incoming = _qualify_results(incoming_results)
    for target_id, target in incoming.items():
        if target_id in prior and prior[target_id] != target:
            _fail("DUPLICATE_CELL_RESULT", f"{target_id} already QUALIFIED")
    envelope = {key: base.get(key) for key in ("git_sha", "crate_version")}
    envelope["generated_at_utc"] = _utc_timestamp(generated_at_utc)
    envelope["board_approval_ref"] = base.get(
        "board_approval_ref", DEFAULT_BOARD_APPROVAL_REF
    )
    return _assemble(envelope, {**prior, **incoming})


def _load_cell(path: Path) -> CellSmokeInput:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SmokeMatrixError("INVALID_CELL_INPUT", f"{path.name}: {exc}") from exc
    names = {field.name for field in fields(CellSmokeInput)}
    if not isinstance(data, dict) or set(data) != names:
        _fail(
            "INVALID_CELL_INPUT", f"{path.name}: keys must be exactly {sorted(names)}"
        )
    return CellSmokeInput(**data)


def _write_atomic(path: Path, manifest: Mapping[str, Any]) -> None:
    text = json.dumps(manifest, sort_keys=True, allow_nan=False, indent=2) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    except OSError as exc:
        raise SmokeMatrixError("OUTPUT_WRITE_FAILED", str(exc)) from exc


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; return 0 after writing the manifest, else 1."""
    parser = argparse.ArgumentParser(description="Build an ai_backend smoke matrix.")
    parser.add_argument("--git-sha", required=True)
    parser.add_argument("--crate-version", required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generated-at-utc", default=None)
    args = parser.parse_args(argv)
    try:
        manifest = build_smoke_matrix_manifest(
            [_load_cell(path) for path in args.input],
            git_sha=args.git_sha,
            crate_version=args.crate_version,
            generated_at_utc=args.generated_at_utc,
        )
        _write_atomic(args.output, manifest)
    except SmokeMatrixError as exc:
        sys.stderr.write(json.dumps(exc.to_dict()) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

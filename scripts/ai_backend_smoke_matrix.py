"""Build the 12-cell ai_backend native smoke matrix manifest (#5684).

Spoofed platforms/tags, MATLAB or hosted runners and parity drift are rejected;
cells without native evidence stay honestly OPEN. ``python -O`` safe; CLI exits
0 after an atomic write, else 1 with a JSON error on stderr.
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

PARITY_MAX_ABS_DIFF = 1e-5  # local-embeddings parity tolerance of the smoke gate
DEFAULT_BOARD_APPROVAL_REF = "Repository_Management#pending"
_SLUG_BY_PLATFORM = {pair: slug for slug, pair in _verifier.REQUIRED_PLATFORMS.items()}
# A wheel's platform tag must name the native platform it claims to be built on.
_PLATFORM_TAG = {
    "linux-x86_64": re.compile(r"(manylinux\w*|musllinux\w*|linux)_x86_64"),
    "windows-win_amd64": re.compile(r"win_amd64"),
    "macos-arm64": re.compile(r"macosx_\d+_\d+_arm64"),
}
_TARGET_KEYS = ("expected_os", "expected_arch", "python_tag", "runner_label")
_OBSERVED_KEYS = (
    *("sysconfig_platform", "python_version", "wheel_filename", "wheel_tag"),
    *("sha256", "size_bytes", "qualified_at_utc", "local_embeddings_max_abs_diff"),
)


class SmokeMatrixError(_verifier.ManifestVerificationError):
    """A smoke result or manifest broke the contract; ``code`` is machine-stable."""


@dataclass(frozen=True)
class CellSmokeInput:
    """Evidence one native CI leg reports for one (platform, python_tag) cell."""

    git_sha: str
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


_FIELD_NAMES = frozenset(f.name for f in fields(CellSmokeInput))
# Postponed annotations make ``field.type`` the literal string "str".
_STR_FIELDS = tuple(f.name for f in fields(CellSmokeInput) if f.type == "str")


def _fail(code: str, detail: str) -> NoReturn:
    raise SmokeMatrixError(code, detail)


def _first_problem(checks: Sequence[tuple[bool, str]]) -> str:
    return next((problem for ok, problem in checks if not ok), "")


def _is_utc_timestamp(value: str) -> bool:
    try:
        offset = datetime.fromisoformat(value.replace("Z", "+00:00")).utcoffset()
    except ValueError:
        return False
    return offset is not None and offset.total_seconds() == 0


def _envelope(git_sha: object, crate_version: object, stamp: str | None) -> dict:
    """Validate the manifest envelope preconditions and return its fields."""
    if not isinstance(git_sha, str) or not _verifier._GIT_SHA.fullmatch(git_sha):
        _fail("INVALID_ENVELOPE", "git_sha must be 40 lowercase hex characters")
    if not isinstance(crate_version, str) or not crate_version.strip():
        _fail("INVALID_ENVELOPE", "crate_version must be a non-empty string")
    if stamp is None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not isinstance(stamp, str) or not _is_utc_timestamp(stamp):
        _fail("INVALID_ENVELOPE", "generated_at_utc must be UTC ISO-8601")
    return {
        "git_sha": git_sha,
        "crate_version": crate_version,
        "generated_at_utc": stamp,
    }


def _cell_from_mapping(data: object, label: str) -> CellSmokeInput:
    if not isinstance(data, dict) or set(data) != _FIELD_NAMES:
        _fail("INVALID_CELL_INPUT", f"{label}: keys must be {sorted(_FIELD_NAMES)}")
    return CellSmokeInput(**data)


def _validate_cell_types(cell: object) -> CellSmokeInput:
    if not isinstance(cell, CellSmokeInput):
        _fail("INVALID_CELL_INPUT", "each result must be a CellSmokeInput")
    for name in _STR_FIELDS:
        if not isinstance(getattr(cell, name), str) or not getattr(cell, name):
            _fail("INVALID_CELL_INPUT", f"{name} must be a non-empty string")
    if not _is_utc_timestamp(cell.qualified_at_utc):
        _fail("INVALID_CELL_INPUT", "qualified_at_utc must be UTC ISO-8601")
    return cell


def _validate_provenance(cell: CellSmokeInput, envelope: Mapping[str, str]) -> None:
    if cell.git_sha != envelope["git_sha"]:
        _fail("GIT_SHA_MISMATCH", f"cell {cell.git_sha} != {envelope['git_sha']}")
    if _verifier._FORBIDDEN_RUNNER.search(cell.runner_label):
        _fail("FORBIDDEN_RUNNER_LABEL", f"{cell.runner_label!r} is not approved")
    name = cell.wheel_filename
    if Path(name).name != name or "\\" in name or not name.endswith(".whl"):
        _fail("INVALID_WHEEL_FILENAME", f"{name!r} must be a bare .whl file name")


def _spoof_problem(cell: CellSmokeInput, slug: str, crate_version: str) -> str:
    """Return the first provenance disagreement, or ``""`` when none."""
    parts = cell.wheel_tag.split("-")
    py_tag, abi_tag, platform_tag = parts if len(parts) == 3 else ("", "", "")
    native = all(_PLATFORM_TAG[slug].fullmatch(p) for p in platform_tag.split("."))
    wheel_name = f"ai_backend-{crate_version}-{cell.wheel_tag}.whl"
    dotted = f"{cell.python_tag[2]}.{cell.python_tag[3:]}."
    return _first_problem(
        (
            (cell.observed_os == cell.expected_os, "observed os differs"),
            (cell.observed_arch == cell.expected_arch, "observed arch differs"),
            (py_tag == abi_tag == cell.python_tag, "wheel_tag python/abi differs"),
            (native, "wheel_tag platform differs"),
            (cell.wheel_filename == wheel_name, f"wheel_filename != {wheel_name}"),
            (cell.python_version.startswith(dotted), "python_version differs"),
        )
    )


def _target_id(cell: CellSmokeInput, crate_version: str) -> str:
    """Prove the evidence is native to its cell; return the canonical target_id."""
    slug = _SLUG_BY_PLATFORM.get((cell.expected_os, cell.expected_arch))
    if slug is None or cell.python_tag not in _verifier.PYTHON_TAGS:
        _fail("UNKNOWN_TARGET", f"{cell.expected_os}/{cell.expected_arch}")
    target_id = f"{slug}-{cell.python_tag}"
    problem = _spoof_problem(cell, slug, crate_version)
    if problem:
        _fail("SPOOFED_PLATFORM_OR_TAG", f"{target_id}: {problem}")
    return target_id


def _validate_smoke_parity(cell: CellSmokeInput) -> None:
    size, diff = cell.size_bytes, cell.local_embeddings_max_abs_diff
    smoke = all(getattr(cell, name) is True for name in _verifier.SMOKE_CHECKS)
    sized = type(size) is int and size >= _verifier.MIN_WHEEL_BYTES
    number = type(diff) in (int, float) and math.isfinite(diff)
    problem = _first_problem(
        (
            (smoke, "every smoke check must be exactly true"),
            (sized, "size_bytes must be an int >= MIN_WHEEL_BYTES"),
            (bool(_verifier._SHA256.fullmatch(cell.sha256)), "sha256 not 64 hex"),
            (number and 0 <= diff <= PARITY_MAX_ABS_DIFF, "parity diff > 1e-5"),
        )
    )
    if problem:
        _fail("SMOKE_PARITY_VIOLATION", problem)


def _open_target(target_id: str, cell: tuple[str, str, str]) -> dict[str, Any]:
    blocker = {"code": _verifier.OPEN_BLOCKER_CODE, "detail": "no native evidence"}
    return {
        **dict(zip(_TARGET_KEYS, (*cell, None), strict=True)),
        **{"target_id": target_id, "status": "OPEN", "observed": None},
        "blocker": blocker,
    }


def _qualified_target(cell: CellSmokeInput, target_id: str) -> dict[str, Any]:
    observed = {key: getattr(cell, key) for key in _OBSERVED_KEYS}
    observed.update(os=cell.observed_os, arch=cell.observed_arch)
    observed["smoke_checks"] = {name: True for name in _verifier.SMOKE_CHECKS}
    return {
        **{key: getattr(cell, key) for key in _TARGET_KEYS},
        **{"target_id": target_id, "status": "QUALIFIED", "observed": observed},
        "blocker": None,
    }


def _cell_from_target(target: Mapping[str, Any], git_sha: str) -> CellSmokeInput:
    """Invert ``_qualified_target`` so prior evidence is re-validated strictly."""
    observed = dict(target["observed"])
    data = {key: target.get(key) for key in _TARGET_KEYS}
    data.update(observed.pop("smoke_checks", {}), git_sha=git_sha)
    data.update(observed_os=observed.pop("os", None), **observed)
    data["observed_arch"] = data.pop("arch", None)
    return _cell_from_mapping(data, target["target_id"])


def _qualify(
    results: Sequence[CellSmokeInput], envelope: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    """Validate every native result; return QUALIFIED targets keyed by target_id."""
    qualified: dict[str, dict[str, Any]] = {}
    for raw in results:
        cell = _validate_cell_types(raw)
        _validate_provenance(cell, envelope)
        target_id = _target_id(cell, envelope["crate_version"])
        _validate_smoke_parity(cell)
        if target_id in qualified:
            _fail("DUPLICATE_CELL_RESULT", f"{target_id} reported twice")
        qualified[target_id] = _qualified_target(cell, target_id)
    return qualified


def _verify(manifest: dict[str, Any]) -> dict[str, Any]:
    try:
        _verifier.verify_manifest_payload(manifest)
    except _verifier.ManifestVerificationError as exc:
        raise SmokeMatrixError(exc.code, exc.detail) from exc
    return manifest


def _assemble(envelope: dict, qualified: Mapping[str, dict]) -> dict[str, Any]:
    """Emit all 12 cells; the consumer must accept the result (postcondition)."""
    targets = [
        qualified.get(target_id) or _open_target(target_id, cell)
        for target_id, cell in sorted(_verifier._expected_cells().items())
    ]
    governance = {"matlab_runner_repurposed": False, "hosted_runners_enabled": False}
    fixed = {"schema_version": _verifier.SCHEMA_VERSION, "governance": governance}
    return _verify({**envelope, **fixed, "targets": targets})


def build_smoke_matrix_manifest(
    results: Sequence[CellSmokeInput],
    *,
    git_sha: str,
    crate_version: str,
    generated_at_utc: str | None = None,
    board_approval_ref: str = DEFAULT_BOARD_APPROVAL_REF,
) -> dict[str, Any]:
    """Build a schema_version 2 manifest from native smoke results.

    Pre: 40-hex ``git_sha``, non-empty ``crate_version``; each result is native,
    built from ``git_sha``, named ``ai_backend-<crate_version>-<tag>.whl`` and
    parity clean. Post: 12 sorted targets, QUALIFIED or honestly OPEN, accepted
    by ``verify_manifest_payload``; inputs unmutated. Raises ``SmokeMatrixError``.
    """
    envelope = _envelope(git_sha, crate_version, generated_at_utc)
    envelope["board_approval_ref"] = board_approval_ref
    return _assemble(envelope, _qualify(results, envelope))


def merge_smoke_manifests(
    base_manifest: Mapping[str, Any],
    incoming_results: Sequence[CellSmokeInput],
    *,
    expected_git_sha: str | None = None,
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Merge another CI leg's results; OPEN cells upgrade, QUALIFIED never downgrade.

    Prior QUALIFIED cells are re-validated strictly; conflicting evidence raises
    ``DUPLICATE_CELL_RESULT``, another commit ``GIT_SHA_MISMATCH``. Pure.
    """
    base = _verify(json.loads(json.dumps(base_manifest)))
    if expected_git_sha is not None and base["git_sha"] != expected_git_sha:
        _fail("GIT_SHA_MISMATCH", f"base {base['git_sha']} != {expected_git_sha}")
    envelope = _envelope(base["git_sha"], base.get("crate_version"), generated_at_utc)
    envelope["board_approval_ref"] = base.get("board_approval_ref")
    sha, targets = base["git_sha"], base["targets"]
    cells = [_cell_from_target(t, sha) for t in targets if t["status"] == "QUALIFIED"]
    prior = _qualify(cells, envelope)
    incoming = _qualify(incoming_results, envelope)
    for target_id, target in incoming.items():
        if prior.get(target_id, target) != target:
            _fail("DUPLICATE_CELL_RESULT", f"{target_id} already QUALIFIED")
    return _assemble(envelope, {**prior, **incoming})


def _load_cell(path: Path) -> CellSmokeInput:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SmokeMatrixError("INVALID_CELL_INPUT", f"{path.name}: {exc}") from exc
    return _cell_from_mapping(data, path.name)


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
        cells = [_load_cell(path) for path in args.input]
        envelope = {"git_sha": args.git_sha, "crate_version": args.crate_version}
        stamp = args.generated_at_utc
        manifest = build_smoke_matrix_manifest(
            cells, **envelope, generated_at_utc=stamp
        )
        _write_atomic(args.output, manifest)
    except SmokeMatrixError as exc:
        sys.stderr.write(json.dumps(exc.to_dict()) + "\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

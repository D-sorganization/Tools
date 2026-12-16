"""Verify an ai_backend wheelhouse manifest before its wheels are retained (#5684).

The manifest (``schema_version`` 2) records one cell per documented native
target: ``{linux-x86_64, windows-win_amd64, macos-arm64} x {cp310..cp313}``.
A cell is either ``QUALIFIED`` (native provenance, passing smoke checks and a
digest that matches the bytes on disk) or honestly ``OPEN`` with the canonical
``MISSING_NATIVE_RUNNER_CAPACITY`` blocker. Nothing in between is accepted.

Every guard is an explicit ``if ...: raise`` so the contract still holds under
``python -O``. The module is stdlib-only so the CLI runs on a bare runner::

    python -O scripts/verify_ai_backend_wheel_manifest.py \
        --manifest wheel-manifest.json [--wheelhouse-dir wheelhouse]

Exit status 0 prints a JSON report on stdout; 1 prints the JSON error on stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ManifestVerificationError",
    "ManifestVerificationReport",
    "main",
    "verify_manifest_file",
    "verify_manifest_payload",
]

SCHEMA_VERSION = 2
PYTHON_TAGS = ("cp310", "cp311", "cp312", "cp313")
# slug -> (platform.system(), platform.machine()) a native runner must report.
REQUIRED_PLATFORMS = {
    "linux-x86_64": ("Linux", "x86_64"),
    "windows-win_amd64": ("Windows", "AMD64"),
    "macos-arm64": ("Darwin", "arm64"),
}
SMOKE_CHECKS = (
    "tag_congruence",
    "ai_backend_exports",
    "rust_adapter_consumption",
    "local_embeddings_parity",
)
OPEN_BLOCKER_CODE = "MISSING_NATIVE_RUNNER_CAPACITY"
# A real ai_backend wheel is far larger; anything smaller is a stub or truncation.
MIN_WHEEL_BYTES = 1024
SIDECAR_SUFFIX = ".sha256"
_GIT_SHA = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
# MATLAB runners are never repurposed; GitHub-hosted runners are unapproved spend.
_FORBIDDEN_RUNNER = re.compile(r"matlab|^(ubuntu|windows|macos)-", re.IGNORECASE)


class ManifestVerificationError(RuntimeError):
    """A manifest or wheelhouse broke the retention contract.

    Attributes:
        code: Stable machine-readable failure code (e.g. ``INCOMPLETE_MATRIX``).
        detail: Human-readable explanation naming the offending field.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, str]:
        """Return the error as a JSON-serialisable mapping."""
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True)
class ManifestVerificationReport:
    """Counts proven by a successful verification.

    Postcondition: ``qualified_count + open_count`` equals the matrix size, and
    ``verified_wheel_count`` is ``qualified_count`` when a wheelhouse was
    checked, otherwise 0.
    """

    qualified_count: int
    open_count: int
    verified_wheel_count: int
    git_sha: str


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _expected_cells() -> dict[str, tuple[str, str, str]]:
    return {
        f"{slug}-{py}": (os_name, arch, py)
        for slug, (os_name, arch) in REQUIRED_PLATFORMS.items()
        for py in PYTHON_TAGS
    }


def _validate_envelope_and_governance(payload: object) -> str:
    """Check schema, ``git_sha`` and governance flags; return the ``git_sha``."""
    if not isinstance(payload, dict):
        raise ManifestVerificationError("INVALID_SCHEMA", "payload must be an object")
    version = payload.get("schema_version")
    if not _is_strict_int(version) or version != SCHEMA_VERSION:
        raise ManifestVerificationError(
            "INVALID_SCHEMA", f"schema_version must be the integer {SCHEMA_VERSION}"
        )
    git_sha = payload.get("git_sha")
    if not isinstance(git_sha, str) or not _GIT_SHA.fullmatch(git_sha):
        raise ManifestVerificationError(
            "INVALID_SCHEMA", "git_sha must be 40 lowercase hex characters"
        )
    governance = payload.get("governance")
    if not isinstance(governance, dict):
        raise ManifestVerificationError(
            "INVALID_SCHEMA", "governance must be an object"
        )
    for flag in ("matlab_runner_repurposed", "hosted_runners_enabled"):
        if governance.get(flag) is not False:
            raise ManifestVerificationError(
                "GOVERNANCE_VIOLATION", f"governance.{flag} must be false"
            )
    if not isinstance(payload.get("targets"), list):
        raise ManifestVerificationError("INVALID_SCHEMA", "targets must be a list")
    return git_sha


def _validate_runner_label(label: object) -> None:
    if label is None:
        return
    if not isinstance(label, str) or not label:
        raise ManifestVerificationError(
            "INVALID_SCHEMA", "runner_label must be null or a non-empty string"
        )
    if _FORBIDDEN_RUNNER.search(label):
        raise ManifestVerificationError(
            "FORBIDDEN_RUNNER_LABEL",
            f"runner_label {label!r} is not an approved runner",
        )


def _qualified_violation(target_id: str, problem: str) -> ManifestVerificationError:
    return ManifestVerificationError(
        "QUALIFIED_CONTRACT_VIOLATION", f"{target_id}: {problem}"
    )


def _validate_wheel_identity(target_id: str, observed: dict[str, Any]) -> None:
    name = observed.get("wheel_filename")
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or not name.endswith(".whl")
    ):
        raise _qualified_violation(target_id, "wheel_filename must be a bare .whl name")
    digest = observed.get("sha256")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise _qualified_violation(target_id, "sha256 must be 64 lowercase hex")
    size = observed.get("size_bytes")
    if not (isinstance(size, int) and _is_strict_int(size)) or size < MIN_WHEEL_BYTES:
        raise _qualified_violation(
            target_id, f"size_bytes must be an integer >= {MIN_WHEEL_BYTES}"
        )


def _validate_qualified_target(target: dict[str, Any]) -> tuple[str, str, int]:
    """Check native provenance and smoke parity; return ``(name, sha256, size)``."""
    target_id = target["target_id"]
    observed = target.get("observed")
    if not isinstance(observed, dict):
        raise _qualified_violation(target_id, "observed evidence is required")
    if target.get("runner_label") is None:
        raise _qualified_violation(target_id, "runner_label is required")
    if observed.get("os") != target["expected_os"]:
        raise _qualified_violation(target_id, "observed os is not the expected os")
    if observed.get("arch") != target["expected_arch"]:
        raise _qualified_violation(target_id, "observed arch is not the expected arch")
    wheel_tag = observed.get("wheel_tag")
    if not isinstance(wheel_tag, str) or target["python_tag"] not in wheel_tag:
        raise _qualified_violation(target_id, "wheel_tag lacks the python tag")
    _validate_wheel_identity(target_id, observed)
    smoke = observed.get("smoke_checks")
    if not isinstance(smoke, dict) or any(
        smoke.get(c) is not True for c in SMOKE_CHECKS
    ):
        raise _qualified_violation(target_id, "every smoke check must be exactly true")
    return observed["wheel_filename"], observed["sha256"], observed["size_bytes"]


def _validate_open_target(target: dict[str, Any]) -> None:
    blocker = target.get("blocker")
    honest = (
        target.get("observed") is None
        and target.get("runner_label") is None
        and isinstance(blocker, dict)
        and blocker.get("code") == OPEN_BLOCKER_CODE
    )
    if not honest:
        raise ManifestVerificationError(
            "OPEN_CONTRACT_VIOLATION",
            f"{target.get('target_id')}: OPEN needs no evidence, no runner and the "
            f"{OPEN_BLOCKER_CODE} blocker",
        )


def _validate_cell_identity(
    target: object, expected: dict[str, tuple[str, str, str]], seen: set[str]
) -> dict[str, Any]:
    if not isinstance(target, dict):
        raise ManifestVerificationError(
            "INVALID_SCHEMA", "each target must be an object"
        )
    target_id = target.get("target_id")
    if target_id in seen:
        raise ManifestVerificationError("DUPLICATE_TARGET", f"{target_id} repeats")
    if target_id not in expected:
        raise ManifestVerificationError(
            "INCOMPLETE_MATRIX", f"unknown target_id {target_id!r}"
        )
    declared = (target.get("expected_os"), target.get("expected_arch"))
    if (*declared, target.get("python_tag")) != expected[target_id]:
        raise ManifestVerificationError(
            "INVALID_SCHEMA", f"{target_id}: os/arch/python_tag disagree with its id"
        )
    seen.add(target_id)
    return target


def _validate_targets(targets: list[Any]) -> dict[str, tuple[str, int]]:
    """Validate every cell; return ``{wheel_filename: (sha256, size)}`` for QUALIFIED."""
    expected = _expected_cells()
    seen: set[str] = set()
    qualified: dict[str, tuple[str, int]] = {}
    for raw in targets:
        target = _validate_cell_identity(raw, expected, seen)
        _validate_runner_label(target.get("runner_label"))
        status = target.get("status")
        if status == "QUALIFIED":
            name, digest, size = _validate_qualified_target(target)
            if name in qualified:
                raise ManifestVerificationError("DUPLICATE_TARGET", f"{name} repeats")
            qualified[name] = (digest, size)
        elif status == "OPEN":
            _validate_open_target(target)
        else:
            raise ManifestVerificationError(
                "INVALID_SCHEMA", f"{target['target_id']}: unknown status {status!r}"
            )
    missing = sorted(set(expected) - seen)
    if missing:
        raise ManifestVerificationError("INCOMPLETE_MATRIX", f"missing {missing}")
    return qualified


def _sidecar_digest(wheel_path: Path) -> str:
    sidecar = wheel_path.with_name(wheel_path.name + SIDECAR_SUFFIX)
    if not sidecar.is_file():
        raise ManifestVerificationError(
            "WHEEL_DIGEST_MISMATCH", f"{sidecar.name} is missing"
        )
    tokens = sidecar.read_text(encoding="utf-8").split()
    return tokens[0] if tokens else ""


def _verify_wheelhouse_disk(
    wheelhouse_dir: Path, expected: dict[str, tuple[str, int]]
) -> int:
    """Prove each QUALIFIED wheel's bytes, digest and sidecar; return the count."""
    if not wheelhouse_dir.is_dir():
        raise ManifestVerificationError(
            "MISSING_WHEELHOUSE_DIR", f"{wheelhouse_dir} is not a directory"
        )
    on_disk = {path.name for path in wheelhouse_dir.glob("*.whl")}
    if on_disk != set(expected):
        raise ManifestVerificationError(
            "WHEELHOUSE_BIJECTION_ERROR",
            f"unlisted {sorted(on_disk - set(expected))}, "
            f"missing {sorted(set(expected) - on_disk)}",
        )
    for name, (digest, size) in sorted(expected.items()):
        wheel_path = wheelhouse_dir / name
        data = wheel_path.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ManifestVerificationError(
                "WHEEL_DIGEST_MISMATCH", f"{name} bytes disagree with the manifest"
            )
        if _sidecar_digest(wheel_path) != digest:
            raise ManifestVerificationError(
                "WHEEL_DIGEST_MISMATCH", f"{name}{SIDECAR_SUFFIX} disagrees"
            )
    return len(expected)


def _verify(payload: object, wheelhouse_dir: Path | None) -> ManifestVerificationReport:
    git_sha = _validate_envelope_and_governance(payload)
    targets = payload["targets"]  # type: ignore[index]
    qualified = _validate_targets(targets)
    verified = 0
    if wheelhouse_dir is not None:
        verified = _verify_wheelhouse_disk(wheelhouse_dir, qualified)
    return ManifestVerificationReport(
        qualified_count=len(qualified),
        open_count=len(targets) - len(qualified),
        verified_wheel_count=verified,
        git_sha=git_sha,
    )


def verify_manifest_payload(payload: dict[str, Any]) -> ManifestVerificationReport:
    """Verify an in-memory manifest without touching the filesystem.

    Args:
        payload: Parsed ``schema_version`` 2 manifest.

    Returns:
        The verification report (``verified_wheel_count`` is 0).

    Raises:
        ManifestVerificationError: On any schema, governance, matrix or
            provenance violation.
    """
    return _verify(payload, None)


def verify_manifest_file(
    manifest_path: Path, wheelhouse_dir: Path | None = None
) -> ManifestVerificationReport:
    """Verify a manifest file and, optionally, the wheelhouse it describes.

    Args:
        manifest_path: JSON manifest on disk.
        wheelhouse_dir: Directory holding exactly the QUALIFIED wheels and a
            ``<wheel>.sha256`` sidecar for each, or ``None`` to skip disk checks.

    Raises:
        ManifestVerificationError: ``INVALID_SCHEMA`` for an unreadable
            manifest, ``MISSING_WHEELHOUSE_DIR``/``WHEEL_DIGEST_MISMATCH``/
            ``WHEELHOUSE_BIJECTION_ERROR`` for disk drift, plus every payload code.
    """
    if not isinstance(manifest_path, Path):
        raise TypeError("manifest_path must be a pathlib.Path")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestVerificationError("INVALID_SCHEMA", str(exc)) from exc
    return _verify(payload, wheelhouse_dir)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; return 0 when the manifest verifies, else 1."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--wheelhouse-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        report = verify_manifest_file(args.manifest, args.wheelhouse_dir)
    except ManifestVerificationError as exc:
        sys.stderr.write(json.dumps(exc.to_dict()) + "\n")
        return 1
    sys.stdout.write(json.dumps(asdict(report)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

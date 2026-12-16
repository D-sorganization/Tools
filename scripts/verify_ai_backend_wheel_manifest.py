"""Verify an ai_backend wheelhouse manifest before its wheels are retained (#5684).

Each of the 12 native cells must be QUALIFIED (native provenance, smoke parity,
digest matching disk) or honestly OPEN. Guards are ``if ...: raise`` so the
contract holds under ``python -O``; exit 0 prints JSON on stdout, 1 on stderr.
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
from typing import Any, NoReturn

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
_GIT_SHA = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
# MATLAB runners are never repurposed; GitHub-hosted runners are unapproved spend.
_FORBIDDEN_RUNNER = re.compile(r"matlab|^(ubuntu|windows|macos)-", re.IGNORECASE)


class ManifestVerificationError(RuntimeError):
    """A manifest or wheelhouse broke the contract; ``code`` is machine-stable."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, str]:
        """Return the error as a JSON-serialisable mapping."""
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True)
class ManifestVerificationReport:
    """Counts proven by verification; ``qualified + open == 12`` (postcondition)."""

    qualified_count: int
    open_count: int
    verified_wheel_count: int
    git_sha: str


def _fail(code: str, detail: str) -> NoReturn:
    raise ManifestVerificationError(code, detail)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _expected_cells() -> dict[str, tuple[str, str, str]]:
    return {
        f"{slug}-{py}": (os_name, arch, py)
        for slug, (os_name, arch) in REQUIRED_PLATFORMS.items()
        for py in PYTHON_TAGS
    }


def _validate_envelope_and_governance(payload: object) -> str:
    """Check schema, ``git_sha``, governance and targets; return the ``git_sha``."""
    if not isinstance(payload, dict):
        _fail("INVALID_SCHEMA", "payload must be an object")
    version = payload.get("schema_version")
    if not _is_strict_int(version) or version != SCHEMA_VERSION:
        _fail("INVALID_SCHEMA", f"schema_version must be integer {SCHEMA_VERSION}")
    git_sha = payload.get("git_sha")
    if not isinstance(git_sha, str) or not _GIT_SHA.fullmatch(git_sha):
        _fail("INVALID_SCHEMA", "git_sha must be 40 lowercase hex characters")
    governance = payload.get("governance")
    if not isinstance(governance, dict):
        _fail("INVALID_SCHEMA", "governance must be an object")
    for flag in ("matlab_runner_repurposed", "hosted_runners_enabled"):
        if governance.get(flag) is not False:
            _fail("GOVERNANCE_VIOLATION", f"governance.{flag} must be false")
    if not isinstance(payload.get("targets"), list):
        _fail("INVALID_SCHEMA", "targets must be a list")
    return git_sha


def _validate_runner_label(label: object) -> None:
    if label is not None and not (isinstance(label, str) and label):
        _fail("INVALID_SCHEMA", "runner_label must be null or a non-empty string")
    if isinstance(label, str) and _FORBIDDEN_RUNNER.search(label):
        _fail("FORBIDDEN_RUNNER_LABEL", f"{label!r} is not an approved runner")


def _qualified_problem(target: dict[str, Any], observed: dict[str, Any]) -> str:
    """Return the first QUALIFIED contract breach, or ``""`` when none."""
    name = observed.get("wheel_filename")
    digest = observed.get("sha256")
    size = observed.get("size_bytes")
    smoke = observed.get("smoke_checks")
    checks = (
        (target.get("runner_label") is not None, "runner_label is required"),
        (observed.get("os") == target["expected_os"], "observed os differs"),
        (observed.get("arch") == target["expected_arch"], "observed arch differs"),
        (target["python_tag"] in str(observed.get("wheel_tag")), "wheel_tag lacks tag"),
        (
            isinstance(name, str) and Path(name).name == name and name.endswith(".whl"),
            "wheel_filename must be a bare .whl name",
        ),
        (isinstance(digest, str) and bool(_SHA256.fullmatch(digest)), "bad sha256"),
        (
            isinstance(size, int) and _is_strict_int(size) and size >= MIN_WHEEL_BYTES,
            "size_bytes too small",
        ),
        (
            isinstance(smoke, dict) and all(smoke.get(c) is True for c in SMOKE_CHECKS),
            "every smoke check must be exactly true",
        ),
    )
    return next((problem for ok, problem in checks if not ok), "")


def _validate_qualified_target(target: dict[str, Any]) -> tuple[str, str, int]:
    """Check native provenance and smoke parity; return ``(name, sha256, size)``."""
    observed = target.get("observed")
    if not isinstance(observed, dict):
        _fail("QUALIFIED_CONTRACT_VIOLATION", f"{target['target_id']}: no evidence")
    problem = _qualified_problem(target, observed)
    if problem:
        _fail("QUALIFIED_CONTRACT_VIOLATION", f"{target['target_id']}: {problem}")
    return observed["wheel_filename"], observed["sha256"], observed["size_bytes"]


def _validate_open_target(target: dict[str, Any]) -> None:
    blocker = target.get("blocker")
    if (
        target.get("observed") is not None
        or target.get("runner_label") is not None
        or not isinstance(blocker, dict)
        or blocker.get("code") != OPEN_BLOCKER_CODE
    ):
        _fail("OPEN_CONTRACT_VIOLATION", f"{target['target_id']}: not honestly OPEN")


def _validate_cell_identity(
    target: object, expected: dict[str, tuple[str, str, str]], seen: set[str]
) -> dict[str, Any]:
    if not isinstance(target, dict):
        _fail("INVALID_SCHEMA", "each target must be an object")
    target_id = target.get("target_id")
    if target_id in seen:
        _fail("DUPLICATE_TARGET", f"{target_id} repeats")
    if target_id not in expected:
        _fail("INCOMPLETE_MATRIX", f"unknown target_id {target_id!r}")
    declared = tuple(
        target.get(k) for k in ("expected_os", "expected_arch", "python_tag")
    )
    if declared != expected[target_id]:
        _fail("INVALID_SCHEMA", f"{target_id}: os/arch/python_tag disagree with id")
    seen.add(target_id)
    return target


def _validate_targets(targets: list[Any]) -> dict[str, tuple[str, int]]:
    """Validate every cell; return ``{wheel_filename: (sha256, size)}`` if QUALIFIED."""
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
                _fail("DUPLICATE_TARGET", f"{name} repeats")
            qualified[name] = (digest, size)
        elif status == "OPEN":
            _validate_open_target(target)
        else:
            _fail("INVALID_SCHEMA", f"{target['target_id']}: bad status {status!r}")
    missing = sorted(set(expected) - seen)
    if missing:
        _fail("INCOMPLETE_MATRIX", f"missing {missing}")
    return qualified


def _sidecar_digest(wheel_path: Path) -> str:
    sidecar = wheel_path.with_name(wheel_path.name + ".sha256")
    if not sidecar.is_file():
        _fail("WHEEL_DIGEST_MISMATCH", f"{sidecar.name} is missing")
    tokens = sidecar.read_text(encoding="utf-8").split()
    return tokens[0] if tokens else ""


def _verify_wheelhouse_disk(
    wheelhouse_dir: Path, expected: dict[str, tuple[str, int]]
) -> int:
    """Prove each QUALIFIED wheel's bytes, digest and sidecar; return the count."""
    if not wheelhouse_dir.is_dir():
        _fail("MISSING_WHEELHOUSE_DIR", f"{wheelhouse_dir} is not a directory")
    on_disk = {path.name for path in wheelhouse_dir.glob("*.whl")}
    if on_disk != set(expected):
        _fail("WHEELHOUSE_BIJECTION_ERROR", f"{sorted(on_disk ^ set(expected))}")
    for name, (digest, size) in sorted(expected.items()):
        data = (wheelhouse_dir / name).read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            _fail("WHEEL_DIGEST_MISMATCH", f"{name} bytes disagree with manifest")
        if _sidecar_digest(wheelhouse_dir / name) != digest:
            _fail("WHEEL_DIGEST_MISMATCH", f"{name}.sha256 disagrees with manifest")
    return len(expected)


def _verify(payload: object, wheelhouse_dir: Path | None) -> ManifestVerificationReport:
    git_sha = _validate_envelope_and_governance(payload)
    targets: list[Any] = payload["targets"]  # type: ignore[index]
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
    """Verify an in-memory manifest; raise ``ManifestVerificationError`` if bad."""
    return _verify(payload, None)


def verify_manifest_file(
    manifest_path: Path, wheelhouse_dir: Path | None = None
) -> ManifestVerificationReport:
    """Verify a manifest file and, optionally, its wheelhouse.

    ``wheelhouse_dir`` must hold exactly the QUALIFIED wheels, each with a
    ``<wheel>.sha256`` sidecar. Raises ``TypeError`` for a non-``Path`` manifest
    and ``ManifestVerificationError`` for any contract or disk violation.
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
    parser = argparse.ArgumentParser(description="Verify an ai_backend manifest.")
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

"""Verifier for WSCG ZTCF/ZVCF Explorer caption provenance, camera presets, and offline purity."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

Vec3 = tuple[float, float, float]

REQUIRED_PRESET_NAMES: tuple[str, ...] = ("face-on", "down-the-line", "overhead")
EXPECTED_FRAME_COUNT = 141
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
# Each pattern is matched case-insensitively against the whole file. Protocol-
# relative ``//host`` references are rejected only in loading contexts, so plain
# ``//`` comments and division stay allowed.
_PROTO_RELATIVE = r"""\s*["'`]?\s*//"""
_FORBIDDEN_NETWORK_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(regex, re.IGNORECASE))
    for label, regex in (
        ("absolute URL scheme", r"\b(?:https?|wss?|ftp)://"),
        ("CDN host", r"//cdn\."),
        ("protocol-relative src=", r"\bsrc\s*=" + _PROTO_RELATIVE),
        ("protocol-relative href=", r"\bhref\s*=" + _PROTO_RELATIVE),
        ("protocol-relative import", r"\bimport" + _PROTO_RELATIVE),
        ("protocol-relative from", r"\bfrom" + _PROTO_RELATIVE),
        ("protocol-relative url(", r"\burl\s*\(" + _PROTO_RELATIVE),
        (
            "external-host <script/<link",
            r"""<(?:script|link)\b[^>]*\b(?:src|href)\s*=\s*["'`]?\s*(?:[a-z][a-z0-9+.-]*:)?//""",
        ),
        ("fetch(", r"\bfetch\s*\("),
        ("XMLHttpRequest", r"\bXMLHttpRequest\b"),
        ("WebSocket(", r"\bWebSocket\s*\("),
        ("EventSource(", r"\bEventSource\s*\("),
        ("sendBeacon(", r"\bsendBeacon\s*\("),
        ("dynamic import(", r"\bimport\s*\("),
    )
)
# Z-up acceptance tolerances (dimensionless cosines). Side views must keep world
# +Z as screen up to within ~25 deg; the overhead view must look down -Z to
# within ~8 deg.
SIDE_VIEW_MIN_TRUE_UP_Z = 0.9
OVERHEAD_MIN_DOWN_ALIGNMENT = 0.99
_SIDE_VIEW_PRESET_NAMES: frozenset[str] = frozenset({"face-on", "down-the-line"})
_OVERHEAD_PRESET_NAME = "overhead"


class WscgVerificationError(ValueError):
    """Raised when WSCG caption provenance, camera preset, or offline checks fail."""


@dataclass(frozen=True)
class CameraPreset:
    """Z-up right-handed camera preset definition."""

    name: str
    position: Vec3
    target: Vec3
    up: Vec3


CANONICAL_CAMERA_PRESETS: dict[str, CameraPreset] = {
    "face-on": CameraPreset(
        name="face-on",
        position=(0.0, -3.5, 1.0),
        target=(0.0, 0.0, 1.0),
        up=(0.0, 0.0, 1.0),
    ),
    "down-the-line": CameraPreset(
        name="down-the-line",
        position=(-3.5, 0.0, 1.0),
        target=(0.0, 0.0, 1.0),
        up=(0.0, 0.0, 1.0),
    ),
    "overhead": CameraPreset(
        name="overhead",
        position=(0.0, 0.0, 4.5),
        target=(0.0, 0.0, 0.5),
        up=(0.0, 1.0, 0.0),
    ),
}


def _validate_vec3(vec: Vec3, label: str) -> Vec3:
    if len(vec) != 3:
        raise WscgVerificationError(f"{label} must have 3 components, got {len(vec)}")
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise WscgVerificationError(f"{label} contains non-finite component: {vec}")
    return (x, y, z)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(v: Vec3) -> float:
    return math.sqrt(_dot(v, v))


def _normalize(
    v: Vec3, label: str, min_norm: float = 1e-9, reason: str = "zero"
) -> Vec3:
    mag = _norm(v)
    if mag < min_norm:
        raise WscgVerificationError(f"{label} is {reason} (norm={mag:.3e})")
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def _verify_z_up_orientation(name: str, forward: Vec3, true_up: Vec3) -> None:
    """Enforce the per-view Z-up convention for the named canonical presets."""
    if name in _SIDE_VIEW_PRESET_NAMES and true_up[2] <= SIDE_VIEW_MIN_TRUE_UP_Z:
        raise WscgVerificationError(
            f"{name} is not Z-up: true_up.z={true_up[2]:.6f} must exceed "
            f"{SIDE_VIEW_MIN_TRUE_UP_Z}"
        )
    if name == _OVERHEAD_PRESET_NAME and -forward[2] < OVERHEAD_MIN_DOWN_ALIGNMENT:
        raise WscgVerificationError(
            f"{name} must look along -Z: forward.z={forward[2]:.6f}, required "
            f"<= {-OVERHEAD_MIN_DOWN_ALIGNMENT}"
        )


def verify_camera_preset(preset: CameraPreset) -> tuple[Vec3, Vec3, Vec3]:
    """Validate a Z-up right-handed camera preset and return (right, true_up, back)."""
    if not preset.name or not preset.name.strip():
        raise WscgVerificationError("Camera preset name must be non-empty")

    pos = _validate_vec3(preset.position, f"{preset.name}.position")
    target = _validate_vec3(preset.target, f"{preset.name}.target")
    up_hint = _validate_vec3(preset.up, f"{preset.name}.up")

    forward_raw: Vec3 = (target[0] - pos[0], target[1] - pos[1], target[2] - pos[2])
    forward = _normalize(forward_raw, f"{preset.name}.forward", reason="zero")
    up_unit = _normalize(up_hint, f"{preset.name}.up", reason="zero")

    right = _normalize(
        _cross(forward, up_unit),
        f"{preset.name}.right (forward x up)",
        min_norm=1e-6,
        reason="collinear",
    )
    back: Vec3 = (-forward[0], -forward[1], -forward[2])
    true_up = _normalize(_cross(back, right), f"{preset.name}.true_up")

    for name_axis, axis in (("right", right), ("true_up", true_up), ("back", back)):
        if abs(_norm(axis) - 1.0) > 1e-6:
            raise WscgVerificationError(f"{preset.name}.{name_axis} is not unit length")

    if (
        abs(_dot(right, true_up)) > 1e-6
        or abs(_dot(right, back)) > 1e-6
        or abs(_dot(true_up, back)) > 1e-6
    ):
        raise WscgVerificationError(f"{preset.name} basis vectors are not orthogonal")

    det = _dot(right, _cross(true_up, back))
    if abs(det - 1.0) > 1e-6:
        raise WscgVerificationError(
            f"{preset.name} basis is not right-handed (det={det:.6f})"
        )

    _verify_z_up_orientation(preset.name, forward, true_up)

    return (right, true_up, back)


def verify_all_camera_presets(
    presets: Iterable[CameraPreset],
) -> dict[str, tuple[Vec3, Vec3, Vec3]]:
    """Validate that all required Z-up camera presets exist and are orthonormal."""
    bases: dict[str, tuple[Vec3, Vec3, Vec3]] = {}
    for preset in presets:
        bases[preset.name] = verify_camera_preset(preset)

    missing = [name for name in REQUIRED_PRESET_NAMES if name not in bases]
    if missing:
        raise WscgVerificationError(f"missing required camera presets: {missing}")

    return bases


def verify_caption_provenance(fixture_path: Path) -> dict[str, object]:
    """Validate caption and manifest provenance fields in a WSCG fixture JSON file."""
    if not fixture_path.is_file():
        raise WscgVerificationError(f"Fixture file does not exist: {fixture_path}")

    try:
        raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WscgVerificationError(
            f"Failed to parse fixture JSON {fixture_path}: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise WscgVerificationError(
            f"Fixture root must be a JSON object: {fixture_path}"
        )

    manifest_raw = raw.get("manifest")
    manifest = manifest_raw if isinstance(manifest_raw, dict) else raw
    fixture_raw = raw.get("fixture")
    fixture = fixture_raw if isinstance(fixture_raw, dict) else raw

    approved_caption = fixture.get("approved_caption")
    if not isinstance(approved_caption, str) or not approved_caption.strip():
        raise WscgVerificationError("approved_caption must be a non-empty string")

    provenance = manifest.get("provenance")
    if not isinstance(provenance, str) or not provenance.strip():
        raise WscgVerificationError("provenance must be a non-empty string")

    frame_count = manifest.get("frame_count")
    if (
        not isinstance(frame_count, int)
        or isinstance(frame_count, bool)
        or frame_count != EXPECTED_FRAME_COUNT
    ):
        raise WscgVerificationError(
            f"frame_count must equal {EXPECTED_FRAME_COUNT}, got {frame_count!r}"
        )

    payload_sha256 = manifest.get("payload_sha256")
    if not isinstance(payload_sha256, str) or not _SHA256_RE.fullmatch(payload_sha256):
        raise WscgVerificationError("payload_sha256 must be a 64-character hex string")

    return {
        "approved_caption": approved_caption,
        "provenance": provenance,
        "frame_count": frame_count,
        "payload_sha256": payload_sha256,
    }


def verify_no_network_or_cdn(paths: Iterable[Path]) -> None:
    """Reject any network URL, CDN reference, or runtime fetch call in given files."""
    for path in paths:
        if not path.is_file():
            raise WscgVerificationError(
                f"Target file does not exist for network check: {path}"
            )
        content = path.read_text(encoding="utf-8")
        for label, regex in _FORBIDDEN_NETWORK_REGEXES:
            match = regex.search(content)
            if match is not None:
                raise WscgVerificationError(
                    f"Forbidden network/CDN reference ({label}) {match.group(0)!r} "
                    f"found in {path}"
                )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for WSCG caption provenance and camera preset verification."""
    parser = argparse.ArgumentParser(
        description="Verify WSCG Explorer caption provenance, camera presets, and offline purity."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing WSCG fixtures and explorer view.",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    try:
        bases = verify_all_camera_presets(CANONICAL_CAMERA_PRESETS.values())
        provenance = verify_caption_provenance(
            repo_root
            / "tests"
            / "fixtures"
            / "wscg_explorer"
            / "a1_141_reference.v1.json"
        )
        verify_no_network_or_cdn(
            [
                repo_root / "src" / "web" / "wscg_explorer" / "WscgExplorerView.tsx",
                repo_root / "src" / "web" / "wscg_explorer" / "README.md",
            ]
        )
    except (WscgVerificationError, OSError) as exc:
        logger.error("WSCG verification failed: %s", exc)
        return 1

    logger.info(
        "WSCG verification passed: %d presets, frame_count=%s",
        len(bases),
        provenance["frame_count"],
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())

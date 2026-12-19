"""Archived 141-frame payload and provenance header validator for WSCG Explorer."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

ARCHIVE_FRAME_COUNT: Final[int] = 141
MAX_FRAME_INDEX: Final[int] = 140
SUPPORTED_SCHEMA_VERSION: Final[str] = "wscg-frame-payload/v1"

_SOURCE_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$"
)
_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_FLOATING_REFS: Final[frozenset[str]] = frozenset({"head", "main", "master", "latest"})
_MIN_DT_S: Final[float] = 1e-6
_MAX_DT_S: Final[float] = 1.0


class ArchivedFramePayloadError(ValueError):
    """Contract violation raised when archived frame payload validation fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class ProvenanceHeader:
    """Immutable provenance metadata for an archived WSCG frame payload."""

    schema_version: str
    source_tag: str
    dt_s: float

    def __post_init__(self) -> None:
        schema_version, source_tag, dt_s = _validate_provenance_fields(
            self.schema_version, self.source_tag, self.dt_s
        )
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "source_tag", source_tag)
        object.__setattr__(self, "dt_s", dt_s)


@dataclass(frozen=True, slots=True)
class ArchivedFramePayload:
    """Validated, immutable archived frame payload with canonical SHA-256 digest."""

    frame_index: int
    joint_angles_rad: tuple[tuple[str, float], ...]
    pose_xyz_m: tuple[float, float, float]
    provenance: ProvenanceHeader
    payload_sha256: str

    def __post_init__(self) -> None:
        frame_index = _require_frame_index(self.frame_index)
        joint_angles = _validate_joint_pairs(self.joint_angles_rad)
        pose_xyz = _validate_pose_xyz(self.pose_xyz_m)
        schema_version, source_tag, dt_s = _extract_provenance_fields(self.provenance)
        provenance = ProvenanceHeader(
            schema_version=schema_version,
            source_tag=source_tag,
            dt_s=dt_s,
        )
        digest = compute_canonical_payload_sha256(
            frame_index, joint_angles, pose_xyz, provenance
        )
        _require(
            isinstance(self.payload_sha256, str) and self.payload_sha256 == digest,
            "PAYLOAD_DIGEST_MISMATCH",
            "payload_sha256 does not match recomputed canonical digest",
        )
        object.__setattr__(self, "frame_index", frame_index)
        object.__setattr__(self, "joint_angles_rad", joint_angles)
        object.__setattr__(self, "pose_xyz_m", pose_xyz)
        object.__setattr__(self, "provenance", provenance)


def _require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise ArchivedFramePayloadError(code, message)


def _require_finite_f64(name: str, value: Any, code: str = "INVALID_SCALAR") -> float:
    _require(
        not isinstance(value, bool) and isinstance(value, (int, float)),
        code,
        f"{name} must be a non-bool int or float",
    )
    try:
        scalar = float(value)
    except OverflowError:
        raise ArchivedFramePayloadError(code, f"{name} must be finite") from None
    _require(math.isfinite(scalar), code, f"{name} must be finite")
    _require(
        not (scalar == 0.0 and math.copysign(1.0, scalar) < 0.0),
        code,
        f"{name} must not be signed negative zero (-0.0)",
    )
    return scalar


def _require_frame_index(value: Any) -> int:
    _require(
        not isinstance(value, bool)
        and isinstance(value, int)
        and 0 <= value <= MAX_FRAME_INDEX,
        "INVALID_FRAME_INDEX",
        f"frame_index must be an int in [0, {MAX_FRAME_INDEX}]",
    )
    return int(value)


def _validate_joint_angles(raw: Any) -> tuple[tuple[str, float], ...]:
    _require(
        isinstance(raw, Mapping) and len(raw) > 0,
        "INVALID_VECTOR",
        "joint_angles_rad must be a non-empty mapping",
    )
    items: list[tuple[str, float]] = []
    for key, val in raw.items():
        _require(
            isinstance(key, str) and len(key) > 0,
            "INVALID_VECTOR",
            "joint_angles_rad keys must be non-empty strings",
        )
        items.append((key, _require_finite_f64(f"joint_angles_rad[{key}]", val)))
    items.sort(key=lambda pair: pair[0])
    return tuple(items)


def _validate_joint_pairs(
    raw: Any,
) -> tuple[tuple[str, float], ...]:
    _require(
        isinstance(raw, Sequence)
        and not isinstance(raw, (str, bytes, bytearray))
        and len(raw) > 0,
        "INVALID_VECTOR",
        "joint_angles_rad must be a non-empty sequence of (name, value) pairs",
    )
    pairs: list[tuple[str, float]] = []
    seen: set[str] = set()
    for entry in raw:
        _require(
            isinstance(entry, Sequence)
            and not isinstance(entry, (str, bytes, bytearray))
            and len(entry) == 2,
            "INVALID_VECTOR",
            "joint_angles_rad entries must be (name, value) pairs",
        )
        key, val = entry[0], entry[1]
        _require(
            isinstance(key, str) and len(key) > 0 and key not in seen,
            "INVALID_VECTOR",
            "joint_angles_rad keys must be unique non-empty strings",
        )
        seen.add(key)
        pairs.append((key, _require_finite_f64(f"joint_angles_rad[{key}]", val)))
    pairs.sort(key=lambda pair: pair[0])
    return tuple(pairs)


def _validate_provenance_fields(
    schema_version: Any, source_tag: Any, dt_s_raw: Any
) -> tuple[str, str, float]:
    _require(
        isinstance(schema_version, str) and schema_version == SUPPORTED_SCHEMA_VERSION,
        "INVALID_PROVENANCE",
        f"schema_version must equal {SUPPORTED_SCHEMA_VERSION!r}",
    )
    _require(
        isinstance(source_tag, str)
        and _SOURCE_TAG_RE.fullmatch(source_tag) is not None
        and source_tag.lower() not in _FLOATING_REFS,
        "INVALID_PROVENANCE",
        "source_tag must be an immutable ref matching "
        "^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$",
    )
    dt_s = _require_finite_f64("dt_s", dt_s_raw, "INVALID_PROVENANCE")
    _require(
        _MIN_DT_S <= dt_s <= _MAX_DT_S,
        "INVALID_PROVENANCE",
        f"dt_s must be in [{_MIN_DT_S}, {_MAX_DT_S}]",
    )
    return schema_version, source_tag, dt_s


def _extract_provenance_fields(provenance: Any) -> tuple[str, str, float]:
    _require(
        isinstance(provenance, ProvenanceHeader),
        "INVALID_PROVENANCE",
        "provenance must be a ProvenanceHeader",
    )
    return _validate_provenance_fields(
        getattr(provenance, "schema_version", None),
        getattr(provenance, "source_tag", None),
        getattr(provenance, "dt_s", None),
    )


def _validate_pose_xyz(raw: Any) -> tuple[float, float, float]:
    _require(
        isinstance(raw, Sequence)
        and not isinstance(raw, (str, bytes, bytearray))
        and len(raw) == 3,
        "INVALID_VECTOR",
        "pose_xyz_m must be an exact 3-element sequence",
    )
    x = _require_finite_f64("pose_xyz_m[0]", raw[0])
    y = _require_finite_f64("pose_xyz_m[1]", raw[1])
    z = _require_finite_f64("pose_xyz_m[2]", raw[2])
    return (x, y, z)


def validate_provenance_header(raw: Mapping[str, Any]) -> ProvenanceHeader:
    """Validate and freeze a frame provenance header."""
    _require(
        isinstance(raw, Mapping),
        "INVALID_CONTAINER",
        "provenance must be a mapping",
    )
    schema_version, source_tag, dt_s = _validate_provenance_fields(
        raw.get("schema_version"), raw.get("source_tag"), raw.get("dt_s")
    )
    return ProvenanceHeader(
        schema_version=schema_version,
        source_tag=source_tag,
        dt_s=dt_s,
    )


def compute_canonical_payload_sha256(
    frame_index: int,
    joint_angles_rad: Sequence[tuple[str, float]],
    pose_xyz_m: tuple[float, float, float],
    provenance: ProvenanceHeader,
) -> str:
    """Compute canonical UTF-8 JSON SHA-256 hex digest for validated frame data."""
    frame_index = _require_frame_index(frame_index)
    joint_angles = _validate_joint_pairs(joint_angles_rad)
    pose_xyz = _validate_pose_xyz(pose_xyz_m)
    schema_version, source_tag, dt_s = _extract_provenance_fields(provenance)
    canonical_obj = {
        "frame_index": frame_index,
        "joint_angles_rad": {k: v for k, v in joint_angles},
        "pose_xyz_m": [pose_xyz[0], pose_xyz[1], pose_xyz[2]],
        "provenance": {
            "schema_version": schema_version,
            "source_tag": source_tag,
            "dt_s": dt_s,
        },
    }
    encoded = json.dumps(
        canonical_obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_archived_frame_payload(
    raw_payload: Mapping[str, Any],
    expected_sha256: str | None = None,
) -> ArchivedFramePayload:
    """Validate an archived 141-frame payload and return an immutable model."""
    if not isinstance(raw_payload, Mapping):
        raise ArchivedFramePayloadError(
            "INVALID_CONTAINER", "raw_payload must be a mapping"
        )
    raw_provenance = raw_payload.get("provenance")
    if not isinstance(raw_provenance, Mapping):
        raise ArchivedFramePayloadError(
            "INVALID_CONTAINER", "raw_payload['provenance'] must be a mapping"
        )

    frame_index = _require_frame_index(raw_payload.get("frame_index"))
    joint_angles = _validate_joint_angles(raw_payload.get("joint_angles_rad"))
    pose_xyz = _validate_pose_xyz(raw_payload.get("pose_xyz_m"))
    provenance = validate_provenance_header(raw_provenance)
    digest = compute_canonical_payload_sha256(
        frame_index, joint_angles, pose_xyz, provenance
    )

    _require(
        _HEX64_RE.fullmatch(digest) is not None,
        "PAYLOAD_DIGEST_MISMATCH",
        "computed digest is not a 64-char lowercase hex string",
    )
    if expected_sha256 is not None:
        _require(
            isinstance(expected_sha256, str)
            and _HEX64_RE.fullmatch(expected_sha256) is not None
            and digest == expected_sha256,
            "PAYLOAD_DIGEST_MISMATCH",
            "payload SHA-256 digest does not match expected_sha256",
        )

    return ArchivedFramePayload(
        frame_index=frame_index,
        joint_angles_rad=joint_angles,
        pose_xyz_m=pose_xyz,
        provenance=provenance,
        payload_sha256=digest,
    )

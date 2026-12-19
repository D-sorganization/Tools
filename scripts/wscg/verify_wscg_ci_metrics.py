"""Node-free recompute of the WSCG Explorer ``ci_metrics`` from the raw frame arrays.

``src/web/wscg_explorer/contracts.ts`` checks only ``delta_max`` and
``rms_velocity_m_s`` against the frames, so the declared ``det_r_max_err``,
``orthogonality_max_err`` and ``targetward_dot`` could drift unnoticed. This
verifier recomputes all five metrics with the same formulas and operation order
as the TypeScript contract. It checks that each declared value agrees with its
recompute, that every recompute sits inside its pin, and that the manifest
``payload_sha256`` matches the ECMAScript-canonical JSON of the fixture. Pins and
tolerances come from ``wscg_ci_metrics_settings.json``. Every check raises
:class:`WscgVerificationError` in the function body, so it also holds under
``python -O``.

Run from the repository root:
``python3 -m scripts.wscg.verify_wscg_ci_metrics <fixture.json> [...]``.
"""

from __future__ import annotations

import argparse
import decimal
import hashlib
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.wscg.verify_wscg_caption_and_camera_presets import WscgVerificationError

logger = logging.getLogger(__name__)

DEFAULT_SETTINGS_PATH = Path(__file__).with_name("wscg_ci_metrics_settings.json")
METRIC_KEYS: tuple[str, ...] = (
    "det_r_max_err",
    "orthogonality_max_err",
    "targetward_dot",
    "delta_max",
    "rms_velocity_m_s",
)
_PIN_KEYS: tuple[str, ...] = (
    "det_r_max_err",
    "orthogonality_max_err",
    "delta_max",
    "rms_velocity_m_s",
    "rms_velocity_tol",
    "targetward_dot_min",
)
_UPPER_BOUND_KEYS: tuple[str, ...] = (
    "det_r_max_err",
    "orthogonality_max_err",
    "delta_max",
)
_VECTOR_KEYS: tuple[str, ...] = ("base", "ztcf")
# ECMAScript Number::toString switches to exponent form outside 1e-7 < |x| < 1e21.
_JS_FIXED_MAX_EXPONENT = 21
_JS_FIXED_MIN_EXPONENT = -6


@dataclass(frozen=True)
class CiMetricsSettings:
    """Validated pins and agreement tolerances for the WSCG ``ci_metrics``."""

    frame_count: int
    pins: Mapping[str, float]
    agreement_tol: Mapping[str, float]


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_number(value: object, label: str) -> float:
    if not _is_number(value) or not math.isfinite(float(value)):  # type: ignore[arg-type]
        raise WscgVerificationError(f"{label}: finite number required, got {value!r}")
    return float(value)  # type: ignore[arg-type]


def _number_table(raw: object, keys: tuple[str, ...], label: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise WscgVerificationError(f"{label}: expected an object")
    missing = [key for key in keys if key not in raw]
    if missing:
        raise WscgVerificationError(f"{label}: missing {', '.join(missing)}")
    return {key: _finite_number(raw[key], f"{label}.{key}") for key in keys}


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WscgVerificationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise WscgVerificationError(f"{path}: root must be a JSON object")
    return raw


def load_ci_metrics_settings(path: Path = DEFAULT_SETTINGS_PATH) -> CiMetricsSettings:
    """Load and validate the pins and agreement tolerances."""
    raw = _read_json_object(path)
    frame_count = raw.get("frame_count")
    if (
        not isinstance(frame_count, int)
        or isinstance(frame_count, bool)
        or frame_count <= 0
    ):
        raise WscgVerificationError(
            f"frame_count: positive integer required, got {frame_count!r}"
        )
    tolerances = _number_table(raw.get("agreement_tol"), METRIC_KEYS, "agreement_tol")
    non_positive = [key for key, tol in tolerances.items() if tol <= 0]
    if non_positive:
        raise WscgVerificationError(
            f"agreement_tol: must be positive: {', '.join(non_positive)}"
        )
    pins = _number_table(raw.get("pins"), _PIN_KEYS, "pins")
    return CiMetricsSettings(
        frame_count=frame_count, pins=pins, agreement_tol=tolerances
    )


def js_number_string(value: float) -> str:
    """Format a finite float exactly as ECMAScript ``Number.prototype.toString``."""
    number = _finite_number(value, "number")
    if number == 0:
        return "0"
    sign = "-" if number < 0 else ""
    parsed = decimal.Decimal(repr(abs(number))).normalize().as_tuple()
    digits = "".join(str(d) for d in parsed.digits)
    exponent = int(parsed.exponent) + len(digits)
    if len(digits) <= exponent <= _JS_FIXED_MAX_EXPONENT:
        body = digits + "0" * (exponent - len(digits))
    elif 0 < exponent <= _JS_FIXED_MAX_EXPONENT:
        body = f"{digits[:exponent]}.{digits[exponent:]}"
    elif _JS_FIXED_MIN_EXPONENT < exponent <= 0:
        body = f"0.{'0' * -exponent}{digits}"
    else:
        mantissa = digits[0] + (f".{digits[1:]}" if len(digits) > 1 else "")
        body = f"{mantissa}e{'+' if exponent > 0 else '-'}{abs(exponent - 1)}"
    return sign + body


def canonical_json(value: object) -> str:
    """Serialise ``value`` like ``canonicalJson`` in ``contracts.ts`` (sorted keys)."""
    if value is None or isinstance(value, (bool, str)):
        return json.dumps(value)
    if _is_number(value):
        if not math.isfinite(float(value)):  # type: ignore[arg-type]
            raise WscgVerificationError("canonical_json: non-finite number")
        return js_number_string(float(value))  # type: ignore[arg-type]
    if isinstance(value, list):
        return "[" + ",".join(canonical_json(item) for item in value) + "]"
    if isinstance(value, dict):
        items = (
            f"{json.dumps(key)}:{canonical_json(value[key])}" for key in sorted(value)
        )
        return "{" + ",".join(items) + "}"
    raise WscgVerificationError(
        f"canonical_json: unsupported type {type(value).__name__}"
    )


def verify_payload_digest(document: Mapping[str, Any]) -> str:
    """Check the manifest ``payload_sha256`` against the canonical fixture JSON."""
    manifest = document.get("manifest")
    fixture = document.get("fixture")
    if not isinstance(manifest, dict) or not isinstance(fixture, dict):
        raise WscgVerificationError(
            "document: 'manifest' and 'fixture' objects required"
        )
    digest = hashlib.sha256(canonical_json(fixture).encode("utf-8")).hexdigest()
    if digest != manifest.get("payload_sha256"):
        raise WscgVerificationError(
            "SHA-256 mismatch: fixture payload differs from manifest"
        )
    return digest


def _vector(value: object, label: str, length: int = 3) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise WscgVerificationError(f"{label}: expected a list of length {length}")
    return [
        _finite_number(item, f"{label}[{index}]") for index, item in enumerate(value)
    ]


def _matrix(value: object, label: str) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != 3:
        raise WscgVerificationError(f"{label}: expected 3x3")
    return [_vector(row, f"{label}[{index}]") for index, row in enumerate(value)]


def _det3(m: list[list[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _require_finite_metric(value: float, label: str) -> float:
    """Fail closed when finite inputs overflow/cancel into a non-finite metric.

    ``max(err, nan)`` silently keeps the old value and ``nan > tol`` is
    False, so a NaN recompute would otherwise pass pins and agreement.
    """
    if not math.isfinite(value):
        raise WscgVerificationError(f"{label}: non-finite recompute {value!r}")
    return value


def _orthogonality_error(m: list[list[float]]) -> float:
    diffs = []
    for i in range(3):
        for j in range(3):
            identity = 1 if i == j else 0
            diffs.append(
                m[0][i] * m[0][j] + m[1][i] * m[1][j] + m[2][i] * m[2][j] - identity
            )
    # hypot scales internally, avoiding the d*d overflow of a plain sum of squares.
    return math.hypot(*diffs)


def _frame_metric_errors(
    frame: object, index: int
) -> tuple[float, float, float, list[list[float]]]:
    """Finite det/orthogonality/delta errors and matrix for one frame."""
    if not isinstance(frame, dict):
        raise WscgVerificationError(f"frames[{index}]: expected an object")
    matrix = _matrix(frame.get("rotation_matrix"), f"frames[{index}].rotation_matrix")
    base, ztcf = (_vector(frame.get(k), f"frames[{index}].{k}") for k in _VECTOR_KEYS)
    det_err = _require_finite_metric(
        abs(_det3(matrix) - 1), f"frames[{index}].det_r_max_err"
    )
    orth_err = _require_finite_metric(
        _orthogonality_error(matrix),
        f"frames[{index}].orthogonality_max_err",
    )
    delta = 0.0
    for component, (b, z) in enumerate(zip(base, ztcf, strict=True)):
        delta = max(
            delta,
            _require_finite_metric(
                abs(b - z), f"frames[{index}].delta_max[{component}]"
            ),
        )
    return det_err, orth_err, delta, matrix


def _rms_velocity(velocity: list[float]) -> float:
    """Finite RMS velocity, keeping TS order with a hypot fallback on overflow."""
    squares = 0.0
    for v in velocity:
        squares += v * v
    if math.isfinite(squares):
        rms_value = math.sqrt(squares / len(velocity))
    else:
        rms_value = math.hypot(*velocity) / math.sqrt(len(velocity))
    return _require_finite_metric(rms_value, "rms_velocity_m_s")


def recompute_ci_metrics(
    fixture: Mapping[str, Any], settings: CiMetricsSettings
) -> dict[str, float]:
    """Recompute the five ``ci_metrics`` from the raw frame and velocity arrays."""
    frames = fixture.get("frames")
    if not isinstance(frames, list) or len(frames) != settings.frame_count:
        raise WscgVerificationError(f"frames: expected {settings.frame_count} frames")
    velocity = _vector(
        fixture.get("velocity_m_s"), "velocity_m_s", settings.frame_count
    )
    det_err = orth_err = delta = 0.0
    matrices = []
    for index, frame in enumerate(frames):
        frame_det, frame_orth, frame_delta, matrix = _frame_metric_errors(frame, index)
        det_err, orth_err = max(det_err, frame_det), max(orth_err, frame_orth)
        delta = max(delta, frame_delta)
        matrices.append(matrix)
    target = fixture.get("target_frame_index")
    if (
        not isinstance(target, int)
        or isinstance(target, bool)
        or not 0 <= target < len(frames)
    ):
        raise WscgVerificationError(f"target_frame_index: out of range, got {target!r}")
    e_hat = _vector(fixture.get("targetward_e_hat"), "targetward_e_hat")
    row = matrices[target][0]
    # TS operation order; plain arithmetic yields inf/nan (never raises) on
    # overflow, so _require_finite_metric fails closed as WscgVerificationError.
    targetward_dot = _require_finite_metric(
        row[0] * e_hat[0] + row[1] * e_hat[1] + row[2] * e_hat[2],
        "targetward_dot",
    )
    return {
        "det_r_max_err": det_err,
        "orthogonality_max_err": orth_err,
        "targetward_dot": targetward_dot,
        "delta_max": delta,
        "rms_velocity_m_s": _rms_velocity(velocity),
    }


def _check_pins(recomputed: Mapping[str, float], pins: Mapping[str, float]) -> None:
    for key in _UPPER_BOUND_KEYS:
        if not (math.isfinite(recomputed[key]) and recomputed[key] <= pins[key]):
            raise WscgVerificationError(
                f"{key}: {recomputed[key]!r} exceeds pin {pins[key]!r}"
            )
    rms = recomputed["rms_velocity_m_s"]
    if not (
        math.isfinite(rms)
        and abs(rms - pins["rms_velocity_m_s"]) <= pins["rms_velocity_tol"]
    ):
        raise WscgVerificationError(
            f"rms_velocity_m_s: {rms!r} outside "
            f"{pins['rms_velocity_m_s']!r} +/- {pins['rms_velocity_tol']!r}"
        )
    if not (
        math.isfinite(recomputed["targetward_dot"])
        and recomputed["targetward_dot"] > pins["targetward_dot_min"]
    ):
        raise WscgVerificationError(
            f"targetward_dot: {recomputed['targetward_dot']!r} must exceed "
            f"{pins['targetward_dot_min']!r}"
        )


def verify_ci_metrics(
    fixture: Mapping[str, Any], settings: CiMetricsSettings
) -> dict[str, float]:
    """Check declared ``ci_metrics`` against the recompute and the pins; return the recompute."""
    recomputed = recompute_ci_metrics(fixture, settings)
    declared = fixture.get("ci_metrics")
    if not isinstance(declared, dict):
        raise WscgVerificationError("ci_metrics: expected an object")
    for key in METRIC_KEYS:
        if key not in declared:
            raise WscgVerificationError(f"ci_metrics.{key}: missing")
        value = _finite_number(declared[key], f"ci_metrics.{key}")
        diff = abs(value - recomputed[key])
        if not (math.isfinite(diff) and diff <= settings.agreement_tol[key]):
            raise WscgVerificationError(
                f"ci_metrics.{key}: declared {value!r} disagrees with frames {recomputed[key]!r}"
            )
    _check_pins(recomputed, settings.pins)
    return recomputed


def verify_fixture_file(path: Path, settings: CiMetricsSettings) -> dict[str, float]:
    """Verify the payload digest and the ``ci_metrics`` of a fixture document file."""
    document = _read_json_object(path)
    verify_payload_digest(document)
    return verify_ci_metrics(document["fixture"], settings)


def main(argv: list[str] | None = None) -> int:
    """CLI: exit 0 when every fixture verifies, else log the reason and exit 1."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "fixtures", nargs="+", type=Path, help="Fixture document JSON files."
    )
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_PATH)
    args = parser.parse_args(argv)
    try:
        settings = load_ci_metrics_settings(args.settings)
        for path in args.fixtures:
            metrics = verify_fixture_file(path, settings)
            logger.info("%s: ci_metrics verified %s", path, metrics)
    except WscgVerificationError as exc:
        logger.error("WSCG ci_metrics verification failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())

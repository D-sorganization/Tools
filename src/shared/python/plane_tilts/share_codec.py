"""Strict v=1 shareable-URL codec for Plane Tilts Lab state: a Python oracle (#6383).

Mirrors ``planeTiltsShare.ts`` so the two implementations can be compared on the same
URLs. Encoding validates and raises :class:`PlaneTiltsShareError`; decoding of a
``str`` is total: any defect returns the default state with ``fallback_applied=True``
and an error code. Numbers use ECMAScript ``Number::toString`` spelling (the shortest
round-trip digits with JavaScript's decimal/exponent switch), so a Python-built URL
equals a TypeScript one.

Every guard is an explicit ``if ...: raise`` so ``python -O`` keeps them. The module is
pure: no I/O, RNG or clocks.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Final
from urllib.parse import quote, unquote

import numpy as np

__all__ = [
    "APPROVED_CLUB_MESH_IDS",
    "DEFAULT_PLANE_TILTS_STATE",
    "PlaneTiltsShareDecodeResult",
    "PlaneTiltsShareError",
    "PlaneTiltsShareState",
    "decode_plane_tilts_url_v1",
    "encode_plane_tilts_url_v1",
    "js_number_string",
]

SHARE_VERSION: Final[str] = "1"
APPROVED_CLUB_MESH_IDS: Final[tuple[str, ...]] = ("driver-10.5", "iron-7")
_HALF_PI: Final[float] = math.pi / 2.0
_MAX_BALL_SPEED_MPS: Final[float] = 150.0
_MAX_SPIN_RAD_S: Final[float] = 1500.0
_MAX_YAW_DEG: Final[float] = 180.0
_MAX_TILT_DEG: Final[float] = 90.0
_JS_EXPONENT_HIGH: Final[int] = 21
_JS_EXPONENT_LOW: Final[int] = -6
_DECIMAL_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"-?([0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_BAD_PERCENT: Final[re.Pattern[str]] = re.compile(r"%(?![0-9A-Fa-f]{2})")
_CLUB_URL_KEY: Final[str] = "club"


class PlaneTiltsShareError(ValueError):
    """A share state or input violated the codec contract."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code


@dataclass(frozen=True, slots=True)
class PlaneTiltsShareState:
    """Shareable Plane Tilts Lab state; angles in the units named by each field."""

    yaw_deg: float
    side_tilt_deg: float
    forward_tilt_deg: float
    ball_speed_mps: float
    launch_angle_rad: float
    azimuth_rad: float
    spin_rad_s: float
    spin_axis_tilt_rad: float
    club_mesh_id: str


@dataclass(frozen=True, slots=True)
class PlaneTiltsShareDecodeResult:
    """Decode outcome; ``error_code`` is None unless the default was substituted."""

    state: PlaneTiltsShareState
    fallback_applied: bool
    error_code: str | None


@dataclass(frozen=True, slots=True)
class _NumericField:
    """One numeric URL field; bounds are closed unless its ``open_*`` flag is set."""

    key: str
    url_key: str
    low: float
    high: float
    open_low: bool = False
    open_high: bool = False


# Fixed order: it defines the canonical URL.
_NUMERIC_FIELDS: Final[tuple[_NumericField, ...]] = (
    _NumericField("yaw_deg", "yaw", -_MAX_YAW_DEG, _MAX_YAW_DEG),
    _NumericField("side_tilt_deg", "side", -_MAX_TILT_DEG, _MAX_TILT_DEG),
    _NumericField("forward_tilt_deg", "fwd", -_MAX_TILT_DEG, _MAX_TILT_DEG),
    _NumericField("ball_speed_mps", "spd", 0.0, _MAX_BALL_SPEED_MPS, open_low=True),
    _NumericField("launch_angle_rad", "la", -_HALF_PI, _HALF_PI, True, True),
    _NumericField("azimuth_rad", "az", -math.pi, math.pi),
    _NumericField("spin_rad_s", "spin", 0.0, _MAX_SPIN_RAD_S),
    _NumericField("spin_axis_tilt_rad", "axt", -_HALF_PI, _HALF_PI),
)
_URL_KEYS: Final[tuple[str, ...]] = (
    "v",
    *(field.url_key for field in _NUMERIC_FIELDS),
    _CLUB_URL_KEY,
)

DEFAULT_PLANE_TILTS_STATE: Final[PlaneTiltsShareState] = PlaneTiltsShareState(
    yaw_deg=0.0,
    side_tilt_deg=0.0,
    forward_tilt_deg=0.0,
    ball_speed_mps=65.0,
    launch_angle_rad=0.22,
    azimuth_rad=0.0,
    spin_rad_s=260.0,
    spin_axis_tilt_rad=0.0,
    club_mesh_id=APPROVED_CLUB_MESH_IDS[0],
)


def js_number_string(value: float) -> str:
    """Return ``String(value)`` as ECMAScript spells it (finite ``value`` only)."""
    number = _real_or_none(value)
    if number is None:
        raise PlaneTiltsShareError(
            "SHARE_INVALID_NUMBER", "value must be a finite real"
        )
    if number == 0.0:
        return "0"
    sign, digit_tuple, exponent = Decimal(repr(abs(number))).as_tuple()
    if not isinstance(exponent, int):
        raise PlaneTiltsShareError("SHARE_INVALID_NUMBER", "value must be finite")
    digits = "".join(map(str, digit_tuple)).rstrip("0") or "0"
    point = len(digit_tuple) + exponent  # value = 0.<digits> * 10**point
    count = len(digits)
    if count <= point <= _JS_EXPONENT_HIGH:
        body = digits + "0" * (point - count)
    elif 0 < point <= _JS_EXPONENT_HIGH:
        body = f"{digits[:point]}.{digits[point:]}"
    elif _JS_EXPONENT_LOW < point <= 0:
        body = f"0.{'0' * -point}{digits}"
    else:
        power = point - 1
        mantissa = digits if count == 1 else f"{digits[0]}.{digits[1:]}"
        body = f"{mantissa}e{'+' if power >= 0 else '-'}{abs(power)}"
    return f"-{body}" if number < 0 else body


def _in_range(value: float, field: _NumericField) -> bool:
    above = value > field.low if field.open_low else value >= field.low
    below = value < field.high if field.open_high else value <= field.high
    return above and below


def _real_or_none(raw: object) -> float | None:
    """Return a finite float for a real non-bool number, else None."""
    if isinstance(raw, (bool, np.bool_, np.timedelta64)) or not isinstance(
        raw, (int, float, np.integer, np.floating)
    ):
        return None
    try:
        number = float(raw)
    except OverflowError:
        return None
    if number == 0.0 and raw != 0:
        return None
    return number if math.isfinite(number) else None


def _validated_state(values: dict[str, object], club: object) -> PlaneTiltsShareState:
    """Single validator for encode and decode: numbers in order, then the club."""
    checked: dict[str, float] = {}
    for field in _NUMERIC_FIELDS:
        number = _real_or_none(values.get(field.key))
        if number is None:
            raise PlaneTiltsShareError("SHARE_INVALID_NUMBER", field.key)
        if not _in_range(number, field):
            raise PlaneTiltsShareError("SHARE_OUT_OF_RANGE", field.key)
        checked[field.key] = number + 0.0  # canonical +0.0, never -0.0
    if not isinstance(club, str) or club not in APPROVED_CLUB_MESH_IDS:
        raise PlaneTiltsShareError("SHARE_INVALID_CLUB", repr(club))
    return PlaneTiltsShareState(club_mesh_id=club, **checked)


def encode_plane_tilts_url_v1(state: PlaneTiltsShareState) -> str:
    """Return the canonical ``v=1&yaw=...&club=...`` query string (no leading ``?``)."""
    if not isinstance(state, PlaneTiltsShareState):
        raise PlaneTiltsShareError(
            "SHARE_BAD_INPUT", "state must be a PlaneTiltsShareState"
        )
    valid = _validated_state(
        {field.key: getattr(state, field.key) for field in _NUMERIC_FIELDS},
        state.club_mesh_id,
    )
    pairs = [
        f"{field.url_key}={js_number_string(getattr(valid, field.key))}"
        for field in _NUMERIC_FIELDS
    ]
    club = quote(valid.club_mesh_id, safe="-_.!~*'()")
    return "&".join([f"v={SHARE_VERSION}", *pairs, f"{_CLUB_URL_KEY}={club}"])


def _decode_component(text: str) -> str:
    """Decode like ``decodeURIComponent`` once ``+`` is a space; strict on bad input."""
    spaced = text.replace("+", " ")
    if _BAD_PERCENT.search(spaced):
        raise PlaneTiltsShareError("SHARE_MALFORMED", "bad percent escape")
    try:
        return unquote(spaced, errors="strict")
    except UnicodeDecodeError as exc:
        raise PlaneTiltsShareError("SHARE_MALFORMED", "bad UTF-8 escape") from exc


def _parse_query(text: str) -> dict[str, str]:
    """Accept ``query``, ``?query`` or a full URL; a ``#fragment`` is ignored."""
    without_hash = text.split("#", 1)[0]
    query = without_hash[without_hash.find("?") + 1 :]
    params: dict[str, str] = {}
    for pair in (part for part in query.split("&") if part != ""):
        separator = pair.find("=")
        key = _decode_component(pair if separator == -1 else pair[:separator])
        if key in params:
            raise PlaneTiltsShareError("SHARE_DUPLICATE_FIELD", key)
        if key not in _URL_KEYS:
            raise PlaneTiltsShareError("SHARE_UNKNOWN_FIELD", key)
        params[key] = (
            "" if separator == -1 else _decode_component(pair[separator + 1 :])
        )
    return params


def _decode_number(raw: str) -> float | None:
    """Reject nonzero significands lost to underflow, including negative spin."""
    match = _DECIMAL_PATTERN.fullmatch(raw)
    if match is None:
        return None
    number = float(raw)
    if number == 0.0 and re.search("[1-9]", match[1]):
        return None
    return number


def _decode_state(text: str) -> PlaneTiltsShareState:
    params = _parse_query(text)
    if "v" not in params:
        raise PlaneTiltsShareError("SHARE_MISSING_VERSION")
    if params["v"] != SHARE_VERSION:
        raise PlaneTiltsShareError("SHARE_UNSUPPORTED_VERSION", params["v"])
    for key in _URL_KEYS:
        if key not in params:
            raise PlaneTiltsShareError("SHARE_MISSING_FIELD", key)
    values: dict[str, object] = {}
    for field in _NUMERIC_FIELDS:
        raw = params[field.url_key]
        values[field.key] = _decode_number(raw)
    return _validated_state(values, params[_CLUB_URL_KEY])


def decode_plane_tilts_url_v1(text: str) -> PlaneTiltsShareDecodeResult:
    """Decode a shared URL; total for ``str`` and never leaks a non-finite value."""
    if not isinstance(text, str):
        raise PlaneTiltsShareError(
            "SHARE_BAD_INPUT", f"expected str, got {type(text).__name__}"
        )
    try:
        return PlaneTiltsShareDecodeResult(_decode_state(text), False, None)
    except PlaneTiltsShareError as exc:
        return PlaneTiltsShareDecodeResult(DEFAULT_PLANE_TILTS_STATE, True, exc.code)

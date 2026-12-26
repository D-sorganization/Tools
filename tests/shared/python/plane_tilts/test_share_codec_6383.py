"""Strict v=1 Plane Tilts share-URL codec oracle (#6383).

Mirrors ``planeTiltsShare.ts``: encode validates and raises, decode is total and
falls back to the default state with an error code. Every guard is an explicit raise,
so the suite behaves the same under ``python -O``.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from shared.python.plane_tilts.share_codec import (
    APPROVED_CLUB_MESH_IDS,
    DEFAULT_PLANE_TILTS_STATE,
    PlaneTiltsShareError,
    PlaneTiltsShareState,
    decode_plane_tilts_url_v1,
    encode_plane_tilts_url_v1,
    js_number_string,
)

pytestmark = pytest.mark.unit

DEFAULT_URL = (
    "v=1&yaw=0&side=0&fwd=0&spd=65&la=0.22&az=0&spin=260&axt=0&club=driver-10.5"
)


def _state(**overrides: Any) -> PlaneTiltsShareState:
    """Return a valid non-default state with ``overrides`` applied."""
    base = PlaneTiltsShareState(
        yaw_deg=12.5,
        side_tilt_deg=-4.25,
        forward_tilt_deg=7.0,
        ball_speed_mps=71.3,
        launch_angle_rad=0.31,
        azimuth_rad=-0.05,
        spin_rad_s=310.0,
        spin_axis_tilt_rad=0.12,
        club_mesh_id="iron-7",
    )
    return dataclasses.replace(base, **overrides)


# Expected values are String(x) from Node (ECMAScript Number::toString).
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0"),
        (-0.0, "0"),
        (65.0, "65"),
        (0.22, "0.22"),
        (1e-7, "1e-7"),
        (1.5e-7, "1.5e-7"),
        (1.2345e-10, "1.2345e-10"),
        (123456789012345680000.0, "123456789012345680000"),
        (1e21, "1e+21"),
        (-3.5, "-3.5"),
        (0.000001, "0.000001"),
        (1500.0, "1500"),
        (0.1 + 0.2, "0.30000000000000004"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (12345.678, "12345.678"),
    ],
)
def test_js_number_string_matches_ecmascript(value: float, expected: str) -> None:
    """The shortest round-trip form uses JavaScript's decimal/exponent switch."""
    assert js_number_string(value) == expected


def test_default_state_encodes_to_the_canonical_url() -> None:
    """The default state has one canonical field order and spelling."""
    assert encode_plane_tilts_url_v1(DEFAULT_PLANE_TILTS_STATE) == DEFAULT_URL


def test_round_trip_is_exact_and_deterministic() -> None:
    """Decoding an encoded state returns the identical state without fallback."""
    state = _state()
    url = encode_plane_tilts_url_v1(state)
    assert url == encode_plane_tilts_url_v1(state)
    result = decode_plane_tilts_url_v1(url)
    assert result.fallback_applied is False
    assert result.error_code is None
    assert result.state == state


@pytest.mark.parametrize("prefix", ["", "?", "https://example.test/lab?"])
def test_decode_accepts_query_leading_question_mark_or_full_url(prefix: str) -> None:
    """A bare query, a leading ``?`` and a full URL with a fragment all decode."""
    result = decode_plane_tilts_url_v1(f"{prefix}{DEFAULT_URL}#frag")
    assert result.error_code is None
    assert result.state == DEFAULT_PLANE_TILTS_STATE


def test_negative_zero_is_canonicalised_on_encode_and_decode() -> None:
    """``-0`` never reaches a URL or a decoded state."""
    url = encode_plane_tilts_url_v1(_state(yaw_deg=-0.0))
    assert "yaw=0&" in url
    decoded = decode_plane_tilts_url_v1(DEFAULT_URL.replace("yaw=0", "yaw=-0"))
    assert math.copysign(1.0, decoded.state.yaw_deg) == 1.0


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("", "SHARE_MISSING_VERSION"),
        ("garbage", "SHARE_UNKNOWN_FIELD"),
        (DEFAULT_URL.replace("v=1", "v=2"), "SHARE_UNSUPPORTED_VERSION"),
        (DEFAULT_URL.replace("v=1&", ""), "SHARE_MISSING_VERSION"),
        (DEFAULT_URL + "&yaw=1", "SHARE_DUPLICATE_FIELD"),
        (DEFAULT_URL + "&extra=1", "SHARE_UNKNOWN_FIELD"),
        (DEFAULT_URL.replace("&axt=0", ""), "SHARE_MISSING_FIELD"),
        (DEFAULT_URL.replace("yaw=0", "yaw=abc"), "SHARE_INVALID_NUMBER"),
        (DEFAULT_URL.replace("yaw=0", "yaw=0x10"), "SHARE_INVALID_NUMBER"),
        (DEFAULT_URL.replace("yaw=0", "yaw=Infinity"), "SHARE_INVALID_NUMBER"),
        (DEFAULT_URL.replace("yaw=0", "yaw=NaN"), "SHARE_INVALID_NUMBER"),
        (DEFAULT_URL.replace("yaw=0", "yaw=%20 1"), "SHARE_INVALID_NUMBER"),
        (DEFAULT_URL.replace("yaw=0", "yaw=1e999"), "SHARE_INVALID_NUMBER"),
        (DEFAULT_URL.replace("yaw=0", "yaw=%DD"), "SHARE_MALFORMED"),
        (DEFAULT_URL.replace("yaw=0", "yaw=%zz"), "SHARE_MALFORMED"),
        (DEFAULT_URL.replace("yaw=0", "yaw=181"), "SHARE_OUT_OF_RANGE"),
        (DEFAULT_URL.replace("spd=65", "spd=0"), "SHARE_OUT_OF_RANGE"),
        (DEFAULT_URL.replace("spd=65", "spd=150.5"), "SHARE_OUT_OF_RANGE"),
        (DEFAULT_URL.replace("la=0.22", "la=1.5707963267948966"), "SHARE_OUT_OF_RANGE"),
        (DEFAULT_URL.replace("spin=260", "spin=1500.1"), "SHARE_OUT_OF_RANGE"),
        (DEFAULT_URL.replace("club=driver-10.5", "club=putter"), "SHARE_INVALID_CLUB"),
        (DEFAULT_URL.replace("club=driver-10.5", "club="), "SHARE_INVALID_CLUB"),
    ],
)
def test_malformed_urls_fall_back_to_the_default_with_a_code(
    text: str, code: str
) -> None:
    """Decode never raises: a defect yields the default state plus its error code."""
    result = decode_plane_tilts_url_v1(text)
    assert result.fallback_applied is True
    assert result.error_code == code
    assert result.state == DEFAULT_PLANE_TILTS_STATE


def test_range_edges_follow_open_and_closed_bounds() -> None:
    """Closed bounds accept their edge; open bounds reject it."""
    assert (
        decode_plane_tilts_url_v1(DEFAULT_URL.replace("yaw=0", "yaw=180")).error_code
        is None
    )
    assert (
        decode_plane_tilts_url_v1(DEFAULT_URL.replace("yaw=0", "yaw=-180")).error_code
        is None
    )
    assert (
        decode_plane_tilts_url_v1(DEFAULT_URL.replace("spd=65", "spd=150")).error_code
        is None
    )
    assert (
        decode_plane_tilts_url_v1(DEFAULT_URL.replace("spd=65", "spd=0")).error_code
        is not None
    )
    assert (
        decode_plane_tilts_url_v1(DEFAULT_URL.replace("spin=260", "spin=0")).error_code
        is None
    )


def test_percent_encoded_club_and_plus_decode_like_javascript() -> None:
    """``%2E`` decodes in the club id; ``+`` becomes a space, so no club matches."""
    ok = decode_plane_tilts_url_v1(DEFAULT_URL.replace("driver-10.5", "driver-10%2E5"))
    assert ok.error_code is None
    bad = decode_plane_tilts_url_v1(DEFAULT_URL.replace("driver-10.5", "driver+10.5"))
    assert bad.error_code == "SHARE_INVALID_CLUB"


@pytest.mark.parametrize(
    "override",
    [
        {"yaw_deg": float("nan")},
        {"yaw_deg": float("inf")},
        {"yaw_deg": 181.0},
        {"yaw_deg": True},
        {"yaw_deg": "1"},
        {"yaw_deg": None},
        {"ball_speed_mps": 0.0},
        {"launch_angle_rad": math.pi / 2},
        {"club_mesh_id": "putter"},
        {"club_mesh_id": 3},
    ],
)
def test_encode_rejects_invalid_states(override: dict[str, Any]) -> None:
    """Encode is the strict side: bad values raise PlaneTiltsShareError with a code."""
    with pytest.raises(PlaneTiltsShareError) as caught:
        encode_plane_tilts_url_v1(_state(**override))
    assert caught.value.code.startswith("SHARE_")


def test_encode_accepts_ints_and_numpy_scalars() -> None:
    """Integers and NumPy scalars are real numbers; ``bool`` never is."""
    url = encode_plane_tilts_url_v1(_state(yaw_deg=5, ball_speed_mps=np.float64(70.0)))
    assert "yaw=5&" in url and "spd=70&" in url


def test_encode_rejects_a_non_state_object() -> None:
    """The argument must be a PlaneTiltsShareState."""
    with pytest.raises(PlaneTiltsShareError):
        encode_plane_tilts_url_v1({"yaw_deg": 0.0})  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, 3, b"v=1", ["v=1"]])
def test_decode_rejects_non_string_input_as_a_contract_error(bad: object) -> None:
    """Totality covers strings; any other type is a caller bug and raises."""
    with pytest.raises(PlaneTiltsShareError) as caught:
        decode_plane_tilts_url_v1(bad)  # type: ignore[arg-type]
    assert caught.value.code == "SHARE_BAD_INPUT"


def test_states_are_immutable_and_clubs_are_the_approved_set() -> None:
    """States are frozen, and the default club is an approved mesh id."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_PLANE_TILTS_STATE.yaw_deg = 1.0  # type: ignore[misc]
    assert DEFAULT_PLANE_TILTS_STATE.club_mesh_id in APPROVED_CLUB_MESH_IDS


_NUMBER_CASES = (
    Path(__file__).resolve().parents[4]
    / "src/rate_of_closure/web/src/model/__fixtures__/plane_tilts_share_numbers_v1.json"
)


@pytest.mark.parametrize("case", json.loads(_NUMBER_CASES.read_text(encoding="utf-8")))
def test_shared_spin_boundaries(case: dict[str, str]) -> None:
    """An unrepresentable spin must never become a valid spinless launch."""
    query = DEFAULT_URL.replace("spin=260", f"spin={case['spin']}")
    result = decode_plane_tilts_url_v1(query)
    assert result.error_code == case.get("error")
    assert result.fallback_applied == ("error" in case)
    if result.fallback_applied:
        assert result.state == DEFAULT_PLANE_TILTS_STATE
    else:
        expected = DEFAULT_URL.replace("spin=260", f"spin={case['canonical']}")
        assert encode_plane_tilts_url_v1(result.state) == expected


@pytest.mark.parametrize(
    "number", [10**400, np.timedelta64(1, "s")], ids=["overflow", "duration"]
)
def test_invalid_numeric_type_has_a_share_error(number: Any) -> None:
    """Both public encoders reject values outside the binary64 real domain."""
    with pytest.raises(PlaneTiltsShareError, match="SHARE_INVALID_NUMBER"):
        encode_plane_tilts_url_v1(_state(spin_rad_s=number))
    with pytest.raises(PlaneTiltsShareError, match="SHARE_INVALID_NUMBER"):
        js_number_string(number)


def test_extended_precision_spin_cannot_disappear_on_encode() -> None:
    """On platforms with wider exponents, narrowing must not erase spin."""
    spin = np.nextafter(np.longdouble(0), np.longdouble(1))
    if float(spin) != 0.0:
        pytest.skip("longdouble has no wider exponent range")
    with pytest.raises(PlaneTiltsShareError, match="SHARE_INVALID_NUMBER"):
        encode_plane_tilts_url_v1(_state(spin_rad_s=spin))

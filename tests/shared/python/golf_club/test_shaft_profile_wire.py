"""Independent station table for shaft interchange and malformed data checks."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from shared.python.golf_club import (
    shaft_profile_from_csv,
    shaft_profile_from_json,
    shaft_profile_to_csv,
    shaft_profile_to_json,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]

# Hand-written input prevents matching encoder/decoder mistakes from cancelling.
_HEADER = (
    "format,shaft_id,frame_id,raw_length_m,cut_length_m,tip_trim_m,butt_trim_m,"
    "insertion_depth_m,source_name,measurement_method,uncertainty_note,source_uri,"
    "data_license,position_m,outer_diameter_m,inner_diameter_m,linear_density_kg_m,"
    "ei_about_x_n_m2,ei_about_y_n_m2,gj_n_m2,damping_ratio,spine_angle_rad"
)
_METADATA = (
    "golf_club.shaft_profile/1,taper,shaft,1,.70,.20,.10,.04,"
    '"synthetic, ""A""",linear,illustrative,,,'
)
_BUTT = _METADATA + "0,.014,.012,5e-2,52,41,27,0,-.25"
_TIP = _METADATA + "1,.009,.007,9e-2,26,19,16,.02,7"
_TABLE = "\r\n".join((_HEADER, _BUTT, _TIP))


def test_trimmed_linear_density_and_unwrapped_axes_survive_interchange() -> None:
    """Read external CSV, cross JSON, then return to a self-contained CSV."""
    profile = shaft_profile_from_csv(_TABLE)
    wire = shaft_profile_to_json(profile)
    restored = shaft_profile_from_json(wire)
    assert shaft_profile_from_csv(shaft_profile_to_csv(restored)) == profile

    # The retained interval [0.10, 0.80] m includes the inserted 40 mm.
    # Its mean density equals lambda(0.45) for lambda(x) = 0.05 + 0.04*x.
    assert restored.cut_mass_kg == pytest.approx(0.70 * (0.05 + 0.04 * 0.45))
    assert restored.flexible_length_m == pytest.approx(0.66)
    provenance = restored.provenance
    assert provenance.source_name == 'synthetic, "A"'
    assert provenance.source_uri is None and provenance.data_license is None
    tip = json.loads(wire)["stations"][-1]
    assert tip["ei_about_x_n_m2"] == 26
    assert tip["ei_about_y_n_m2"] == 19
    assert tip["gj_n_m2"] == 16
    assert tip["spine_angle_rad"] == 7  # unwrapped, greater than 2*pi


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (f"{_HEADER}\n{_BUTT}", "at least two"),
        (_TABLE.replace("9e-2", "90 g/m"), "linear_density_kg_m"),
        (_TABLE.replace("9e-2", "1e999"), "linear_density_kg_m.*finite"),
        (_TABLE.rsplit(",", 1)[0], "spine_angle_rad"),
    ],
)
def test_station_csv_rejects_ambiguous_or_incomplete_values(
    table: str, message: str
) -> None:
    """Detect a missing endpoint, unit-bearing text, overflow and a short row."""
    with pytest.raises(ValueError, match=message):
        shaft_profile_from_csv(table)


@pytest.mark.parametrize(
    ("operation", "value", "message"),
    [
        (shaft_profile_from_csv, _TABLE.encode(), "string"),
        (shaft_profile_from_json, b"{}", "string"),
        (shaft_profile_to_json, {"shaft_id": "taper"}, "ShaftProfile"),
        (shaft_profile_from_json, '{"format":1}', "format"),
        (
            shaft_profile_from_json,
            '{"format":"golf_club.shaft_profile/1","provenance":{},"stations":{}}',
            "stations",
        ),
    ],
)
def test_shaft_wire_rejects_wrong_input_types(
    operation: Callable[[Any], object], value: object, message: str
) -> None:
    """Reject binary input, unvalidated records and incorrect JSON containers."""
    with pytest.raises(TypeError, match=message):
        operation(value)

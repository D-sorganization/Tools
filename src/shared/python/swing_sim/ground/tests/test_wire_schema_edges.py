"""Structural and semantic edge cases from FLIGHT_TO_GROUND_CONTRACT.md."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from shared.python.swing_sim.ground import (
    GroundSimulationRequest,
    GroundSimulationResult,
    request_from_json,
    request_json_schema,
    result_from_json,
    result_json_schema,
)
from shared.python.swing_sim.ground.contract_wire import (
    record_from_dict,
    record_to_dict,
)

from ._support import _failed_result, _request, _result


def test_zero_gap_and_signed_spin_cross_the_si_boundary() -> None:
    """On a level plane contact occurs at y = radius, with no spin conversion."""
    data = _request().to_dict()
    contact = data["first_penetrating_state"]
    contact["position_m"] = [210, data["ball_radius_m"], -3]
    # 2^-12 is exactly 0.000244140625, halfway at eleven decimal places.
    contact["angular_velocity_rad_s"] = [-1 / 4096, -0.0, 1 / 4096]
    data["max_events"] = 2**53 - 1
    schema = request_json_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(data)

    request = request_from_json(json.dumps(data))
    assert request.unit_system == "SI"
    assert request.max_events == 2**53 - 1
    assert request.first_penetrating_state.angular_velocity_rad_s == (
        -0.00024414063,
        0.0,
        0.00024414063,
    )
    encoded = request.to_json()
    assert '"angular_velocity_rad_s":[-0.00024414063,0,0.00024414063]' in encoded
    assert request_from_json(encoded) == request
    Draft202012Validator(schema).validate(json.loads(encoded))


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("surface", None, "surface.*object"),
        ("max_events", 2**53, "max_events.*safe range"),
        ("calibration", [], "calibration.*object"),
    ],
)
def test_schema_and_request_parser_reject_wrong_shapes(
    field: str, value: object, error: str
) -> None:
    """No malformed record can supply defaults for missing physical inputs."""
    payload = _request().to_dict()
    payload[field] = value
    assert not Draft202012Validator(request_json_schema()).is_valid(payload)
    with pytest.raises(ValueError, match=error):
        GroundSimulationRequest.from_dict(payload)


def test_missing_spin_cannot_default_to_zero() -> None:
    """A physically complete contact requires explicit terminal spin."""
    data = _request().to_dict()
    del data["first_penetrating_state"]["angular_velocity_rad_s"]
    assert not Draft202012Validator(request_json_schema()).is_valid(data)
    with pytest.raises(ValueError, match="contact state fields"):
        request_from_json(json.dumps(data))


@pytest.mark.parametrize("spin", [None, [1, 2], [1, 2, 3, 4], [1, False, 3]])
def test_both_parsers_require_three_numeric_spin_components(spin: object) -> None:
    """A scalar or truncated spin cannot replace signed terminal angular velocity."""
    data = _request().to_dict()
    data["first_penetrating_state"]["angular_velocity_rad_s"] = spin
    assert not Draft202012Validator(request_json_schema()).is_valid(data)
    with pytest.raises(ValueError, match="angular_velocity_rad_s"):
        request_from_json(json.dumps(data))


def test_bracket_must_advance_even_when_gaps_straddle_zero() -> None:
    """Temporal order is a semantic constraint beyond the JSON schema."""
    data = _request().to_dict()
    data["first_penetrating_state"]["time_s"] = data["last_separated_state"]["time_s"]
    Draft202012Validator(request_json_schema()).validate(data)
    with pytest.raises(ValueError, match="strictly increasing"):
        GroundSimulationRequest.from_dict(data)


def test_result_requires_si_and_both_sides_of_a_spin_discontinuity() -> None:
    """Reject unit drift and incomplete event evidence at both boundaries."""
    data = _result().to_dict()
    schema = Draft202012Validator(result_json_schema())
    wrong_units = {**data, "unit_system": "imperial"}
    assert not schema.is_valid(wrong_units)
    with pytest.raises(ValueError, match="unit_system"):
        result_from_json(json.dumps(wrong_units))
    del data["events"][0]["angular_velocity_before_rad_s"]
    assert not schema.is_valid(data)
    with pytest.raises(ValueError, match="ground event fields"):
        result_from_json(json.dumps(data))


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        (("trajectory",), [], "nonempty"),
        (("trajectory", 0, "phase"), "skid", "impact phase"),
        (("events",), [], "first_contact"),
        (("events", 0, "time_s"), 5.1, "first_contact time"),
        (("events", 0, "position_m"), [210, 0, -3], "first_contact position"),
        (("events", 1, "time_s"), 5.0, "nondecreasing"),
        (("events", 3, "time_s"), 8.1, "trajectory interval"),
        (("termination", "time_s"), 8.1, "final trajectory point"),
        (("summary",), None, "require a summary"),
        (("summary", "final_offline_m"), 2.25, "displacement"),
        (("summary", "total_distance_m"), 228, "horizontal position"),
    ],
)
def test_structurally_valid_result_still_requires_coherent_evidence(
    path: tuple[str | int, ...], value: object, error: str
) -> None:
    """Endpoint positions, event times and horizontal distances bind the ledger."""
    data = _result().to_dict()
    parent: Any = data
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    Draft202012Validator(result_json_schema()).validate(data)
    with pytest.raises(ValueError, match=error):
        result_from_json(json.dumps(data))


def test_unavailable_round_trip_preserves_distinct_input_identities() -> None:
    """Unavailable fields are keyed by identity, even for different sources."""
    data = _failed_result().to_dict()
    data["status"] = "unavailable"
    data["termination"]["reason"] = "unavailable_input"
    data["unavailable_fields"] = [
        {
            "field_id": "physical_contact_bracket",
            "reason": "no_physical_contact",
            "provenance": "synthetic flight",
        },
        {
            "field_id": "surface_profile",
            "reason": "unsupported_surface",
            "provenance": "synthetic course",
        },
    ]
    schema = result_json_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(data)
    result = result_from_json(json.dumps(data))
    assert json.loads(result.to_json()) == data
    assert result.summary is None and not result.trajectory and not result.events
    data["unavailable_fields"][1]["field_id"] = "physical_contact_bracket"
    with pytest.raises(ValueError, match="unique"):
        GroundSimulationResult.from_dict(data)


def test_wire_records_and_containers_are_not_interchangeable() -> None:
    """Catch swapped serialization directions and invalid direct collections."""
    data = _result().to_dict()
    with pytest.raises(TypeError, match="dataclass"):
        record_to_dict(data)
    with pytest.raises(TypeError, match="unsupported ground contract record"):
        record_from_dict(dict, data)
    with pytest.raises(ValueError, match="warnings must be a list or tuple"):
        replace(_result(), warnings=cast(Any, iter(())))

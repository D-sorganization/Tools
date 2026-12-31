"""Ground study evidence and SI material-profile wire boundaries."""

from __future__ import annotations

import json
import math
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from shared.python.swing_sim.ground import (
    GroundEvidenceKind,
    profile_json_schema,
    result_from_json,
    validate_profile_payload,
)
from shared.python.swing_sim.ground.profile_validation import parameter_value
from shared.python.swing_sim.ground.study_projection import project_ground_study
from shared.python.swing_sim.ground.study_record import GroundStudyProjection
from shared.python.swing_sim.ground.study_wire import study_to_json
from shared.python.swing_sim.solver.spatial_targets import (
    SpatialTarget,
    SurfaceCircleTolerance,
    TargetPoint,
)

from ._support import _request, _result
from .test_profile_contract import _profile


def test_surface_exit_preserves_observed_endpoint_and_circle_miss() -> None:
    """The recorded endpoint is 5 m from the centre of a 2.5 m circle."""
    data = _result().to_dict()
    data["termination"]["reason"] = "left_surface"
    # Rolling without slip along +x gives v_x = -radius * omega_z.
    velocity = [10 * _request().ball_radius_m, 0, 0]
    spin = [0, 0, -10]
    data["trajectory"][-1].update(
        phase="roll", velocity_m_s=velocity, angular_velocity_rad_s=spin
    )
    data["events"][-1].update(
        event_type="left_surface",
        velocity_before_m_s=velocity,
        velocity_after_m_s=velocity,
        angular_velocity_before_rad_s=spin,
        angular_velocity_after_rad_s=spin,
    )
    result = result_from_json(json.dumps(data))
    target = SpatialTarget(
        "Synthetic circle",
        "landing_area",
        TargetPoint(225, 0, -6.25),
        SurfaceCircleTolerance(2.5),
        "course_surface",
        result.surface_id,
    )
    study = project_ground_study(_request(), result, target=target)
    wire = study.to_json()
    restored = GroundStudyProjection.from_json(wire)
    assert restored == study and restored.to_json() == wire
    payload = json.loads(wire)
    assert payload["status"] == "censored"
    assert payload["solver_eligibility"] == {
        "eligible": False,
        "reasons": ["not_rest_terminated", "missing_profile_binding"],
    }
    final = payload["final_target"]
    assert final["endpoint_kind"] == "final_observed"
    assert final["contact_point_m"] == [228, 0, -2.25]
    assert final["center_residual_m"] == [3, 0, 4]
    assert final["center_distance_m"] == 5
    # Radius is half the centre distance. The closest point bisects the segment.
    assert final["miss"] == {
        "accepted": False,
        "closest_point_m": [226.5, 0, -4.25],
        "distance_m": 2.5,
        "vector_m": [1.5, 0, 2],
    }


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("warnings", {}, "warnings.*array"),
        ("surface", None, "surface.*object"),
        ("model_version", 1, "model_version.*string"),
        ("ball_radius_m", True, "ball_radius_m.*number"),
        ("solver_eligibility", {"eligible": 0, "reasons": []}, "eligible.*boolean"),
    ],
)
def test_study_rejects_implicit_type_coercion(
    field: str, value: object, error: str
) -> None:
    """Wire booleans, collections, numbers and strings must retain their types."""
    data = project_ground_study(_request(), _result()).to_dict()
    data[field] = value
    with pytest.raises(TypeError, match=error):
        GroundStudyProjection.from_json(json.dumps(data))


def test_study_requires_versioned_complete_metrics_and_typed_writer_input() -> None:
    """Missing coordinates and unknown schema versions cannot be inferred."""
    data = project_ground_study(_request(), _result()).to_dict()
    with pytest.raises(TypeError, match="GroundStudyProjection"):
        study_to_json(cast(GroundStudyProjection, data))
    with pytest.raises(ValueError, match="schema_version"):
        GroundStudyProjection.from_dict({**data, "schema_version": "future"})
    data["metrics"]["first_contact_position_m"] = [210, -3]
    with pytest.raises(ValueError, match="first_contact_position_m.*three"):
        GroundStudyProjection.from_dict(data)
    del data["metrics"]["first_contact_position_m"]
    with pytest.raises(ValueError, match="study metrics fields"):
        GroundStudyProjection.from_dict(data)


def _illustrative_profile() -> dict[str, Any]:
    profile = _profile(evidence_kind=GroundEvidenceKind.ENGINEERING_ESTIMATE)
    data: dict[str, Any] = profile.to_dict()
    return data


@pytest.mark.parametrize(
    ("name", "unit", "wrong"),
    [
        ("grass_height_m", "m", "mm"),
        ("turf_density_kg_m3", "kg/m^3", "g/cm^3"),
        ("moisture_fraction", "1", "%"),
    ],
)
def test_profile_wire_requires_explicit_si_units(
    name: str, unit: str, wrong: str
) -> None:
    """A changed or omitted unit invalidates a material parameter."""
    data = _illustrative_profile()
    parameter = next(p for p in data["parameters"] if p["parameter_id"] == name)
    assert parameter["unit_si"] == unit
    schema = Draft202012Validator(profile_json_schema())
    parameter["unit_si"] = wrong
    assert not schema.is_valid(data)
    with pytest.raises(ValueError, match="unit_si"):
        validate_profile_payload(data)
    del parameter["unit_si"]
    assert not schema.is_valid(data)
    with pytest.raises(ValueError, match="material parameter fields"):
        validate_profile_payload(data)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("display_name", "", "nonempty"),
        ("display_name", " rough", "whitespace"),
        ("display_name", "a\ud800b", "surrogate"),
        ("parameters", {}, "parameters.*array"),
        ("evidence", [None], "profile evidence.*object"),
    ],
)
def test_profile_metadata_rejects_invalid_text_and_shapes(
    field: str, value: object, error: str
) -> None:
    """Reject invalid profile metadata before assigning a canonical identity."""
    data = _illustrative_profile()
    data[field] = value
    with pytest.raises(ValueError, match=error):
        validate_profile_payload(data)


@pytest.mark.parametrize(
    ("record", "field", "value", "error"),
    [
        ("evidence", "source_sha256", "G" * 64, "lowercase hexadecimal"),
        ("evidence", "parameter_ids", [], "must not be empty"),
        ("parameters", "validity_upper_evidence_ids", [], "must not be empty"),
    ],
)
def test_evidence_needs_source_identity_and_parameter_coverage(
    record: str, field: str, value: object, error: str
) -> None:
    """Traceability requires both the source digest and a nonempty subset."""
    data = _illustrative_profile()
    data[record][0][field] = value
    with pytest.raises(ValueError, match=error):
        validate_profile_payload(data)


def test_material_domain_limits_before_canonical_rounding() -> None:
    """Pressure needs one quantum and all parameters need a known SI domain."""
    assert parameter_value("firmness_pa", 1e-11) == 1e-11
    with pytest.raises(ValueError, match="at least"):
        parameter_value("firmness_pa", math.nextafter(1e-11, 0.0))
    with pytest.raises(ValueError, match="safe range"):
        parameter_value("turf_density_kg_m3", float(2**53))
    with pytest.raises(ValueError, match="finite"):
        parameter_value("grass_height_m", -math.inf)
    with pytest.raises(ValueError, match="unknown ground parameter_id"):
        parameter_value("firmness_psi", 1.0)

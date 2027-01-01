"""Lossless capability edits and strict parsing of nested workflow values."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any

import pytest

from rate_of_closure.application.capability_workflow import (
    CapabilityWorkflowInputs,
    build_capability_workflow,
    capability_workflow_from_wire,
    capability_workflow_inputs,
    capability_workflow_json,
)
from rate_of_closure.application.capability_workflow_overlay import (
    overlay_capability_workflow_inputs,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_rename_and_reproject_preserve_uneditable_evidence() -> None:
    """Changing one club must update references without rebuilding its basis."""
    initial = build_capability_workflow(CapabilityWorkflowInputs())
    raw = json.loads(capability_workflow_json(initial))
    club = raw["profile"]["clubs"][0]
    club["matrix"][0][1] = club["matrix"][1][0] = 0.25
    club["parameters"][0]["bias"] = 0.5
    club["provenance"] = "synthetic-range"
    raw["request"]["minimum_success_fraction"] = 0.75
    source = capability_workflow_from_wire(raw)

    edits = replace(
        capability_workflow_inputs(source),
        club_id="  long-iron  ",
        profile_id="  practice  ",
        ball_speed_mps=55.0,
        launch_angle_deg=17.0,
        launch_direction_std_deg=0.75,
        target_lateral_m=-3.0,
        total_spin_rpm=4000.0,
        spin_axis_tilt_deg=-2.0,
    )
    result = overlay_capability_workflow_inputs(source, edits)
    projected = replace(edits, club_id="long-iron", profile_id="practice")
    assert capability_workflow_inputs(result) == projected
    assert result.request.club_ids == ("long-iron",)
    assert result.evaluator_config.spin_defaults[0].club_id == "long-iron"
    edited = result.profile.club("long-iron")
    assert edited.matrix == source.profile.club("driver").matrix
    assert edited.parameters[0].bias == 0.5
    assert edited.provenance == "synthetic-range"
    assert result.request.minimum_success_fraction == 0.75
    assert source.to_wire() == raw


@pytest.mark.parametrize(
    ("field", "edits"),
    [
        ("profile_id", CapabilityWorkflowInputs(profile_id="  ")),
        ("club_id", CapabilityWorkflowInputs(club_id="  ")),
    ],
)
def test_overlay_rejects_blank_identifiers(
    field: str, edits: CapabilityWorkflowInputs
) -> None:
    """Reject identifiers that would disappear when whitespace is stripped."""
    document = build_capability_workflow(CapabilityWorkflowInputs())
    with pytest.raises(ValueError, match=field):
        overlay_capability_workflow_inputs(document, edits)


def test_overlay_boundary_requires_typed_documents_and_controls() -> None:
    """Raw wire dictionaries must first pass through the workflow parser."""
    inputs = CapabilityWorkflowInputs()
    document = build_capability_workflow(inputs)
    wire: Any = document.to_wire()
    with pytest.raises(TypeError, match="CapabilityWorkflowDocument"):
        overlay_capability_workflow_inputs(wire, inputs)
    with pytest.raises(TypeError, match="CapabilityWorkflowInputs"):
        overlay_capability_workflow_inputs(document, wire)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("1,0,0", "matrix row must be an array"),
        ([1.0, math.nan, 0.0], "matrix entry must be a finite number"),
        ([1.0, -1e301, 0.0], "matrix entry magnitude"),
    ],
)
def test_wire_rejects_invalid_correlation_rows_before_model_parsing(
    row: object, message: str
) -> None:
    """A correlation row must be an array of bounded, finite JSON numbers."""
    document = build_capability_workflow(CapabilityWorkflowInputs())
    wire = json.loads(capability_workflow_json(document))
    wire["profile"]["clubs"][0]["matrix"][0] = row
    with pytest.raises(ValueError, match=message):
        capability_workflow_from_wire(wire)

"""Explorer workspace persistence and migration without a window or simulator."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from rate_of_closure.application.capability_workflow import (
    CapabilityWorkflowInputs,
    build_capability_workflow,
)
from rate_of_closure.application.workspace_document import (
    VersionedPayload,
    WorkspaceDocument,
    workspace_from_json,
    workspace_to_json,
)
from rate_of_closure.application.workspace_session import (
    CANONICAL_MODULE_IDS,
    ExplorerWorkspaceState,
    LegacyCapabilityMigrationRequired,
    LegacySimulationMigrationRequired,
    LegacyTorqueMigrationRequired,
    LegacyVariationMigrationRequired,
    SimulationWorkspaceState,
    TorqueWorkspaceState,
    VariationWorkspaceState,
    WorkspaceSessionMetadata,
    document_from_state,
    state_from_document,
)
from rate_of_closure.application.workspace_simulation_session import (
    migrate_legacy_simulation_fallback,
    simulation_workspace_from_payload,
    simulation_workspace_to_payload,
)
from rate_of_closure.application.workspace_variation_session import (
    VariationAnalysisExecution,
)
from rate_of_closure.club import get_club
from rate_of_closure.model import ImpactScenario
from rate_of_closure.view_workspace import ViewWorkspace
from shared.python.swing_sim.ball_setup import (
    DEFAULT_DRIVER_TEE_HEIGHT_M,
    BallSetup,
    BallSupportMode,
)
from shared.python.swing_sim.run_config import DoublePendulumRunConfig
from shared.python.swing_sim.solver import SpatialTarget, TargetRegion
from shared.python.swing_sim.variation import NoiseSpec, VariationPlan

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_METADATA = WorkspaceSessionMetadata(
    "range.1", "Practice", "2026-01-02T08:00:00Z", "2026-01-02T08:01:00Z", "1.0"
)
_UNITS = {"speed": "m/s", "rotation": "rpm", "length": "in", "distance": "yd"}


@pytest.fixture
def state() -> ExplorerWorkspaceState:
    """Use mixed display units and an off-centre target in canonical metres."""
    target = SpatialTarget.from_target_region(
        TargetRegion("green", distance_m=150.0, lateral_m=-4.0), surface_elevation_m=2.5
    )
    tee = BallSetup(BallSupportMode.TEE, DEFAULT_DRIVER_TEE_HEIGHT_M)
    plan = VariationPlan(
        mode="delivery",
        noise=(NoiseSpec("swing_sim.impact.delivery.face_angle_deg", scale=1.0),),
        n_runs=3,
        seed=41,
    )
    return ExplorerWorkspaceState(
        scenario=ImpactScenario(clubhead_speed_mph=105.0),
        club=get_club("Driver 10.5°"),
        units=_UNITS,
        simulation=SimulationWorkspaceState(tee, False, target),
        torque=TorqueWorkspaceState((), None, DoublePendulumRunConfig()),
        variation=VariationWorkspaceState(
            plan, VariationAnalysisExecution.BOTH, ("carry_m",)
        ),
        capability=build_capability_workflow(CapabilityWorkflowInputs()),
        module_order=CANONICAL_MODULE_IDS,
        visible_module_ids=("explorer", "simulation"),
        active_module_id="simulation",
        view_workspace=ViewWorkspace.default(),
    )


def test_display_units_do_not_rescale_persisted_geometry(
    state: ExplorerWorkspaceState,
) -> None:
    """Retain signed lateral distance, elevation, speed and display units."""
    units = dict(state.units)
    source = replace(state, units=units)
    units["distance"] = "m"
    encoded = workspace_to_json(document_from_state(source, _METADATA))
    restored = state_from_document(workspace_from_json(encoded))
    assert restored == state
    assert restored.units == _UNITS
    assert restored.scenario.clubhead_speed_mph == 105.0
    point = restored.simulation.spatial_target.point
    assert point.app_coordinates_m == (150.0, 2.5, -4.0)


@pytest.mark.parametrize(
    ("version", "required"),
    [
        (1, LegacySimulationMigrationRequired),
        (2, LegacyTorqueMigrationRequired),
        (3, LegacyVariationMigrationRequired),
        (4, LegacyCapabilityMigrationRequired),
    ],
)
def test_legacy_sessions_require_explicit_fallbacks_in_schema_order(
    state: ExplorerWorkspaceState, version: int, required: type[ValueError]
) -> None:
    """Rebuild each historical payload with exactly its original selections."""
    document = document_from_state(state, _METADATA)
    current = document.model_session
    data = current.to_json_dict()["data"]
    selections = (
        "simulation_setup",
        "torque_selection",
        "variation_study",
        "capability_request",
    )
    for field in selections[version - 1 :]:
        del data[field]
    legacy = replace(
        document, model_session=VersionedPayload(current.schema, version, data)
    )
    with pytest.raises(required):
        state_from_document(legacy)

    restored = state_from_document(
        legacy,
        legacy_simulation_fallback=state.simulation,
        legacy_torque_fallback=state.torque,
        legacy_variation_fallback=state.variation,
        legacy_capability_fallback=state.capability,
    )
    assert restored == state
    assert document_from_state(restored, _METADATA) == document


def test_driver_tee_is_an_explicit_override_when_migrating_to_an_iron(
    state: ExplorerWorkspaceState,
) -> None:
    """Preserve geometry while preventing an incorrect club-default claim."""
    iron = get_club("7-Iron")
    with pytest.raises(ValueError, match="club-default"):
        simulation_workspace_to_payload(state.simulation, iron)
    migrated = migrate_legacy_simulation_fallback(state.simulation, iron)
    assert migrated == replace(state.simulation, ball_setup_user_overridden=True)
    payload = simulation_workspace_to_payload(migrated, iron)
    assert simulation_workspace_from_payload(payload, iron) == migrated
    assert not state.simulation.ball_setup_user_overridden


def test_ground_support_cannot_vary_tee_height(state: ExplorerWorkspaceState) -> None:
    """Validate ball support against the study before applying a saved state."""
    plan = VariationPlan(
        mode="swing",
        noise=(NoiseSpec("swing_sim.ball_setup.tee_height_m", scale=0.002),),
        n_runs=2,
        seed=1,
    )
    study = replace(state.variation, plan=plan, plan_evidence=None)
    teed = replace(state, variation=study)
    ground = replace(state.simulation, ball_setup=BallSetup(BallSupportMode.GROUND))
    with pytest.raises(ValueError, match="tee-height variation"):
        replace(teed, club=get_club("7-Iron"), simulation=ground)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"units": {"speed": "mph"}}, "units"),
        ({"units": _UNITS | {"speed": "yd"}}, "units"),
        ({"module_order": CANONICAL_MODULE_IDS + ("plots",)}, "module_order"),
        ({"visible_module_ids": ("explorer", "explorer")}, "visible_module_ids"),
        ({"visible_module_ids": ("simulation",)}, "must be visible"),
        ({"active_module_id": "plots"}, "must be visible"),
    ],
)
def test_session_rejects_cross_quantity_units_and_unusable_layouts(
    state: ExplorerWorkspaceState, changes: dict[str, Any], message: str
) -> None:
    """Require a complete unit table and one visible active module."""
    with pytest.raises(ValueError, match=message):
        replace(state, **changes)


@pytest.mark.parametrize(
    "field",
    [
        "scenario",
        "club",
        "simulation",
        "torque",
        "variation",
        "capability",
        "view_workspace",
    ],
)
def test_session_rejects_unparsed_sections(
    state: ExplorerWorkspaceState, field: str
) -> None:
    """Each section must be a validated domain object."""
    missing: dict[str, Any] = {field: None}
    with pytest.raises(TypeError, match=field):
        replace(state, **missing)


@pytest.mark.parametrize(
    "field", ["ball_setup", "ball_setup_user_overridden", "spatial_target"]
)
def test_simulation_requires_complete_typed_values(
    state: ExplorerWorkspaceState, field: str
) -> None:
    """An absent selection cannot silently stand in for a club default."""
    missing: dict[str, Any] = {field: None}
    with pytest.raises(TypeError, match=field):
        replace(state.simulation, **missing)


def test_session_adapters_reject_crossed_record_types(
    state: ExplorerWorkspaceState,
) -> None:
    """Reject raw document data and a club name supplied in place of a club."""
    raw: Any = document_from_state(state, _METADATA).to_json_dict()
    with pytest.raises(TypeError, match="ExplorerWorkspaceState"):
        document_from_state(raw, _METADATA)
    with pytest.raises(TypeError, match="WorkspaceSessionMetadata"):
        document_from_state(state, raw["metadata"])
    with pytest.raises(TypeError, match="WorkspaceDocument"):
        state_from_document(raw)
    with pytest.raises(TypeError, match="fallback"):
        migrate_legacy_simulation_fallback(raw, state.club)
    with pytest.raises(TypeError, match="ClubSpec"):
        simulation_workspace_to_payload(
            state.simulation, raw["club_configuration"]["data"]["name"]
        )


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("model_session", "schema_version"), 6, "unsupported explorer"),
        (("club_configuration", "schema_version"), 2, "unsupported club"),
        (("layout", "view_workspace"), None, "compositor"),
        (("variation_plan",), None, "canonical variation plan"),
        (("model_session", "data", "scenario"), {}, "scenario has invalid fields"),
        (("model_session", "data", "units"), [], "units must be an object"),
    ],
)
def test_generic_documents_must_also_satisfy_the_explorer_contract(
    state: ExplorerWorkspaceState, path: tuple[str, ...], value: object, message: str
) -> None:
    """A well-formed envelope can still contain incompatible module state."""
    raw = document_from_state(state, _METADATA).to_json_dict()
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    document = WorkspaceDocument.from_json_dict(raw)
    with pytest.raises((ValueError, TypeError), match=message):
        state_from_document(document)


@pytest.mark.parametrize(
    ("section", "changes", "message"),
    [
        ("envelope", {"schema_version": 2}, "unsupported simulation setup"),
        ("selection", {"schema_version": 2}, "unsupported ball setup"),
        ("selection", {"setup": {}}, "ball_setup.setup has invalid fields"),
        ("provenance", {"club_name": "7-Iron"}, "club-default"),
        ("provenance", {"kind": "explicit_override"}, "cannot name a default club"),
        ("provenance", {"kind": "unavailable"}, "unknown ball setup provenance"),
    ],
)
def test_ball_setup_provenance_is_checked_against_the_loaded_club(
    state: ExplorerWorkspaceState, section: str, changes: dict[str, Any], message: str
) -> None:
    """A named club default and an explicit override have distinct wire forms."""
    payload = document_from_state(state, _METADATA).model_session.to_json_dict()
    envelope = payload["data"]["simulation_setup"]
    selection = envelope["data"]["ball_setup"]
    sections = {
        "envelope": envelope,
        "selection": selection,
        "provenance": selection["provenance"],
    }
    sections[section].update(changes)
    with pytest.raises((TypeError, ValueError), match=message):
        simulation_workspace_from_payload(envelope, state.club)

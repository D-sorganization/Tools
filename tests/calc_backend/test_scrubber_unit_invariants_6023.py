"""Unit and Design-by-Contract invariants for the scrubber calculator (#6023).

The scrubber request/response pair is the single contract behind the REST route,
the MCP tool and ``describe``, and it had three holes:

* ``acid_gas_removed_kg_hr`` accepted any key, while
  ``calculate_caustic_requirement`` looks species up in a fixed stoichiometry
  table and *ignores* anything it does not know. A feed of ``{"NOx": 5.0}``
  therefore returned HTTP 200 with ``naoh_pure_kg_hr == 0.0``: the neutralization
  demand was silently under-reported, which is a safety-relevant answer, not a
  missing convenience.
* A negative removal rate was only caught deep inside the engine, so the caller
  got an unstructured message instead of a contract violation.
* ``ScrubberResponse`` published ``cross_section_m2``, ``column_diameter_m`` and
  ``column_diameter_ft`` as three independent numbers. They describe one circle
  in two unit systems, so nothing could catch a unit-scale slip between them --
  the defect family of #5836 (``KG_TO_MG``) and #3181 (liquid-flux basis).

``"hcl"`` and ``"HCl"`` stay accepted: the engine normalizes case before its
lookup, so both keys really do reach the stoichiometry table.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("calc_backend", reason="calc_backend not installed")

from calc_backend.app import app  # noqa: E402
from calc_backend.contracts.scrubber import (  # noqa: E402
    METRES_PER_FOOT,
    ScrubberRequest,
    ScrubberResponse,
)
from calc_backend.mcp_server import _run_calculator  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)

_ENDPOINT = "/api/calc/scrubber"
_CALCULATOR_ID = "scrubber"
_BASE: dict[str, Any] = {
    "gas_flow_kg_hr": 5000.0,
    "gas_temperature_k": 350.0,
    "gas_pressure_pa": 101_325.0,
    "gas_molecular_weight": 28.0,
    "liquid_flow_kg_hr": 10_000.0,
    "packing_type": "Metal Pall Rings",
    "percent_of_flood": 70.0,
    "acid_gas_removed_kg_hr": {"HCl": 10.0, "SO2": 2.0},
    "caustic_concentration_pct": 10.0,
}

_RESPONSE_OUT: dict[str, Any] = {
    "gas_density_kg_m3": 1.0,
    "flooding_velocity_m_s": 2.0,
    "design_velocity_m_s": 1.4,
    "column_diameter_m": 1.0,
    "column_diameter_ft": 1.0 / METRES_PER_FOOT,
    "cross_section_m2": math.pi / 4.0,
    "caustic_requirement": {"naoh_pure_kg_hr": 12.6},
}


def _area_from_diameter(diameter_m: float) -> float:
    """Recompute the column cross-section independently from its diameter."""
    return math.pi / 4.0 * diameter_m**2


class TestScrubberAcidGasVocabulary:
    """Precondition: a removal rate must name a gas the stoichiometry knows."""

    def test_species_without_stoichiometry_is_rejected(self) -> None:
        payload = {**_BASE, "acid_gas_removed_kg_hr": {"NOx": 5.0}}
        with pytest.raises(ValidationError, match="NOx"):
            ScrubberRequest(**payload)

    def test_negative_removal_rate_is_rejected_at_the_contract(self) -> None:
        payload = {**_BASE, "acid_gas_removed_kg_hr": {"HCl": -5.0}}
        with pytest.raises(ValidationError, match="HCl"):
            ScrubberRequest(**payload)

    @pytest.mark.parametrize("key", ["HCl", "hcl", "HCL", "CO2", "co2"])
    def test_known_species_is_accepted_in_any_case(self, key: str) -> None:
        payload = {**_BASE, "acid_gas_removed_kg_hr": {key: 5.0}}
        assert ScrubberRequest(**payload).acid_gas_removed_kg_hr[key] == 5.0

    def test_zero_rate_is_accepted_and_adds_no_demand(self) -> None:
        payload = {**_BASE, "acid_gas_removed_kg_hr": {"HCl": 0.0}}
        assert ScrubberRequest(**payload).acid_gas_removed_kg_hr["HCl"] == 0.0

    def test_empty_map_is_accepted(self) -> None:
        assert ScrubberRequest(**{**_BASE, "acid_gas_removed_kg_hr": {}})

    def test_rest_reports_422_for_an_unknown_species(self) -> None:
        payload = {**_BASE, "acid_gas_removed_kg_hr": {"NOx": 5.0}}
        response = client.post(_ENDPOINT, json=payload)
        assert response.status_code == 422
        assert "NOx" in response.text

    def test_mcp_reports_failed_for_an_unknown_species(self) -> None:
        payload = {**_BASE, "acid_gas_removed_kg_hr": {"NOx": 5.0}}
        result = _run_calculator(_CALCULATOR_ID, payload)
        assert result["status"] == "FAILED", result
        assert "NOx" in json.dumps(result["errors"])


class TestScrubberResponseUnitConsistency:
    """Postconditions: one circle, two unit systems, one geometry."""

    def test_feet_and_metres_must_describe_the_same_diameter(self) -> None:
        hundredfold = {
            **_RESPONSE_OUT,
            "column_diameter_ft": _RESPONSE_OUT["column_diameter_m"]
            / METRES_PER_FOOT
            * 100.0,
        }
        with pytest.raises(ValidationError):
            ScrubberResponse(**hundredfold)

    def test_cross_section_must_match_the_diameter(self) -> None:
        with pytest.raises(ValidationError):
            ScrubberResponse(**{**_RESPONSE_OUT, "cross_section_m2": 5.0})

    def test_design_velocity_cannot_exceed_flooding(self) -> None:
        with pytest.raises(ValidationError):
            ScrubberResponse(**{**_RESPONSE_OUT, "design_velocity_m_s": 3.5})

    def test_negative_caustic_demand_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ScrubberResponse(
                **{
                    **_RESPONSE_OUT,
                    "caustic_requirement": {"naoh_pure_kg_hr": -12.6},
                }
            )

    @pytest.mark.parametrize(
        "field",
        [
            "gas_density_kg_m3",
            "flooding_velocity_m_s",
            "column_diameter_m",
            "cross_section_m2",
        ],
    )
    def test_non_positive_sizing_output_is_rejected(self, field: str) -> None:
        with pytest.raises(ValidationError):
            ScrubberResponse(**{**_RESPONSE_OUT, field: 0.0})

    def test_self_consistent_response_is_accepted(self) -> None:
        response = ScrubberResponse(**_RESPONSE_OUT)
        assert response.cross_section_m2 == pytest.approx(
            _area_from_diameter(response.column_diameter_m), rel=1e-12
        )


class TestScrubberFootDefinitionIsCanonical:
    """The contract's unit factor must agree with the shared constants module."""

    def test_metres_per_foot_matches_the_engine_constant(self) -> None:
        from shared.python.sidekick.process_calculators.constants import METERS_TO_FEET

        assert METRES_PER_FOOT == pytest.approx(1.0 / METERS_TO_FEET, rel=1e-5)
        assert 1.0 / METRES_PER_FOOT == pytest.approx(3.280839895, rel=1e-7)


class TestScrubberPostconditionIsWired:
    """A breached postcondition must reach the caller as 422, not a 500."""

    def test_endpoint_rejects_a_column_whose_area_disagrees_with_its_diameter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from calc_backend.routers import scrubber as scrubber_router

        def _inconsistent(**_kwargs: Any) -> Any:
            return scrubber_router._FluxSolution(
                flooding_velocity=2.0,
                column_result={
                    "design_velocity_m_s": 1.4,
                    "cross_section_m2": 5.0,
                    "diameter_m": 1.0,
                    "diameter_ft": 1.0 / METRES_PER_FOOT,
                },
                converged=True,
                residual=0.0,
                iterations=1,
                max_iterations=1,
                tolerance=1e-9,
            )

        monkeypatch.setattr(
            scrubber_router, "_solve_flux_flooding_diameter", _inconsistent
        )
        response = client.post(_ENDPOINT, json=_BASE)
        assert response.status_code == 422, response.text
        assert "cross_section_m2" in response.text


class TestScrubberNominalPathUnchanged:
    """Guards: the tightened contract must not reject a physical column."""

    def test_nominal_request_still_succeeds(self) -> None:
        response = client.post(_ENDPOINT, json=_BASE)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["column_diameter_m"] > 0.0
        assert body["design_velocity_m_s"] <= body["flooding_velocity_m_s"]
        assert body["cross_section_m2"] == pytest.approx(
            _area_from_diameter(body["column_diameter_m"]), rel=1e-6
        )
        assert body["column_diameter_ft"] == pytest.approx(
            body["column_diameter_m"] / METRES_PER_FOOT, rel=1e-5
        )
        assert body["caustic_requirement"]["naoh_pure_kg_hr"] > 0.0

    def test_mixed_case_feed_still_solves(self) -> None:
        """``hcl`` reaches the table because the engine lowercases its keys."""
        response = client.post(
            _ENDPOINT, json={**_BASE, "acid_gas_removed_kg_hr": {"hcl": 10.0}}
        )
        assert response.status_code == 200, response.text
        assert response.json()["caustic_requirement"]["naoh_pure_kg_hr"] > 0.0

    def test_mcp_nominal_run_still_succeeds(self) -> None:
        result = _run_calculator(_CALCULATOR_ID, _BASE)
        assert result["status"] == "SUCCEEDED", result
        assert result["outputs"]["column_diameter_m"] > 0.0

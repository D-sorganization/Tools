"""Scrubber fail-closed contract for degenerate sizing outputs (#6206).

Extreme finite inputs (``gas_temperature_k=1e-300``) drive the engine's
flooding velocity to zero, and the router publishes HTTP 200 with a
zero-diameter, zero-velocity column. A scrubber with positive gas and
liquid flows cannot have zero flooding velocity or diameter, so the
degenerate result must fail closed (422 / MCP FAILED) instead.
"""

from __future__ import annotations

import math

import pytest
from calc_backend.app import app
from calc_backend.contracts.scrubber import ScrubberResponse
from calc_backend.mcp_server import _run_calculator
from fastapi.testclient import TestClient
from pydantic import ValidationError

CALCULATOR_ID = "scrubber"
PATH = "/api/calc/scrubber"
BASE_INPUTS = {
    "gas_flow_kg_hr": 1000.0,
    "gas_temperature_k": 300.0,
    "gas_pressure_pa": 101325.0,
    "gas_molecular_weight": 29.0,
    "liquid_flow_kg_hr": 1000.0,
    "packing_type": "Metal Pall Rings",
    "percent_of_flood": 70.0,
    "acid_gas_removed_kg_hr": {"HCl": 10.0},
    "caustic_concentration_pct": 10.0,
}


def test_degenerate_zero_column_output_fails_closed() -> None:
    """Inputs that round flooding velocity/diameter to 0.0: 422/FAILED."""
    inputs = {**BASE_INPUTS, "gas_temperature_k": 1e-300}
    response = TestClient(app).post(PATH, json=inputs)
    assert response.status_code == 422, response.text
    result = _run_calculator(CALCULATOR_ID, inputs)
    assert result["status"] == "FAILED", result
    assert result["errors"], result


def test_nominal_inputs_still_succeed() -> None:
    """The positivity postcondition must not reject a physical column."""
    response = TestClient(app).post(PATH, json=BASE_INPUTS)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["flooding_velocity_m_s"] > 0
    assert data["column_diameter_m"] > 0
    assert data["cross_section_m2"] > 0


def test_response_contract_rejects_non_finite_values() -> None:
    """Scrubber response model must not permit inf/NaN values."""
    valid = {
        "gas_density_kg_m3": 1.2,
        "flooding_velocity_m_s": 1.0,
        "design_velocity_m_s": 0.7,
        "column_diameter_m": 1.0,
        "column_diameter_ft": 3.28,
        "cross_section_m2": 0.785,
        "caustic_requirement": {"naoh_pure_kg_hr": 12.6},
    }
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValidationError):
            ScrubberResponse(**{**valid, "column_diameter_m": bad})
        with pytest.raises(ValidationError):
            ScrubberResponse(
                **{**valid, "caustic_requirement": {"naoh_pure_kg_hr": bad}}
            )

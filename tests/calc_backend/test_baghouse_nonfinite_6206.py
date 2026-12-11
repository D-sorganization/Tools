"""Baghouse REST/MCP fail-closed contract for non-finite solver outputs (#6206)."""

from __future__ import annotations

import math

from calc_backend.app import app
from calc_backend.mcp_server import _run_calculator
from fastapi.testclient import TestClient

CALCULATOR_ID = "baghouse"
PATH = "/api/calc/baghouse"
OVERFLOW_INPUTS = {
    "gas_flow_kg_s": 1e308,
    "inlet_temp_k": 500.0,
    "pressure_pa": 101325.0,
    "composition": {"N2": 0.7, "CO2": 0.15, "H2O": 0.1, "CO": 0.05},
    "solid_carbon_in_kg_hr": 50.0,
    "ash_in_kg_hr": 20.0,
    "carbon_removal_efficiency": 0.99,
    "ash_removal_efficiency": 0.999,
    "heat_loss_w": 5000.0,
    "drum_volume_m3": 2.0,
    "solid_density_kg_m3": 500.0,
    "bag_area_ft2": 5000.0,
}


def _scalar_values(payload: dict) -> list[float]:
    values = [
        value
        for key, value in payload.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    for key in ("ash_stream_composition", "removal_efficiency"):
        values.extend(float(value) for value in payload.get(key, {}).values())
    return values


def test_normal_request_returns_finite_outputs() -> None:
    """A physical request still succeeds with finite scalar and nested values."""
    inputs = {**OVERFLOW_INPUTS, "gas_flow_kg_s": 5.0}
    response = TestClient(app).post(PATH, json=inputs)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert _scalar_values(payload)
    assert all(math.isfinite(value) for value in _scalar_values(payload)), payload


def test_overflowing_flow_fails_closed() -> None:
    """Finite inputs that overflow to inf are a 422, never a silent success."""
    response = TestClient(app).post(PATH, json=OVERFLOW_INPUTS)
    assert response.status_code == 422, response.text
    result = _run_calculator(CALCULATOR_ID, OVERFLOW_INPUTS)
    assert result["status"] == "FAILED", result
    assert result["errors"], result

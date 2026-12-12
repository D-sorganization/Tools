"""Baghouse drum fill-time contract for absent solids streams (#6206).

Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import math

from calc_backend.app import app
from calc_backend.mcp_server import _run_calculator
from fastapi.testclient import TestClient

CALCULATOR_ID = "baghouse"
PATH = "/api/calc/baghouse"
BASE_INPUTS: dict[str, object] = {
    "gas_flow_kg_s": 5.0,
    "inlet_temp_k": 400.0,
    "pressure_pa": 101325.0,
    "composition": {"N2": 0.7, "CO": 0.2, "H2": 0.1},
    "solid_carbon_in_kg_hr": 50.0,
    "ash_in_kg_hr": 10.0,
    "carbon_removal_efficiency": 0.99,
    "ash_removal_efficiency": 0.999,
    "heat_loss_w": 5000.0,
    "drum_volume_m3": 2.0,
    "solid_density_kg_m3": 500.0,
    "bag_area_ft2": 5000.0,
}


def _post(inputs: dict[str, object]):  # noqa: ANN202 - TestClient response
    return TestClient(app).post(PATH, json=inputs)


def test_ash_only_stream_publishes_null_carbon_fill_time() -> None:
    """Zero carbon feed: the drum never fills with carbon alone (null)."""
    response = _post({**BASE_INPUTS, "solid_carbon_in_kg_hr": 0.0})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["carbon_only_fill_time_hours"] is None
    assert math.isfinite(payload["ash_only_fill_time_hours"])
    assert math.isfinite(payload["drum_fill_time_hours"])


def test_carbon_only_stream_publishes_null_ash_fill_time() -> None:
    """Zero ash feed: ash-only fill time is null, carbon fill time finite."""
    response = _post({**BASE_INPUTS, "ash_in_kg_hr": 0.0})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ash_only_fill_time_hours"] is None
    assert math.isfinite(payload["carbon_only_fill_time_hours"])
    assert math.isfinite(payload["drum_fill_time_hours"])


def test_no_solids_stream_publishes_null_drum_fill_times() -> None:
    """No solids at all: total drum fill times are null, rates are zero."""
    response = _post({**BASE_INPUTS, "solid_carbon_in_kg_hr": 0.0, "ash_in_kg_hr": 0.0})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["drum_fill_time_hours"] is None
    assert payload["drum_fill_time_days"] is None
    assert payload["carbon_only_fill_time_hours"] is None
    assert payload["ash_only_fill_time_hours"] is None
    assert payload["total_solids_removed_rate_kg_hr"] == 0.0


def test_overflowing_fill_time_still_fails_closed() -> None:
    """A positive stream whose fill time overflows float range stays 422."""
    response = _post(
        {
            **BASE_INPUTS,
            "solid_density_kg_m3": 1e308,
            "drum_volume_m3": 1e308,
            "solid_carbon_in_kg_hr": 1e-300,
            "ash_in_kg_hr": 1e-300,
        }
    )
    assert response.status_code == 422, response.text


def test_zero_rate_with_finite_fill_time_raises_value_error() -> None:
    """Postcondition is an explicit ValueError, not an assert stripped by -O."""
    import pytest
    from calc_backend.routers.baghouse import _fill_time_or_none

    assert _fill_time_or_none(math.inf, 0.0) is None
    with pytest.raises(ValueError, match="zero removed rate"):
        _fill_time_or_none(12.0, 0.0)


def test_mcp_ash_only_stream_succeeds_with_null_carbon_fill_time() -> None:
    """The MCP projection follows the same fill-time contract."""
    result = _run_calculator(
        CALCULATOR_ID, {**BASE_INPUTS, "solid_carbon_in_kg_hr": 0.0}
    )
    assert result["status"] == "SUCCEEDED", result
    assert result["outputs"]["carbon_only_fill_time_hours"] is None
    assert math.isfinite(result["outputs"]["ash_only_fill_time_hours"])

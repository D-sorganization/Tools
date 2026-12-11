"""Flare fail-closed contract for non-physical outputs (#6312).

#6313 hardened the router against non-finite outputs, but extreme finite
inputs can still round a physical output to zero (``diameter_m: 0.0`` for
``temperature_k=1e308``) and return HTTP 200, and the plain ``BaseModel``
response contract still permits inf/NaN when constructed directly.
"""

from __future__ import annotations

import math

import pytest
from calc_backend.app import app
from calc_backend.contracts.flare import (
    FlareDesignOut,
    FlareResponse,
    RadiationZonesOut,
)
from calc_backend.mcp_server import _run_calculator
from fastapi.testclient import TestClient
from pydantic import ValidationError

CALCULATOR_ID = "flare"
PATH = "/api/calc/flare"
BASE_INPUTS = {
    "total_flow_kg_hr": 1000.0,
    "gas_composition": {"CH4": 100.0},
    "temperature_k": 300.0,
    "pressure_bar": 1.0,
}


@pytest.mark.parametrize(
    "overrides",
    [
        {"temperature_k": 1e308},
        {"pressure_bar": 1e308},
    ],
)
def test_zero_diameter_output_fails_closed(overrides: dict[str, float]) -> None:
    """Finite inputs rounding diameter to 0.0 are non-physical: 422/FAILED."""
    inputs = {**BASE_INPUTS, **overrides}
    response = TestClient(app).post(PATH, json=inputs)
    assert response.status_code == 422, response.text
    result = _run_calculator(CALCULATOR_ID, inputs)
    assert result["status"] == "FAILED", result
    assert result["errors"], result


def test_response_contract_rejects_non_finite_values() -> None:
    """Flare response models must not permit inf/NaN values."""
    design = {
        "height_m": 10.0,
        "diameter_m": 0.1,
        "exit_velocity_m_s": 100.0,
        "heat_release_kw": 1000.0,
        "radiation_intensity_kw_m2": 1.6,
    }
    zones = {
        "lethal_m": 1.0,
        "damage_m": 2.0,
        "safe_m": 3.0,
        "comfort_m": 4.0,
    }
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValidationError):
            FlareDesignOut(**{**design, "height_m": bad})
        with pytest.raises(ValidationError):
            RadiationZonesOut(**{**zones, "safe_m": bad})
        with pytest.raises(ValidationError):
            FlareResponse(
                design=FlareDesignOut(**design),
                radiation_zones=RadiationZonesOut(**zones),
                combustion_efficiency=bad,
            )

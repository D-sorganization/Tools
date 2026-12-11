"""Wave-2 adversarial DbC slice for thermal-profile (#6206).

The REST/MCP physical guards live in the router, but the shared contract
is the boundary every transport validates against: a direct contract
caller could still build a below-absolute-zero or unknown-profile
request. Separately, a finite profile can overflow in the derived
steady-state fields and was returned as successful ``inf`` outputs.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from shared.python.calc_backend.app import app
from shared.python.calc_backend.contracts.thermal_profile import (
    ThermalProfileDataPoint,
    ThermalProfileRequest,
    ThermalProfileResponse,
)

fastapi_testclient = pytest.importorskip("fastapi.testclient")

_BASE: dict[str, Any] = {
    "thermal_mass_j_per_k": 1000.0,
    "heat_loss_coeff_w_per_k": 10.0,
    "power_w": 500.0,
    "t_start_s": 0.0,
    "t_end_s": 100.0,
    "num_points": 11,
}

_OVERFLOW_PAYLOAD: dict[str, Any] = {
    "thermal_mass_j_per_k": 1e308,
    "heat_loss_coeff_w_per_k": 1e-10,
    "power_w": 1e308,
    "t_start_s": 0.0,
    "t_end_s": 10.0,
    "num_points": 11,
}


@pytest.fixture(scope="module")
def client() -> Any:
    return fastapi_testclient.TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("initial_temp_c", -300.0),
        ("ambient_temp_c", -273.16),
        ("initial_temp_c", float("nan")),
        ("ambient_temp_c", float("inf")),
        ("power_w", float("nan")),
        ("ramp_rate_w_per_s", float("-inf")),
    ],
)
def test_contract_rejects_non_finite_and_degenerate_temperatures(
    field: str, value: float
) -> None:
    with pytest.raises(ValidationError):
        ThermalProfileRequest(**{**_BASE, field: value})


@pytest.mark.parametrize("profile", ["bogus", "lienar_ramp", ""])
def test_contract_rejects_unknown_power_profile(profile: str) -> None:
    with pytest.raises(ValidationError):
        ThermalProfileRequest(**{**_BASE, "power_profile": profile})


def test_contract_allows_absolute_zero_boundary() -> None:
    request = ThermalProfileRequest(
        **{**_BASE, "initial_temp_c": -273.15, "ambient_temp_c": -273.15}
    )
    assert request.initial_temp_c == pytest.approx(-273.15)


def test_response_rejects_non_finite_steady_state() -> None:
    point = ThermalProfileDataPoint(
        time_s=0.0, temperature_c=25.0, power_w=0.0, heat_loss_w=0.0
    )
    with pytest.raises(ValidationError):
        ThermalProfileResponse(
            data=[point],
            final_temp_c=25.0,
            max_temp_c=25.0,
            min_temp_c=25.0,
            temp_change_c=0.0,
            steady_state_temp_c=math.inf,
            time_constant_s=math.inf,
        )


def test_rest_steady_state_overflow_fails_closed(client: Any) -> None:
    response = client.post("/api/calc/thermal-profile", json=_OVERFLOW_PAYLOAD)
    assert response.status_code == 422
    assert "finite" in response.json()["detail"]

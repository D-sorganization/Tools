"""Thermo batch fail-closed contract for degenerate outputs (#6206).

Extreme but finite inputs underflow the heat-exchanger area/duty to 0.0
while the router still publishes HTTP 200, and a syngas-water total
pressure below the saturation pressure at the gas temperature clamps the
water mole fraction to 1.0 (pure steam, not a syngas mixture). Positive
physical inputs cannot produce a zero-duty exchanger, a zero-area
exchanger, or a pure-steam syngas, so both must fail closed (422/MCP
FAILED) instead.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from calc_backend.app import app
from calc_backend.contracts.syngas_water import SyngasWaterResponse
from calc_backend.mcp_server import _run_calculator
from fastapi.testclient import TestClient
from pydantic import ValidationError

HX_PATH = "/api/calc/heat-exchanger-lmtd"
HX_BASE = {
    "arrangement": "COUNTER_CURRENT",
    "hot_mass_flow": {"value": 2.0, "unit": "kg/s"},
    "hot_cp": {"value": 4.18, "unit": "kJ/(kg*K)"},
    "t_hot_in": {"value": 100.0, "unit": "degC"},
    "t_hot_out": {"value": 60.0, "unit": "degC"},
    "t_cold_in": {"value": 20.0, "unit": "degC"},
    "t_cold_out": {"value": 80.0, "unit": "degC"},
    "overall_u": {"value": 1000.0, "unit": "W/(m2*K)"},
    "correction_factor_f": 1.0,
}
SYNGAS_PATH = "/api/calc/syngas-water"
SYNGAS_BASE = {"temperature_c": 60.0, "pressure_bar": 20.0}


def _hx(**overrides: object) -> dict[str, object]:
    return {**HX_BASE, **overrides}


def test_hx_area_underflow_to_zero_fails_closed() -> None:
    """Positive duty with a zero required area cannot be published."""
    inputs = _hx(
        hot_mass_flow={"value": 1e-300, "unit": "kg/s"},
        hot_cp={"value": 1.0, "unit": "J/(kg*K)"},
        overall_u={"value": 1e308, "unit": "W/(m2*K)"},
    )
    response = TestClient(app).post(HX_PATH, json=inputs)
    assert response.status_code == 422, response.text
    result = _run_calculator("heat-exchanger-lmtd", inputs)
    assert result["status"] == "FAILED", result
    assert result["errors"], result


def test_hx_duty_underflow_to_zero_fails_closed() -> None:
    """Positive flow/cp/temperature drop cannot underflow to zero duty."""
    inputs = _hx(
        hot_mass_flow={"value": 1e-308, "unit": "kg/s"},
        hot_cp={"value": 1e-308, "unit": "J/(kg*K)"},
    )
    response = TestClient(app).post(HX_PATH, json=inputs)
    assert response.status_code == 422, response.text
    result = _run_calculator("heat-exchanger-lmtd", inputs)
    assert result["status"] == "FAILED", result


def test_hx_nominal_inputs_still_succeed() -> None:
    response = TestClient(app).post(HX_PATH, json=HX_BASE)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["heat_duty"]["value"] > 0
    assert body["required_area"]["value"] > 0


@pytest.mark.parametrize(
    ("temperature_c", "pressure_bar"),
    [(25.0, 1e-300), (200.0, 1.0)],
    ids=["near_zero_pressure", "one_bar_at_200c"],
)
def test_syngas_pressure_below_saturation_fails_closed(
    temperature_c: float, pressure_bar: float
) -> None:
    """Total pressure below Psat(T) clamps mole fraction to pure steam."""
    inputs = {
        **SYNGAS_BASE,
        "temperature_c": temperature_c,
        "pressure_bar": pressure_bar,
    }
    response = TestClient(app).post(SYNGAS_PATH, json=inputs)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "PRESSURE_BELOW_SATURATION"
    assert detail["field"] == "pressure_bar"
    result = _run_calculator("syngas-water", inputs)
    assert result["status"] == "FAILED", result
    assert result["errors"], result


def test_syngas_nominal_inputs_still_succeed() -> None:
    response = TestClient(app).post(SYNGAS_PATH, json=SYNGAS_BASE)
    assert response.status_code == 200, response.text
    body = response.json()
    assert 0 < body["water_content"]["mole_fraction_water"] < 1.0


def test_syngas_response_contract_rejects_non_finite_values() -> None:
    """Syngas response (including nested outputs) rejects inf/NaN."""
    valid: dict[str, Any] = {
        "water_content": {
            "mole_fraction_water": 0.1,
            "water_content_mg_per_nm3": 1.0,
            "water_content_ppmv": 1.0,
            "water_content_g_per_m3": 1.0,
            "water_content_lb_per_mmscf": 1.0,
            "vapor_pressure_bar": 0.1,
            "dew_point_c": 10.0,
        },
        "risk_assessment": {
            "temperature_margin_c": 5.0,
            "condensation_risk": "Low",
            "recommended_temperature_c": 25.0,
        },
    }
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValidationError):
            SyngasWaterResponse(
                **{
                    **valid,
                    "water_content": {
                        **valid["water_content"],
                        "dew_point_c": bad,
                    },
                }
            )
        with pytest.raises(ValidationError):
            SyngasWaterResponse(
                **{
                    **valid,
                    "risk_assessment": {
                        **valid["risk_assessment"],
                        "temperature_margin_c": bad,
                    },
                }
            )

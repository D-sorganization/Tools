"""Heat exchanger LMTD REST/MCP contract (Tools #6019 Band 1, TC-B1-005)."""

from __future__ import annotations

import math

import pytest
from calc_backend.app import app
from calc_backend.mcp_server import _run_calculator
from calc_backend.registry.store import describe_calculator
from fastapi.testclient import TestClient

CALCULATOR_ID = "heat-exchanger-lmtd"
PATH = "/api/calc/heat-exchanger-lmtd"

# TC-B1-005: approaches 20 K / 40 K, LMTD = 20/ln(2), Q = 2*4180*40 W.
GOLDEN = {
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


def test_golden_counter_current_matches_spec_fixture() -> None:
    response = TestClient(app).post(PATH, json=GOLDEN)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["heat_duty"] == {"value": pytest.approx(334400.0), "unit": "W"}
    assert body["delta_t_1"] == {"value": 20.0, "unit": "K"}
    assert body["delta_t_2"] == {"value": 40.0, "unit": "K"}
    assert body["lmtd"]["value"] == pytest.approx(20.0 / math.log(2.0), rel=1e-12)
    assert body["required_area"]["value"] == pytest.approx(
        334400.0 / (1000.0 * 20.0 / math.log(2.0)), rel=1e-12
    )
    result = _run_calculator(CALCULATOR_ID, GOLDEN)
    assert result["status"] == "SUCCEEDED", result
    assert result["outputs"] == body


def test_equal_approaches_use_lhopital_limit() -> None:
    inputs = {
        **GOLDEN,
        "t_hot_in": {"value": 90.0, "unit": "degC"},
        "t_hot_out": {"value": 50.0, "unit": "degC"},
        "t_cold_out": {"value": 60.0, "unit": "degC"},
    }
    body = TestClient(app).post(PATH, json=inputs).json()
    assert body["lmtd"]["value"] == pytest.approx(30.0, rel=1e-12)
    assert body["required_area"]["value"] == pytest.approx(
        334400.0 / (1000.0 * 30.0), rel=1e-12
    )


def test_co_current_approaches_and_unit_conversions() -> None:
    inputs = {
        **GOLDEN,
        "arrangement": "CO_CURRENT",
        # Same physics in alternate units: 7200 kg/h, 4180 J/(kg*K),
        # 373.15/333.15/293.15/353.15 K, 1000 W/(m2*K).
        "hot_mass_flow": {"value": 7200.0, "unit": "kg/h"},
        "hot_cp": {"value": 4180.0, "unit": "J/(kg*K)"},
        "t_hot_in": {"value": 373.15, "unit": "K"},
        "t_hot_out": {"value": 333.15, "unit": "K"},
        "t_cold_in": {"value": 293.15, "unit": "K"},
        "t_cold_out": {"value": 323.15, "unit": "K"},
    }
    response = TestClient(app).post(PATH, json=inputs)
    assert response.status_code == 200, response.text
    body = response.json()
    # Co-current approaches: 80 K (373.15-293.15) and 10 K (333.15-323.15).
    assert body["delta_t_1"]["value"] == pytest.approx(80.0)
    assert body["delta_t_2"]["value"] == pytest.approx(10.0)
    assert body["lmtd"]["value"] == pytest.approx(
        (10.0 - 80.0) / math.log(10.0 / 80.0), rel=1e-12
    )
    assert body["heat_duty"]["value"] == pytest.approx(334400.0)


def test_temperature_crossover_rejected_by_both_projections() -> None:
    inputs = {
        **GOLDEN,
        "t_cold_out": {"value": 105.0, "unit": "degC"},
    }
    response = TestClient(app).post(PATH, json=inputs)
    assert response.status_code == 422, response.text
    assert "crossover" in response.text.lower()
    result = _run_calculator(CALCULATOR_ID, inputs)
    assert result["status"] == "FAILED"
    assert "crossover" in str(result["errors"]).lower()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["hot_mass_flow"].update(unit="m3/s"),
        lambda d: d["hot_cp"].update(unit="cSt"),
        lambda d: d["overall_u"].update(unit="psi"),
        lambda d: d["hot_mass_flow"].update(value="NaN"),
        lambda d: d["hot_mass_flow"].update(value="Infinity"),
        lambda d: d["hot_mass_flow"].update(value=-1.0),
        lambda d: d.update(correction_factor_f=0.0),
        lambda d: d.update(correction_factor_f=1.5),
        lambda d: d.update(arrangement="CROSS_FLOW"),
        lambda d: d.update(unexpected=1),
    ],
)
def test_invalid_inputs_rejected_by_both_projections(mutate) -> None:
    import copy

    inputs = copy.deepcopy(GOLDEN)
    mutate(inputs)
    assert TestClient(app).post(PATH, json=inputs).status_code == 422
    result = _run_calculator(CALCULATOR_ID, inputs)
    assert result["status"] == "FAILED"
    assert result["errors"]


def test_base_quantity_cannot_be_instantiated() -> None:
    from calc_backend.contracts.heat_exchanger_lmtd import _Quantity

    assert _Quantity.__abstractmethods__ == frozenset({"to_si"})
    with pytest.raises(TypeError):
        _Quantity(value=1.0, unit="kg/s")  # type: ignore[abstract]


def test_discovery_describes_quantity_contract() -> None:
    description = describe_calculator(CALCULATOR_ID)
    assert description["worked_example"]["request"] == GOLDEN
    assert description["http_path"] == PATH
    assert (
        f"POST {PATH}"
        in TestClient(app).get("/api/calc/endpoints").json()["calculators"]
    )

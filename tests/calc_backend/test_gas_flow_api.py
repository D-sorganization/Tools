"""REST/MCP acceptance for the gas-flow calculator (epic #6019)."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("calc_backend")

from calc_backend.app import app
from calc_backend.registry.store import describe_calculator
from fastapi.testclient import TestClient

from shared.python.calc_backend import mcp_server
from shared.python.sidekick.utils.unit_constants import (
    SCFM_TO_CU_METER_PER_HOUR_AT_60F,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]

_ENDPOINT = "/api/calc/gas-flow"
_CALC_ID = "gas-flow"
_SCFM_60F_KELVIN = 288.706
_ATMOSPHERE_PA = 101325.0
_CLIENT = TestClient(app)
_BASE: dict[str, object] = {
    "value": 100.0,
    "from_unit": "scfm",
    "to_unit": "nm3_per_hour",
    "temperature_k": _SCFM_60F_KELVIN,
    "pressure_pa": _ATMOSPHERE_PA,
}


def _flow(**overrides: object) -> dict[str, object]:
    return {**_BASE, **overrides}


def _result(payload: dict[str, object]) -> float:
    response = _CLIENT.post(_ENDPOINT, json=payload)
    assert response.status_code == 200, response.text
    return response.json()["result"]


def test_rest_scfm_to_acfm_expands_at_actual_conditions() -> None:
    """ACFM = SCFM * (T_actual / T_standard) at constant pressure."""
    result = _result(_flow(to_unit="acfm", temperature_k=300.0))
    assert result == pytest.approx(100.0 * 300.0 / _SCFM_60F_KELVIN, rel=1e-12)


def test_rest_nm3_round_trip_is_identity() -> None:
    """SCFM -> Nm3/hr -> SCFM must return the original flow."""
    nm3 = _result(_flow(value=250.0))
    # 250 SCFM is ~402 Nm3/hr: more Nm3 per SCFM because 0 C is colder.
    expected = 250.0 * SCFM_TO_CU_METER_PER_HOUR_AT_60F * 273.15 / _SCFM_60F_KELVIN
    assert nm3 == pytest.approx(expected)
    backward = _result(_flow(value=nm3, from_unit="nm3_per_hour", to_unit="scfm"))
    assert backward == pytest.approx(250.0, rel=1e-12)


def test_rest_same_unit_is_identity() -> None:
    json_body = _flow(value=42.5, from_unit="acfm", to_unit="acfm")
    response = _CLIENT.post(_ENDPOINT, json=json_body)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["result"] == pytest.approx(42.5)
    assert (payload["from_unit"], payload["to_unit"]) == ("acfm", "acfm")


def test_rest_fails_closed() -> None:
    cases: list[dict[str, object]] = [
        {"json": _flow(from_unit="bogus")},
        {"json": _flow(standard="BOGUS_CONDITION")},
        {"json": _flow(temperature_k=0.0)},
        {"json": _flow(pressure_pa=-1.0)},
        {"json": _flow(to_unit="acfm", pressure_pa=1000.0, value=1e308)},
        {
            "content": (
                '{"value": NaN, "from_unit": "scfm", "to_unit": "acfm", '
                '"temperature_k": 300.0, "pressure_pa": 101325.0}'
            ),
            "headers": {"content-type": "application/json"},
        },
    ]
    for case in cases:
        assert _CLIENT.post(_ENDPOINT, **case).status_code == 422, case


def test_mcp_projection_runs_and_rejects() -> None:
    mcp_server._ensure_registry()
    described = describe_calculator(_CALC_ID)
    assert described["http_path"] == _ENDPOINT
    assert described["contract_version"]
    request = dict(described["worked_example"]["request"])
    assert mcp_server._run_calculator(_CALC_ID, request)["status"] == "SUCCEEDED"
    failure = mcp_server._run_calculator(_CALC_ID, _flow(value=1.0, to_unit="bogus"))
    assert failure["status"] == "FAILED"
    assert failure["errors"][0]["field"] == "to_unit"

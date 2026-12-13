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


def _post(payload: dict[str, object]) -> object:
    return TestClient(app).post(_ENDPOINT, json=payload)


def test_rest_scfm_to_acfm_expands_at_actual_conditions() -> None:
    """ACFM = SCFM * (T_actual / T_standard) at constant pressure."""
    response = _post(
        {
            "value": 100.0,
            "from_unit": "scfm",
            "to_unit": "acfm",
            "temperature_k": 300.0,
            "pressure_pa": _ATMOSPHERE_PA,
        }
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["result"] == pytest.approx(
        100.0 * 300.0 / _SCFM_60F_KELVIN, rel=1e-12
    )
    assert payload["from_unit"] == "scfm"
    assert payload["to_unit"] == "acfm"


def test_rest_nm3_round_trip_is_identity() -> None:
    """SCFM -> Nm3/hr -> SCFM must return the original flow."""
    client = TestClient(app)
    forward = client.post(
        _ENDPOINT,
        json={
            "value": 250.0,
            "from_unit": "scfm",
            "to_unit": "nm3_per_hour",
            "temperature_k": _SCFM_60F_KELVIN,
            "pressure_pa": _ATMOSPHERE_PA,
        },
    )
    assert forward.status_code == 200, forward.text
    nm3 = forward.json()["result"]
    # 250 SCFM is ~402 Nm3/hr: more Nm3 per SCFM because 0 C is colder.
    assert nm3 == pytest.approx(
        250.0 * SCFM_TO_CU_METER_PER_HOUR_AT_60F * 273.15 / _SCFM_60F_KELVIN
    )

    backward = client.post(
        _ENDPOINT,
        json={
            "value": nm3,
            "from_unit": "nm3_per_hour",
            "to_unit": "scfm",
            "temperature_k": _SCFM_60F_KELVIN,
            "pressure_pa": _ATMOSPHERE_PA,
        },
    )
    assert backward.status_code == 200, backward.text
    assert backward.json()["result"] == pytest.approx(250.0, rel=1e-12)


def test_rest_same_unit_is_identity() -> None:
    response = _post(
        {
            "value": 42.5,
            "from_unit": "acfm",
            "to_unit": "acfm",
            "temperature_k": 350.0,
            "pressure_pa": 90_000.0,
        }
    )
    assert response.status_code == 200, response.text
    assert response.json()["result"] == pytest.approx(42.5)


def test_rest_fails_closed() -> None:
    client = TestClient(app)
    base: dict[str, object] = {
        "value": 100.0,
        "from_unit": "scfm",
        "to_unit": "nm3_per_hour",
        "temperature_k": 300.0,
        "pressure_pa": _ATMOSPHERE_PA,
    }
    cases: list[dict[str, object]] = [
        {"json": {**base, "from_unit": "bogus"}},
        {"json": {**base, "standard": "BOGUS_CONDITION"}},
        {"json": {**base, "temperature_k": 0.0}},
        {"json": {**base, "pressure_pa": -1.0}},
        {
            "json": {
                **base,
                "to_unit": "acfm",
                "pressure_pa": 1000.0,
                "value": 1e308,
            }
        },
        {
            "content": (
                '{"value": NaN, "from_unit": "scfm", "to_unit": "acfm", '
                '"temperature_k": 300.0, "pressure_pa": 101325.0}'
            ),
            "headers": {"content-type": "application/json"},
        },
    ]
    for case in cases:
        assert client.post(_ENDPOINT, **case).status_code == 422, case


def test_mcp_projection_runs_and_rejects() -> None:
    mcp_server._ensure_registry()
    described = describe_calculator(_CALC_ID)
    assert described["http_path"] == _ENDPOINT
    assert described["contract_version"]
    result = mcp_server._run_calculator(
        _CALC_ID, dict(described["worked_example"]["request"])
    )
    assert result["status"] == "SUCCEEDED", result
    failure = mcp_server._run_calculator(
        _CALC_ID,
        {
            "value": 1.0,
            "from_unit": "scfm",
            "to_unit": "bogus",
            "temperature_k": 300.0,
            "pressure_pa": _ATMOSPHERE_PA,
        },
    )
    assert failure["status"] == "FAILED"
    assert failure["errors"][0]["field"] == "to_unit"

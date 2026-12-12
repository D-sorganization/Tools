"""REST/MCP acceptance for the temperature-conversion calculator (epic #6019)."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("calc_backend")

from calc_backend.app import app
from calc_backend.registry.store import describe_calculator
from fastapi.testclient import TestClient

from shared.python.calc_backend import mcp_server

pytestmark = [pytest.mark.unit, pytest.mark.contract]

_ENDPOINT = "/api/calc/temperature-conversion"
_CALC_ID = "temperature-conversion"


@pytest.mark.parametrize(
    ("value", "from_unit", "to_unit", "expected"),
    [(0.0, "C", "K", 273.15), (32.0, "F", "C", 0.0), (491.67, "R", "K", 273.15)],
)
def test_rest_conversion_tags_output_unit(
    value: float, from_unit: str, to_unit: str, expected: float
) -> None:
    response = TestClient(app).post(
        _ENDPOINT, json={"value": value, "from_unit": from_unit, "to_unit": to_unit}
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["result"] == pytest.approx(expected, abs=1e-9)
    assert payload["unit"] == to_unit


def test_rest_fails_closed() -> None:
    client = TestClient(app)
    cases: list[dict[str, object]] = [
        {"json": {"value": 1.0, "from_unit": "X", "to_unit": "K"}},
        {
            "content": '{"value": Infinity, "from_unit": "C", "to_unit": "K"}',
            "headers": {"content-type": "application/json"},
        },
        {"json": {"value": 1e308, "from_unit": "C", "to_unit": "F"}},
    ]
    for case in cases:
        assert client.post(_ENDPOINT, **case).status_code == 422


def test_mcp_projection_runs_and_rejects() -> None:
    mcp_server._ensure_registry()
    described = describe_calculator(_CALC_ID)
    result = mcp_server._run_calculator(
        _CALC_ID, dict(described["worked_example"]["request"])
    )
    assert result["status"] == "SUCCEEDED", result
    failure = mcp_server._run_calculator(
        _CALC_ID, {"value": 1.0, "from_unit": "C", "to_unit": "bogus"}
    )
    assert failure["status"] == "FAILED"
    assert failure["errors"][0]["field"] == "to_unit"


def test_convert_units_temperature_category() -> None:
    pytest.importorskip("mcp.server.fastmcp")
    returned = asyncio.run(
        mcp_server._build_fastmcp().call_tool(
            "convert_units",
            {
                "value": 0.0,
                "from_unit": "C",
                "to_unit": "K",
                "category": "temperature",
            },
        )
    )
    structured = returned[1] if isinstance(returned, tuple) else returned
    assert structured["status"] == "SUCCEEDED", structured
    assert structured["outputs"]["result"] == pytest.approx(273.15)

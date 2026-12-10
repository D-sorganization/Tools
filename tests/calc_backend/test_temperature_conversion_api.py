"""REST/MCP acceptance for the temperature-conversion calculator (epic #6019)."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("calc_backend")

from calc_backend.app import app
from calc_backend.registry.store import CALCULATOR_REGISTRY, describe_calculator
from fastapi.testclient import TestClient

from shared.python.calc_backend import mcp_server

pytestmark = [pytest.mark.unit, pytest.mark.contract]

_ENDPOINT = "/api/calc/temperature-conversion"
_CALC_ID = "temperature-conversion"


@pytest.fixture(scope="module")
def client() -> TestClient:
    """HTTP client bound to the shared calculation backend app."""
    return TestClient(app)


class TestRestProjection:
    """The REST projection converts between every supported temperature unit."""

    @pytest.mark.parametrize(
        ("value", "from_unit", "to_unit", "expected"),
        [
            (0.0, "C", "K", 273.15),
            (273.15, "K", "C", 0.0),
            (32.0, "F", "C", 0.0),
            (491.67, "R", "K", 273.15),
            (25.0, "C", "C", 25.0),
        ],
    )
    def test_conversions(
        self,
        client: TestClient,
        value: float,
        from_unit: str,
        to_unit: str,
        expected: float,
    ) -> None:
        response = client.post(
            _ENDPOINT,
            json={"value": value, "from_unit": from_unit, "to_unit": to_unit},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["result"] == pytest.approx(expected, abs=1e-9)
        assert payload["from_unit"] == from_unit
        assert payload["to_unit"] == to_unit

    def test_unknown_unit_is_rejected(self, client: TestClient) -> None:
        response = client.post(
            _ENDPOINT, json={"value": 1.0, "from_unit": "X", "to_unit": "K"}
        )
        assert response.status_code == 422

    def test_non_finite_value_is_rejected(self, client: TestClient) -> None:
        # httpx refuses to serialize inf, but Python's json.loads still parses
        # the non-standard Infinity literal, so the contract sees the value.
        response = client.post(
            _ENDPOINT,
            content='{"value": Infinity, "from_unit": "C", "to_unit": "K"}',
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422

    def test_overflowing_conversion_fails_closed(self, client: TestClient) -> None:
        response = client.post(
            _ENDPOINT, json={"value": 1e308, "from_unit": "C", "to_unit": "F"}
        )
        assert response.status_code == 422


class TestRegistryAndMcpProjection:
    """One registry entry feeds the describe and run MCP projections."""

    def test_registered_and_described(self) -> None:
        mcp_server._ensure_registry()
        assert _CALC_ID in CALCULATOR_REGISTRY
        payload = describe_calculator(_CALC_ID)
        assert payload["http_path"] == _ENDPOINT
        assert payload["contract_version"] == "fleet-agent-api/v1"
        names = {field["name"] for field in payload["request_fields"]}
        assert {"value", "from_unit", "to_unit"} <= names
        example = payload["worked_example"]["request"]
        assert example["from_unit"] != example["to_unit"]

    def test_worked_example_runs_through_mcp(self) -> None:
        mcp_server._ensure_registry()
        example = describe_calculator(_CALC_ID)["worked_example"]["request"]
        result = mcp_server._run_calculator(_CALC_ID, dict(example))
        assert result["status"] == "SUCCEEDED", result
        assert result["provenance"]["calculator_id"] == _CALC_ID

    def test_invalid_input_returns_structured_failure(self) -> None:
        mcp_server._ensure_registry()
        result = mcp_server._run_calculator(
            _CALC_ID, {"value": 1.0, "from_unit": "C", "to_unit": "bogus"}
        )
        assert result["status"] == "FAILED"
        assert result["errors"][0]["field"] == "to_unit"

    def test_convert_units_temperature_category(self) -> None:
        pytest.importorskip("mcp.server.fastmcp")
        server = mcp_server._build_fastmcp()
        returned = asyncio.run(
            server.call_tool(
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

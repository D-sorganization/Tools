"""Magnus out-of-range requests must fail as HTTP 422, never HTTP 500 (#6337).

``magnus_pressure_pa`` is only valid from 0 C to 100 C.  The request schema
accepts -50 C to 400 C, so an explicit ``method="magnus"`` outside that
window used to raise an uncaught ``ValueError`` and surface as a 500.  The
router now validates the method window at the boundary and maps engine
domain errors to a typed 422.
"""

from __future__ import annotations

from typing import Any

import pytest

from shared.python.calc_backend.app import app

fastapi_testclient = pytest.importorskip("fastapi.testclient")

_BASE: dict[str, Any] = {
    "temperature_c": 60.0,
    "pressure_bar": 20.0,
    "composition_key": "typical_syngas",
    "method": "magnus",
}


@pytest.fixture(scope="module")
def client() -> Any:
    return fastapi_testclient.TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("temperature_c", [150.0, -10.0])
def test_magnus_outside_validity_window_is_422(
    client: Any, temperature_c: float
) -> None:
    response = client.post(
        "/api/calc/syngas-water", json={**_BASE, "temperature_c": temperature_c}
    )
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "METHOD_OUT_OF_RANGE"
    assert detail["field"] == "temperature_c"
    assert "magnus" in detail["message"]
    assert f"{temperature_c:g}" in detail["message"]


@pytest.mark.parametrize("temperature_c", [0.0, 100.0])
def test_magnus_window_endpoints_still_succeed(
    client: Any, temperature_c: float
) -> None:
    response = client.post(
        "/api/calc/syngas-water", json={**_BASE, "temperature_c": temperature_c}
    )
    assert response.status_code == 200, response.text


def test_engine_domain_error_is_mapped_to_422(client: Any) -> None:
    """An engine range error must not escape as an unhandled 500."""
    response = client.post(
        "/api/calc/syngas-water",
        json={**_BASE, "method": "iapws", "temperature_c": 380.0},
    )
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "CALCULATION_DOMAIN_ERROR"
    assert "IAPWS" in detail["message"]


def test_mcp_reports_magnus_range_failure() -> None:
    from shared.python.calc_backend.mcp_server import _run_calculator

    result = _run_calculator("syngas-water", {**_BASE, "temperature_c": 150.0})
    assert result["status"] == "FAILED"
    assert "temperature_c" in result["errors"][0]["problem"]

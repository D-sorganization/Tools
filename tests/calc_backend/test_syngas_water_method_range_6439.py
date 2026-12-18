"""Buck/Antoine out-of-range requests must fail as typed HTTP 422 (#6439).

Follow-up to #6337 (Magnus). The Buck (1981) above-freezing correlation used
here is characterised for liquid water from 0 C to 100 C (see the
``water_vapor_pressure`` contract, which already states ``buck ... (0-100
degC)``); outside it the curve drifts far from IAPWS-IF97 (-4.2% at 200 C,
-16.6% at 300 C, -31.0% at 374 C). The Antoine coefficients used by the
syngas calculator (``ANTOINE_WATER_A/B/C``) are documented in
``constants.py`` as valid from 1 C to 100 C. Explicit requests outside those
windows must return a typed 422 instead of a silently wrong number.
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
}

#: (method, min C, max C) validity windows under test.
WINDOWS = [
    ("buck", 0.0, 100.0),
    ("antoine", 1.0, 100.0),
]


@pytest.fixture(scope="module")
def client() -> Any:
    return fastapi_testclient.TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(("method", "min_c", "max_c"), WINDOWS)
@pytest.mark.parametrize("bound", ["min", "max"])
def test_method_window_endpoints_still_succeed(
    client: Any, method: str, min_c: float, max_c: float, bound: str
) -> None:
    temperature_c = min_c if bound == "min" else max_c
    response = client.post(
        "/api/calc/syngas-water",
        json={**_BASE, "method": method, "temperature_c": temperature_c},
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(("method", "min_c", "max_c"), WINDOWS)
@pytest.mark.parametrize("temperature_c", [-10.0, 150.0, 200.0, 300.0, 374.0])
def test_method_far_outside_window_is_typed_422(
    client: Any, method: str, min_c: float, max_c: float, temperature_c: float
) -> None:
    if min_c <= temperature_c <= max_c:
        pytest.skip("inside window")
    response = client.post(
        "/api/calc/syngas-water",
        json={**_BASE, "method": method, "temperature_c": temperature_c},
    )
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "METHOD_OUT_OF_RANGE"
    assert detail["field"] == "temperature_c"
    assert method in detail["message"]
    assert f"{temperature_c:g}" in detail["message"]


@pytest.mark.parametrize(("method", "min_c", "max_c"), WINDOWS)
def test_method_just_outside_each_bound_is_typed_422(
    client: Any, method: str, min_c: float, max_c: float
) -> None:
    for temperature_c in (min_c - 0.1, max_c + 0.1):
        response = client.post(
            "/api/calc/syngas-water",
            json={**_BASE, "method": method, "temperature_c": temperature_c},
        )
        assert response.status_code == 422, (method, temperature_c, response.text)
        detail = response.json()["detail"]
        assert detail["code"] == "METHOD_OUT_OF_RANGE"
        assert detail["field"] == "temperature_c"
        assert method in detail["message"]


@pytest.mark.parametrize(("method", "_min_c", "_max_c"), WINDOWS)
@pytest.mark.parametrize(
    "temperature_c", ["NaN", "Infinity", "-Infinity", True, "hot", None]
)
def test_non_numeric_temperature_is_422(
    client: Any, method: str, _min_c: float, _max_c: float, temperature_c: Any
) -> None:
    response = client.post(
        "/api/calc/syngas-water",
        json={**_BASE, "method": method, "temperature_c": temperature_c},
    )
    assert response.status_code == 422, response.text


@pytest.mark.parametrize(("method", "_min_c", "_max_c"), WINDOWS)
def test_mcp_reports_method_range_failure(
    method: str, _min_c: float, _max_c: float
) -> None:
    from shared.python.calc_backend.mcp_server import _run_calculator

    result = _run_calculator(
        "syngas-water", {**_BASE, "method": method, "temperature_c": 200.0}
    )
    assert result["status"] == "FAILED"
    assert "temperature_c" in result["errors"][0]["problem"]

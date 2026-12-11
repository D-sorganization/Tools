"""Issue #6019: thermo-properties fails closed (422) on overflow, never 500.

Finite-but-extreme inputs can drive the constant-Cp engine into
non-finite outputs (infinite molar volume, NaN Gibbs energy). The REST
adapter must map that postcondition breach to HTTP 422 instead of
letting response validation escape as an Internal Server Error.
"""

from __future__ import annotations

from typing import Any

import pytest

from shared.python.calc_backend import mcp_server
from shared.python.calc_backend.app import app

fastapi_testclient = pytest.importorskip("fastapi.testclient")

_BASE: dict[str, Any] = {
    "temperature_c": 25.0,
    "pressure_kpa": 101.325,
    "composition": {"N2": 0.79, "O2": 0.21},
}


@pytest.fixture(scope="module")
def client() -> Any:
    """Return a test client that surfaces HTTP codes instead of raising."""
    return fastapi_testclient.TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature_c", 1e308),
        ("pressure_kpa", 1e308),
    ],
)
def test_rest_extreme_finite_input_fails_closed_422(
    client: Any, field: str, value: float
) -> None:
    """Overflow into non-finite outputs is a client-visible 422, not 500."""
    response = client.post("/api/calc/thermo-properties", json={**_BASE, field: value})

    assert response.status_code == 422, response.text


def test_rest_overflowing_composition_fails_closed_422(client: Any) -> None:
    """A composition total that overflows to inf must not succeed or 500."""
    payload = {
        **_BASE,
        "composition": {"N2": 1e308, "O2": 1e308},
    }

    response = client.post("/api/calc/thermo-properties", json=payload)

    assert response.status_code == 422, response.text


def test_mcp_huge_temperature_fails_closed() -> None:
    """The MCP projection reports FAILED for the same overflow input."""
    result = mcp_server._run_calculator(
        "thermo-properties", {**_BASE, "temperature_c": 1e308}
    )

    assert result["status"] == "FAILED", result


def test_rest_moderate_temperature_still_succeeds(client: Any) -> None:
    """The happy path is unchanged by the finite-output postcondition."""
    response = client.post("/api/calc/thermo-properties", json=_BASE)

    assert response.status_code == 200, response.text
    assert response.json()["density_kg_m3"] > 0.0

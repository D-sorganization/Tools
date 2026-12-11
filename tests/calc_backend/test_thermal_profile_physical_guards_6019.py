"""Thermal-profile must fail closed on non-physical inputs (#6019).

Temperatures below absolute zero were integrated as if valid, and an unknown
``power_profile`` silently behaved like ``constant``.
"""

from __future__ import annotations

from typing import Any

import pytest

from shared.python.calc_backend.app import app
from shared.python.calc_backend.mcp_server import _run_calculator

fastapi_testclient = pytest.importorskip("fastapi.testclient")

_BASE: dict[str, Any] = {
    "thermal_mass_j_per_k": 1000.0,
    "heat_loss_coeff_w_per_k": 10.0,
    "power_w": 500.0,
    "t_start_s": 0.0,
    "t_end_s": 100.0,
    "num_points": 11,
}

_BAD = [
    ("initial_temp_c", -300.0, "absolute zero"),
    ("ambient_temp_c", -273.16, "absolute zero"),
    ("power_profile", "lienar_ramp", "power_profile"),
]


@pytest.fixture(scope="module")
def client() -> Any:
    return fastapi_testclient.TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(("field", "value", "needle"), _BAD)
def test_rest_rejects_non_physical(
    client: Any, field: str, value: Any, needle: str
) -> None:
    response = client.post("/api/calc/thermal-profile", json={**_BASE, field: value})
    assert response.status_code == 422
    # Preconditions now live in the shared contract (#6206), so FastAPI
    # reports them as a validation detail list rather than a string.
    assert needle in response.text


@pytest.mark.parametrize(("field", "value", "needle"), _BAD)
def test_mcp_fails_closed(field: str, value: Any, needle: str) -> None:
    result = _run_calculator("thermal-profile", {**_BASE, field: value})
    assert result["status"] == "FAILED"
    assert needle in result["errors"][0]["problem"]


@pytest.mark.parametrize("profile", ["constant", "linear_ramp", "step"])
def test_known_profiles_succeed_at_absolute_zero(client: Any, profile: str) -> None:
    payload = {**_BASE, "power_profile": profile, "initial_temp_c": -273.15}
    response = client.post("/api/calc/thermal-profile", json=payload)
    assert response.status_code == 200, response.text

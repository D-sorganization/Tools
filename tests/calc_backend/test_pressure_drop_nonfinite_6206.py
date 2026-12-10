"""Wave-2 (#6206) fail-closed guard for non-finite pressure-drop outputs.

Request validation already rejects NaN/Infinity inputs (#6237), but a finite
request can still overflow inside the Darcy-Weisbach engine: a mass flow of
``1e308`` kg/s overflows the velocity, and a pipe length of ``1e308`` m
overflows the pressure drop.  Pydantic serializes the resulting ``inf`` as
JSON ``null`` and the endpoint used to answer HTTP 200 with
``status="success"``.  It must fail closed with HTTP 422 instead of reporting
success without numbers.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("calc_backend", reason="calc_backend not installed")

from calc_backend.app import app  # noqa: E402
from calc_backend.models.pressure_drop import PressureDropRequest  # noqa: E402
from calc_backend.routers.pressure_drop import calculate_pressure_drop  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)

_ENDPOINT = "/api/calc/pressure-drop"
_BASE: dict[str, Any] = {
    "pipe_diameter_m": 0.1,
    "pipe_length_m": 100.0,
    "roughness_m": 4.5e-5,
    "flow_rate_kg_s": 5.0,
    "temperature_k": 300.0,
    "pressure_pa": 101325.0,
    "molecular_weight_kg_mol": 0.02897,
}


def _error_message(resp: Any) -> str:
    """Return the StandardResponse error message carried in a 422 detail."""
    detail = resp.json()["detail"]
    assert detail["status"] == "error"
    assert detail["data"] is None
    return str(detail["error"]["message"])


class TestPressureDropNonFinite6206:
    """POST /api/calc/pressure-drop non-finite output behavior."""

    def test_velocity_overflow_fails_closed(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "flow_rate_kg_s": 1e308})
        assert resp.status_code == 422
        message = _error_message(resp)
        assert "finite" in message
        assert "velocity_m_s" in message
        assert "pressure_drop_pa" in message

    def test_pressure_drop_overflow_fails_closed(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "pipe_length_m": 1e308})
        assert resp.status_code == 422
        message = _error_message(resp)
        assert "pressure_drop_pa" in message
        # Fields that stayed finite are not blamed.
        assert "velocity_m_s" not in message

    def test_error_uses_calculation_error_code(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "pipe_length_m": 1e308})
        assert resp.json()["detail"]["error"]["code"] == "CALCULATION_ERROR"

    def test_direct_call_used_by_mcp_projection_fails_closed(self) -> None:
        request = PressureDropRequest(**{**_BASE, "pipe_length_m": 1e308})
        with pytest.raises(HTTPException) as exc_info:
            calculate_pressure_drop(request)
        assert exc_info.value.status_code == 422

    def test_nominal_request_still_succeeds_with_finite_numbers(self) -> None:
        resp = client.post(_ENDPOINT, json=_BASE)
        assert resp.status_code == 200
        data = resp.json()["data"]
        for name in (
            "pressure_drop_pa",
            "reynolds_number",
            "friction_factor",
            "velocity_m_s",
            "density_kg_m3",
            "viscosity_pa_s",
        ):
            assert isinstance(data[name], float)
            assert math.isfinite(data[name])
        assert data["pressure_drop_pa"] > 0.0

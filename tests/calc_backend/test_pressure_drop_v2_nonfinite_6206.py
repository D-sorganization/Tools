"""Wave-2 (#6206) fail-closed guard for non-finite pressure-drop-v2 outputs.

The v1 pressure-drop router already fails closed when a finite request
overflows inside the Darcy-Weisbach engine (#6314). The v2 router wraps the
same engine but never checked its outputs, so ``flow_rate_kg_s=1e308`` or
``pipe_length_m=1e308`` answered HTTP 200 with ``status="success"`` and
``null`` numbers. It must fail closed with HTTP 422 instead.

Paired change: D-sorganization/UpstreamDrift#16495 ports the same guard to
UpstreamDrift's copy of the v2 router (divergence ledger row
``package:calc_backend``).
"""

from __future__ import annotations

import math
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("calc_backend", reason="calc_backend not installed")

from calc_backend.contracts.pressure_drop_v2 import PressureDropRequestV2  # noqa: E402
from calc_backend.routers import pressure_drop_v2  # noqa: E402
from calc_backend.routers.pressure_drop_v2 import calculate_pressure_drop  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

# The v2 router is not wired into calc_backend.app (only v1 is), so mount it
# on a local app to exercise its real HTTP serialization path.
_local_app = FastAPI()
_local_app.include_router(pressure_drop_v2.router)
client = TestClient(_local_app, raise_server_exceptions=False)

_ENDPOINT = "/api/calc/pressure-drop-v2"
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


class TestPressureDropV2NonFinite6206:
    """POST /api/calc/pressure-drop-v2 non-finite output behavior."""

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

    def test_direct_call_fails_closed(self) -> None:
        request = PressureDropRequestV2(**{**_BASE, "pipe_length_m": 1e308})
        with pytest.raises(HTTPException) as exc_info:
            calculate_pressure_drop(request)
        assert exc_info.value.status_code == 422

    def test_nominal_request_still_succeeds_with_finite_numbers(self) -> None:
        resp = client.post(_ENDPOINT, json=_BASE)
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert payload["status"] == "success"
        data = payload["data"]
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

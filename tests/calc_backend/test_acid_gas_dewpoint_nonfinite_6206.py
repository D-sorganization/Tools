"""Wave-2 (#6206) fail-closed guard for non-finite acid-gas dewpoint outputs.

Request validation already rejects NaN/Infinity inputs (#6237), but a finite
input can still overflow inside the engine (``pressure_bar=1e308``).  Pydantic
serializes the resulting ``inf`` as JSON ``null`` and the endpoint used to
report HTTP 200.  It must fail closed with HTTP 422 instead of reporting
success without numbers.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("calc_backend", reason="calc_backend not installed")

from calc_backend.app import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)

_ENDPOINT = "/api/calc/acid-gas-dewpoint"
_BASE: dict[str, Any] = {
    "temperature_c": 25.0,
    "pressure_bar": 1.0,
    "h2o_fraction": 0.1,
    "h2s_fraction": 0.1,
}


class TestAcidGasDewpointNonFinite6206:
    """POST /api/calc/acid-gas-dewpoint non-finite output behavior."""

    def test_pressure_overflow_fails_closed(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "pressure_bar": 1e308})
        assert resp.status_code == 422
        assert "finite" in resp.json()["detail"]

    def test_finite_request_still_succeeds_with_finite_outputs(self) -> None:
        resp = client.post(_ENDPOINT, json=_BASE)
        assert resp.status_code == 200
        body = resp.json()
        assert math.isfinite(body["overall_dewpoint_c"])
        for component in body["components"].values():
            assert math.isfinite(component["vapor_pressure_pa"])
            assert math.isfinite(component["partial_pressure_pa"])

    def test_zero_fraction_component_keeps_null_dewpoint(self) -> None:
        resp = client.post(_ENDPOINT, json=_BASE)
        assert resp.status_code == 200
        assert resp.json()["components"]["HF"]["dewpoint_c"] is None

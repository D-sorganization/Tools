"""Wave-2 (#6206) fail-closed guard for non-finite WGS reactor outputs.

Request validation already rejects NaN/Infinity inputs (#6237), but a finite
input can still overflow inside the engine (``steam_ratio=1e308`` or
``feed_rate_kmol_hr=1e308``).  Pydantic serializes the resulting ``inf``/``nan``
as JSON ``null`` and the endpoint used to report HTTP 200.  It must fail
closed with HTTP 422 instead of reporting success without numbers.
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

_ENDPOINT = "/api/calc/wgs-reactor"
_BASE: dict[str, Any] = {
    "inlet_composition": {"CO": 40.0, "H2": 30.0, "CO2": 10.0, "H2O": 20.0},
    "temperature_k": 600.0,
    "pressure_bar": 20.0,
}


def _all_finite(node: Any) -> bool:
    """Return True when every numeric leaf is a finite float/int (no nulls)."""
    if node is None:
        return False
    if isinstance(node, dict):
        return all(_all_finite(v) for v in node.values())
    if isinstance(node, list):
        return all(_all_finite(v) for v in node)
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return math.isfinite(node)
    return True


class TestWGSReactorNonFinite6206:
    """POST /api/calc/wgs-reactor non-finite output behavior."""

    def test_equilibrium_overflow_fails_closed(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "steam_ratio": 1e308})
        assert resp.status_code == 422
        assert "finite" in resp.json()["detail"]

    def test_inlet_composition_overflow_fails_closed(self) -> None:
        resp = client.post(
            _ENDPOINT,
            json={
                **_BASE,
                "inlet_composition": {"CO": 1e308, "H2": 1e308, "H2O": 1e308},
            },
        )
        assert resp.status_code == 422

    def test_sizing_overflow_fails_closed(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "feed_rate_kmol_hr": 1e308})
        assert resp.status_code == 422
        assert "finite" in resp.json()["detail"]

    def test_finite_request_still_succeeds_with_finite_outputs(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "feed_rate_kmol_hr": 100.0})
        assert resp.status_code == 200
        body = resp.json()
        assert body["sizing"] is not None
        assert _all_finite(body)
        assert body["equilibrium"]["conversion_pct"] == pytest.approx(95.1309, rel=1e-4)

    def test_no_sizing_still_succeeds(self) -> None:
        resp = client.post(_ENDPOINT, json=_BASE)
        assert resp.status_code == 200
        assert resp.json()["sizing"] is None

"""Wave-2 (#6206) fail-closed guard for flow-rate conversion overflow.

A finite input can still overflow during conversion (``1e308 kg/s`` in
``g/s`` exceeds the float range).  The endpoint must not report such a
conversion as success with a non-finite result; it fails closed with
HTTP 422, mirroring the electrode-advancement postcondition.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("calc_backend", reason="calc_backend not installed")

from calc_backend.app import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)


class TestFlowRateOverflow6206:
    """POST /api/calc/flow-rate overflow behavior."""

    def test_mass_conversion_overflow_fails_closed(self) -> None:
        resp = client.post(
            "/api/calc/flow-rate",
            json={
                "value": 1e308,
                "from_unit": "kg/s",
                "to_unit": "g/s",
                "category": "mass",
            },
        )
        assert resp.status_code == 422

    def test_negative_overflow_fails_closed(self) -> None:
        resp = client.post(
            "/api/calc/flow-rate",
            json={
                "value": -1e308,
                "from_unit": "kg/s",
                "to_unit": "g/s",
                "category": "mass",
            },
        )
        assert resp.status_code == 422

    def test_finite_conversion_still_succeeds(self) -> None:
        resp = client.post(
            "/api/calc/flow-rate",
            json={
                "value": 2.0,
                "from_unit": "kg/s",
                "to_unit": "g/s",
                "category": "mass",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["result"] == pytest.approx(2000.0)

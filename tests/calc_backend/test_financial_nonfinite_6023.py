"""Fail-closed guard for non-finite financial outputs (Tools #6023).

Request validation already rejects NaN/Infinity inputs, but a finite request can
still overflow the financial model: a plant capacity near the float maximum
overflows the annual tonnage, and a large-but-finite product price overflows a
yearly projection.  The endpoint used to answer HTTP 200 while the response
serialized the overflow as ``null``/``Infinity``.  It must fail closed with
HTTP 422 and name every non-finite field instead.
"""

from __future__ import annotations

import math
from typing import Any, cast

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("calc_backend", reason="calc_backend not installed")

from calc_backend.app import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)

_ENDPOINT = "/api/calc/financial"
_BASE: dict[str, Any] = {
    "plant_capacity_tpd": 100.0,
    "product_price_per_ton": 50.0,
    "feedstock_cost_per_ton": 10.0,
    "total_capital_investment": 1_000_000.0,
    "debt_ratio": 0.4,
    "interest_rate": 0.05,
    "tax_rate": 0.21,
}


def _non_finite_fields(resp: Any) -> list[str]:
    """Return the non_finite_fields list carried in a 422 detail."""
    detail = resp.json()["detail"]
    assert isinstance(detail, dict)
    fields = detail["non_finite_fields"]
    assert isinstance(fields, list)
    return fields


class TestFinancialNonFinite6023:
    """POST /api/calc/financial non-finite output behavior."""

    def test_capacity_overflow_fails_closed(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "plant_capacity_tpd": 1e308})
        assert resp.status_code == 422
        assert "results.annual_feedstock_tons" in _non_finite_fields(resp)

    def test_nested_projection_overflow_fails_closed(self) -> None:
        # Base year stays finite (2.38e2 t * 7e305 $/t = 1.67e308), but the
        # 2%/yr price escalation pushes a later projection past the float max.
        resp = client.post(
            _ENDPOINT,
            json={
                "plant_capacity_tpd": 1.0,
                "product_price_per_ton": 7e305,
                "projection_years": 50,
            },
        )
        assert resp.status_code == 422
        fields = _non_finite_fields(resp)
        assert any(field.startswith("projections[") for field in fields)
        assert not any(field.startswith("results.") for field in fields)

    def test_nominal_request_still_succeeds_with_finite_numbers(self) -> None:
        resp = client.post(_ENDPOINT, json={**_BASE, "projection_years": 5})
        assert resp.status_code == 200
        body = resp.json()
        for value in body["results"].values():
            assert math.isfinite(value)
        for projection in body["projections"]:
            for name, value in projection.items():
                assert math.isfinite(value), name

    def test_require_finite_outputs_reports_nested_paths(self) -> None:
        from calc_backend.contracts.base import (
            NonFiniteOutputError,
            require_finite_outputs,
        )

        payload = {
            "results": {"ok": 1.0, "bad": float("inf")},
            "projections": [{"year": 1, "value": float("nan")}],
        }
        with pytest.raises(NonFiniteOutputError) as exc_info:
            require_finite_outputs(payload)
        error = cast(NonFiniteOutputError, exc_info.value)
        expected = ["projections[0].value", "results.bad"]
        assert error.non_finite_fields == expected
        detail = cast(dict[str, Any], error.as_detail())
        assert detail["non_finite_fields"] == expected
        # The contract layer stays framework-agnostic: a plain ValueError.
        assert isinstance(error, ValueError)

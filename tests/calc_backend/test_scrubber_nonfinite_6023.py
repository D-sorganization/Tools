"""Fail-closed guard for non-finite scrubber outputs (Tools #6023).

A finite request can overflow the ideal-gas density (huge pressure times a huge
molecular weight) or the caustic stoichiometry (huge acid-gas removal rate).
``_as_float`` used to pass ``inf``/``nan`` straight into the strict response
contract, where JSON turned them into ``null``.  Both the converter and the
endpoint must fail closed with HTTP 422 naming every non-finite field.
"""

from __future__ import annotations

import math
from typing import Any, cast

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("calc_backend", reason="calc_backend not installed")

from calc_backend.app import app  # noqa: E402
from calc_backend.routers.scrubber import _as_float  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)

_ENDPOINT = "/api/calc/scrubber"
_BASE: dict[str, Any] = {
    "gas_flow_kg_hr": 1000.0,
    "gas_temperature_k": 300.0,
    "gas_pressure_pa": 101_325.0,
    "gas_molecular_weight": 28.97,
    "liquid_flow_kg_hr": 2000.0,
    "packing_type": "Metal Pall Rings",
    "percent_of_flood": 70.0,
    "acid_gas_removed_kg_hr": {"hcl": 10.0},
    "caustic_concentration_pct": 10.0,
}


def _non_finite_fields(resp: Any) -> list[str]:
    detail = resp.json()["detail"]
    assert isinstance(detail, dict)
    return list(detail["non_finite_fields"])


class TestScrubberAsFloatNonFinite6023:
    """``_as_float`` is the response-contract boundary."""

    def test_rejects_infinite_float(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _as_float(float("inf"), "diameter_m")
        assert exc_info.value.status_code == 422
        detail = cast(dict[str, Any], exc_info.value.detail)
        assert detail["non_finite_fields"] == ["diameter_m"]

    def test_rejects_nan_string(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _as_float("nan", "cross_section_m2")
        assert exc_info.value.status_code == 422
        detail = cast(dict[str, Any], exc_info.value.detail)
        assert detail["non_finite_fields"] == ["cross_section_m2"]

    def test_accepts_finite_value(self) -> None:
        assert _as_float("2.5", "x") == 2.5
        assert _as_float(3, "y") == 3.0


class TestScrubberEndpointNonFinite6023:
    """POST /api/calc/scrubber non-finite output behavior."""

    def test_density_overflow_fails_closed(self) -> None:
        resp = client.post(
            _ENDPOINT,
            json={**_BASE, "gas_pressure_pa": 1e308, "gas_molecular_weight": 1e10},
        )
        assert resp.status_code == 422
        assert "gas_density_kg_m3" in _non_finite_fields(resp)

    def test_nested_caustic_overflow_fails_closed(self) -> None:
        resp = client.post(
            _ENDPOINT, json={**_BASE, "acid_gas_removed_kg_hr": {"hcl": 1e308}}
        )
        assert resp.status_code == 422
        fields = _non_finite_fields(resp)
        assert any(field.startswith("caustic_requirement.") for field in fields)

    def test_nominal_request_still_succeeds_with_finite_numbers(self) -> None:
        resp = client.post(_ENDPOINT, json=_BASE)
        assert resp.status_code == 200
        body = resp.json()
        for name, value in body.items():
            if isinstance(value, dict):
                for nested, nested_value in value.items():
                    assert math.isfinite(nested_value), f"{name}.{nested}"
            else:
                assert math.isfinite(value), name

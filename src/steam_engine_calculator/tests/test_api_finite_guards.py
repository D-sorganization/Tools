"""Contract tests for the steam calculator's finite guards (#6206).

A finite request can still overflow inside the engine, and JSON cannot
represent ``Infinity``/``NaN``, so the API must fail closed instead of
reporting success without usable numbers. ``quality`` keeps its documented
NaN when it does not apply to a single-phase state.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from steam_engine_calculator.api import (
    CalculationMode,
    SteamRequest,
    SteamResponse,
    app,
)

pytestmark = pytest.mark.contract

ENDPOINT = "/api/steam/calculate"


def _response_payload(**overrides: Any) -> dict[str, Any]:
    """Return a complete finite SteamResponse payload with optional overrides."""
    payload: dict[str, Any] = {
        "temperature": 400.0,
        "pressure": 101325.0,
        "density": 1.0,
        "specificVolume": 1.0,
        "enthalpy": 1.0,
        "entropy": 1.0,
        "internalEnergy": 1.0,
        "cp": 1.0,
        "cv": 1.0,
        "speedOfSound": 1.0,
        "thermalConductivity": 1.0,
        "dynamicViscosity": 1.0,
        "kinematicViscosity": 1.0,
        "quality": 1.0,
        "phase": "vapor",
        "compressibilityFactor": 1.0,
        "prandtlNumber": 1.0,
        "specificHeatRatio": 1.0,
        "engine": "simplified",
    }
    payload.update(overrides)
    return payload


@pytest.fixture(scope="module")
def client() -> TestClient:
    """HTTP client bound to the FastAPI app under test."""
    return TestClient(app)


class TestRequestContract:
    """The request contract rejects values JSON cannot carry meaningfully."""

    def test_rejects_infinite_temperature(self) -> None:
        with pytest.raises(ValidationError):
            SteamRequest(
                mode=CalculationMode.TP,
                temperature=math.inf,
                pressure=101325.0,
            )

    def test_rejects_infinite_pressure(self) -> None:
        with pytest.raises(ValidationError):
            SteamRequest(
                mode=CalculationMode.TP,
                temperature=400.0,
                pressure=math.inf,
            )


class TestResponseContract:
    """The response contract fails closed on non-finite engine output."""

    def test_rejects_non_finite_required_property(self) -> None:
        with pytest.raises(ValidationError):
            SteamResponse(**_response_payload(compressibilityFactor=math.inf))

    def test_rejects_nan_required_property(self) -> None:
        with pytest.raises(ValidationError):
            SteamResponse(**_response_payload(enthalpy=math.nan))

    def test_keeps_documented_nan_quality(self) -> None:
        response = SteamResponse(**_response_payload(quality=math.nan))

        assert math.isnan(response.quality)

    def test_accepts_finite_properties(self) -> None:
        response = SteamResponse(**_response_payload())

        assert response.compressibilityFactor == pytest.approx(1.0)


class TestEndpointFailsClosed:
    """The endpoint maps an overflowing finite request to HTTP 422."""

    def test_overflowing_finite_request_returns_422(self, client: TestClient) -> None:
        response = client.post(
            ENDPOINT,
            json={
                "mode": "tp",
                "temperature": 1e-300,
                "pressure": 1e300,
                "engine": "simplified",
            },
        )

        assert response.status_code == 422, response.text
        assert "compressibilityFactor" in response.text

    def test_overflowing_request_number_returns_422(self, client: TestClient) -> None:
        """``1e400`` is valid JSON but parses to ``inf``."""
        response = client.post(
            ENDPOINT,
            content=b'{"mode": "tp", "temperature": 1e400, "pressure": 101325.0}',
            headers={"content-type": "application/json"},
        )

        assert response.status_code == 422, response.text

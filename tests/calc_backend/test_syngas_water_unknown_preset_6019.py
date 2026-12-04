"""Syngas-water must fail closed on unknown preset or method names (#6019).

An unknown ``composition_key`` used to compute silently with the
``typical_syngas`` composition (the response never echoes the preset), and an
unknown ``method`` silently auto-selected a vapor-pressure correlation.
"""

from __future__ import annotations

from typing import Any

import pytest

from shared.python.calc_backend.app import app
from shared.python.calc_backend.mcp_server import _run_calculator
from shared.python.calc_backend.routers import syngas_water
from shared.python.sidekick.process_calculators.syngas_water_calculator import (
    SYNGAS_PRESETS,
)

fastapi_testclient = pytest.importorskip("fastapi.testclient")

_BASE: dict[str, Any] = {
    "temperature_c": 60.0,
    "pressure_bar": 20.0,
    "composition_key": "typical_syngas",
    "method": "auto",
}


@pytest.fixture(scope="module")
def client() -> Any:
    return fastapi_testclient.TestClient(app, raise_server_exceptions=False)


def test_router_composition_keys_match_engine_presets() -> None:
    assert set(syngas_water.COMPOSITION_KEYS) == set(SYNGAS_PRESETS)


@pytest.mark.parametrize(
    ("field", "value"),
    [("composition_key", "biomass_syngsa"), ("method", "magnsu")],
)
def test_rest_rejects_unknown_name(client: Any, field: str, value: str) -> None:
    response = client.post("/api/calc/syngas-water", json={**_BASE, field: value})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "UNKNOWN_OPTION"
    assert detail["field"] == field
    assert value in detail["message"]


@pytest.mark.parametrize(
    ("field", "value"),
    [("composition_key", "biomass_syngsa"), ("method", "magnsu")],
)
def test_mcp_fails_closed_on_unknown_name(field: str, value: str) -> None:
    result = _run_calculator("syngas-water", {**_BASE, field: value})
    assert result["status"] == "FAILED"
    assert field in result["errors"][0]["problem"]


@pytest.mark.parametrize("key", sorted(SYNGAS_PRESETS))
def test_every_known_preset_still_succeeds(client: Any, key: str) -> None:
    response = client.post(
        "/api/calc/syngas-water", json={**_BASE, "composition_key": key}
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("method", sorted(syngas_water.METHODS))
def test_every_known_method_still_succeeds(client: Any, method: str) -> None:
    response = client.post("/api/calc/syngas-water", json={**_BASE, "method": method})
    assert response.status_code == 200, response.text

"""Epics #6019 / #6206: calculator requests reject NaN and Infinity (fail closed).

Pydantic's ``gt``/``ge`` bounds accept ``inf``, and an unbounded ``float`` field
accepts ``nan``. Before this guard, 10 of 18 registered calculators answered
``inf`` inputs (and ``flow-rate`` also ``nan``) with SUCCEEDED and non-finite
outputs, over both MCP and REST. One request contract feeds both projections,
so the guard lives on the request models and is checked here for every
registered calculator, including ones added later.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from shared.python.calc_backend import mcp_server
from shared.python.calc_backend.app import app
from shared.python.calc_backend.registry.store import (
    CALCULATOR_REGISTRY,
    http_path_for,
)

NON_FINITE = (math.nan, math.inf, -math.inf)


def _numeric_fields(request: dict[str, Any]) -> list[str]:
    return [
        key
        for key, value in request.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    ]


def _cases() -> list[tuple[str, str]]:
    mcp_server._ensure_registry()
    cases: list[tuple[str, str]] = []
    for calculator_id, entry in sorted(CALCULATOR_REGISTRY.items()):
        example = entry.spec.worked_example
        if example is not None:
            cases += [(calculator_id, f) for f in _numeric_fields(example.request)]
    return cases


def _example(calculator_id: str) -> dict[str, Any]:
    example = CALCULATOR_REGISTRY[calculator_id].spec.worked_example
    assert example is not None
    return dict(example.request)


@pytest.mark.unit
def test_every_request_model_rejects_non_finite_floats() -> None:
    mcp_server._ensure_registry()
    permissive = sorted(
        calculator_id
        for calculator_id, entry in CALCULATOR_REGISTRY.items()
        if entry.spec.request_model.model_config.get("allow_inf_nan") is not False
    )
    assert permissive == []


@pytest.mark.unit
@pytest.mark.parametrize(("calculator_id", "field"), _cases())
@pytest.mark.parametrize("bad", NON_FINITE, ids=["nan", "inf", "-inf"])
def test_mcp_run_fails_closed_on_non_finite_input(
    calculator_id: str, field: str, bad: float
) -> None:
    result = mcp_server._run_calculator(
        calculator_id, {**_example(calculator_id), field: bad}
    )
    assert result["status"] == "FAILED", result
    assert any(error["field"] == field for error in result["errors"]), result["errors"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "calculator_id", ["flare", "flow-rate", "thermal-profile", "water-vapor-pressure"]
)
def test_rest_rejects_infinity_with_json_safe_422(calculator_id: str) -> None:
    request = _example(calculator_id)
    field = _numeric_fields(request)[0]
    # json.dumps emits the non-standard ``Infinity`` token, as a lenient client
    # would. The server parses it, so validation must reject it, and the 422
    # body must still serialize: FastAPI's default handler echoes the ``inf``
    # input and failed with HTTP 500 instead.
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        http_path_for(calculator_id),
        content=json.dumps({**request, field: math.inf}),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422, response.text
    errors = response.json()["detail"]
    rejected = [error for error in errors if error["loc"][-1] == field]
    assert rejected and rejected[0]["input"] == "inf", errors

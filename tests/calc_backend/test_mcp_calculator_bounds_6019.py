"""Adversarial MCP boundary tests for calculator outputs (Tools #6019).

A finite request can still overflow inside an engine: ``thermal-profile``
divides by the heat-loss coefficient, so ``1e-308 W/K`` yields an infinite
steady-state temperature and time constant.  The MCP projection and the REST
response must fail closed instead of reporting SUCCEEDED with inf/NaN, and
every registered calculator must reject non-finite floats, negative Kelvin
and zero pressure at the contract boundary.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import pytest

from shared.python.calc_backend import mcp_server
from shared.python.calc_backend.app import app
from shared.python.calc_backend.registry.store import (
    CALCULATOR_REGISTRY,
    describe_calculator,
)

NON_FINITE = (math.nan, math.inf, -math.inf)
_PRESSURE_UNITS = frozenset({"Pa", "kPa", "bar", "MPa", "psi", "psia"})

# heat_loss_coeff_w_per_k=1e-308 overflows power/h and thermal_mass/h.
_TINY_HEAT_LOSS: dict[str, Any] = {
    "thermal_mass_j_per_k": 1000.0,
    "heat_loss_coeff_w_per_k": 1e-308,
    "power_w": 5000.0,
    "t_end_s": 100.0,
    "num_points": 11,
}


def _non_finite_paths(value: Any, path: str = "") -> list[str]:
    """Return the dotted path of every non-finite number nested in value."""
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [] if math.isfinite(float(value)) else [path or "<root>"]
    if isinstance(value, dict):
        paths: list[str] = []
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            paths += _non_finite_paths(item, child)
        return paths
    if isinstance(value, list | tuple):
        paths = []
        for index, item in enumerate(value):
            paths += _non_finite_paths(item, f"{path}[{index}]")
        return paths
    return []


def _example(calculator_id: str) -> dict[str, Any]:
    mcp_server._ensure_registry()
    return dict(CALCULATOR_REGISTRY[calculator_id].spec.worked_example.request)


def _fields_with_units(units: frozenset[str]) -> list[tuple[str, str]]:
    mcp_server._ensure_registry()
    cases: list[tuple[str, str]] = []
    for calculator_id in sorted(CALCULATOR_REGISTRY):
        example = _example(calculator_id)
        for field in describe_calculator(calculator_id)["request_fields"]:
            if field["units"] in units and field["name"] in example:
                cases.append((calculator_id, field["name"]))
    return cases


def test_boundary_cases_cover_kelvin_and_pressure() -> None:
    """The registry still exposes Kelvin and pressure fields to mutate."""
    assert _fields_with_units(frozenset({"K"}))
    assert _fields_with_units(_PRESSURE_UNITS)


def test_thermal_profile_tiny_heat_loss_fails_closed_over_mcp() -> None:
    """A finite heat-loss coefficient must not yield SUCCEEDED with inf."""
    result = mcp_server._run_calculator("thermal-profile", dict(_TINY_HEAT_LOSS))

    assert result["status"] == "FAILED", result
    assert _non_finite_paths(result.get("outputs", {})) == []


def test_thermal_profile_tiny_heat_loss_fails_closed_over_rest() -> None:
    """REST must return 422 instead of 200 with nulled infinite fields."""
    testclient = pytest.importorskip("fastapi.testclient")

    response = testclient.TestClient(app, raise_server_exceptions=False).post(
        "/api/calc/thermal-profile", json=_TINY_HEAT_LOSS
    )

    assert response.status_code == 422, response.text


def test_thermal_profile_response_rejects_non_finite() -> None:
    """The response contract is a DbC postcondition, not a plain model."""
    from pydantic import ValidationError

    from shared.python.calc_backend.contracts.thermal_profile import (
        ThermalProfileResponse,
    )

    with pytest.raises(ValidationError):
        ThermalProfileResponse(
            data=[],
            final_temp_c=1.0,
            max_temp_c=1.0,
            min_temp_c=1.0,
            temp_change_c=0.0,
            steady_state_temp_c=math.inf,
            time_constant_s=math.inf,
        )


@pytest.mark.parametrize("value", [math.inf, math.nan], ids=["inf", "nan"])
def test_mcp_run_calculator_rejects_non_finite_outputs(
    monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    """The MCP projection fails closed even when a spec fn returns inf/NaN."""
    mcp_server._ensure_registry()
    sample_id = "flow-rate"
    example = _example(sample_id)
    original = mcp_server.CALCULATOR_REGISTRY[sample_id]

    class _NonFiniteSpec:
        def __init__(self, wrapped: Any, bad: float) -> None:
            self.request_model = wrapped.request_model
            self.response_model = wrapped.response_model
            self.formula_ids = wrapped.formula_ids
            self.units = wrapped.units
            self._bad = bad

        def fn(self, _req: Any) -> dict[str, Any]:
            return {"result": self._bad}

    monkeypatch.setitem(
        mcp_server.CALCULATOR_REGISTRY,
        sample_id,
        dataclasses.replace(original, spec=_NonFiniteSpec(original.spec, value)),
    )

    result = mcp_server._run_calculator(sample_id, example)

    assert result["status"] == "FAILED", result
    assert result["errors"][0]["field"] == "outputs", result["errors"]


@pytest.mark.parametrize(
    "field", ["initial_temp_c", "ambient_temp_c", "heat_loss_coeff_w_per_k"]
)
@pytest.mark.parametrize("bad", NON_FINITE, ids=["nan", "inf", "-inf"])
def test_mcp_thermal_profile_rejects_non_finite_inputs(field: str, bad: float) -> None:
    """NaN and +/-Infinity never reach the thermal ODE."""
    result = mcp_server._run_calculator(
        "thermal-profile", {**_example("thermal-profile"), field: bad}
    )

    assert result["status"] == "FAILED", result
    assert any(error["field"] == field for error in result["errors"])


@pytest.mark.parametrize("field", ["initial_temp_c", "ambient_temp_c"])
@pytest.mark.parametrize("celsius", [-274.0, -1000.0])
def test_mcp_thermal_profile_rejects_below_absolute_zero(
    field: str, celsius: float
) -> None:
    """Temperatures below absolute zero fail closed with a domain message."""
    result = mcp_server._run_calculator(
        "thermal-profile", {**_example("thermal-profile"), field: celsius}
    )

    assert result["status"] == "FAILED", result
    assert "absolute zero" in result["errors"][0]["problem"]


@pytest.mark.parametrize(
    ("calculator_id", "field"), _fields_with_units(frozenset({"K"}))
)
def test_mcp_rejects_negative_kelvin(calculator_id: str, field: str) -> None:
    """Every Kelvin input rejects -1 K at the shared contract boundary."""
    result = mcp_server._run_calculator(
        calculator_id, {**_example(calculator_id), field: -1.0}
    )

    assert result["status"] == "FAILED", result
    assert any(error["field"] == field for error in result["errors"]), result["errors"]


@pytest.mark.parametrize(
    ("calculator_id", "field"), _fields_with_units(_PRESSURE_UNITS)
)
def test_mcp_rejects_zero_pressure(calculator_id: str, field: str) -> None:
    """Every pressure input rejects 0 Pa/bar at the shared contract boundary."""
    result = mcp_server._run_calculator(
        calculator_id, {**_example(calculator_id), field: 0.0}
    )

    assert result["status"] == "FAILED", result
    assert any(error["field"] == field for error in result["errors"]), result["errors"]

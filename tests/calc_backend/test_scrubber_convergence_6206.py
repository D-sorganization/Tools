"""Scrubber flux-solve convergence verification (#6206 GAP-B).

The area -> liquid flux -> flooding velocity -> diameter fixed point is a
solver: its result may only be published as success when the iteration
actually converged, the final relative area residual is finite, and the
iteration count stayed within the declared budget. Large but finite liquid
flows make the map oscillate instead of converging, and the router used to
publish HTTP 200 with the last iterate anyway.
"""

from __future__ import annotations

import math

from calc_backend.app import app
from calc_backend.mcp_server import _run_calculator
from calc_backend.routers.scrubber import _solve_flux_flooding_diameter
from fastapi.testclient import TestClient
from sidekick.process_calculators.scrubber_calculator import (
    PACKING_DATABASE,
    calculate_gas_density,
)

CALCULATOR_ID = "scrubber"
PATH = "/api/calc/scrubber"
BASE_INPUTS = {
    "gas_flow_kg_hr": 1000.0,
    "gas_temperature_k": 300.0,
    "gas_pressure_pa": 101325.0,
    "gas_molecular_weight": 29.0,
    "liquid_flow_kg_hr": 1000.0,
    "packing_type": "Metal Pall Rings",
    "percent_of_flood": 70.0,
    "acid_gas_removed_kg_hr": {"HCl": 10.0},
    "caustic_concentration_pct": 10.0,
}


def _packing() -> object:
    return PACKING_DATABASE["Metal Pall Rings"]


def _gas_density() -> float:
    return float(calculate_gas_density(300.0, 101325.0, 29.0))


def test_oscillating_flux_iteration_fails_closed() -> None:
    """A non-converged fixed point must be 422/FAILED, not a 200 last iterate."""
    inputs = {**BASE_INPUTS, "liquid_flow_kg_hr": 1_000_000.0}
    response = TestClient(app).post(PATH, json=inputs)
    assert response.status_code == 422, response.text
    result = _run_calculator(CALCULATOR_ID, inputs)
    assert result["status"] == "FAILED", result
    assert result["errors"], result


def test_nominal_inputs_still_converge() -> None:
    """The convergence postcondition must not reject a physical column."""
    response = TestClient(app).post(PATH, json=BASE_INPUTS)
    assert response.status_code == 200, response.text
    assert response.json()["cross_section_m2"] > 0


def test_solver_reports_convergence_metadata() -> None:
    """A converged solve reports converged, finite residual, bounded iterations."""
    solution = _solve_flux_flooding_diameter(
        gas_flow_kg_hr=BASE_INPUTS["gas_flow_kg_hr"],
        liquid_flow_kg_hr=BASE_INPUTS["liquid_flow_kg_hr"],
        gas_density=_gas_density(),
        percent_of_flood=BASE_INPUTS["percent_of_flood"],
        packing=_packing(),
    )
    assert solution.converged is True
    assert math.isfinite(solution.residual)
    assert solution.residual <= solution.tolerance
    assert 1 <= solution.iterations <= solution.max_iterations


def test_solver_reports_exhausted_budget() -> None:
    """With a one-step budget the solver must report non-convergence honestly."""
    solution = _solve_flux_flooding_diameter(
        gas_flow_kg_hr=BASE_INPUTS["gas_flow_kg_hr"],
        liquid_flow_kg_hr=BASE_INPUTS["liquid_flow_kg_hr"],
        gas_density=_gas_density(),
        percent_of_flood=BASE_INPUTS["percent_of_flood"],
        packing=_packing(),
        max_iterations=1,
        rel_tolerance=0.0,
    )
    assert solution.converged is False
    assert math.isfinite(solution.residual)
    assert solution.residual > solution.tolerance
    assert solution.iterations == solution.max_iterations == 1

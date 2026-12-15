# ruff: noqa: E501
"""Scrubber calculator router.  See issue #613."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

from fastapi import APIRouter, HTTPException

from ..contracts.base import NonFiniteOutputError, require_finite_outputs
from ..contracts.scrubber import ScrubberRequest, ScrubberResponse
from ..validation_errors import build_contract_stage

router = APIRouter(prefix="/api/calc/scrubber", tags=["scrubber"])


def _as_float(value: Any, field_name: str) -> float:
    """Convert calculator outputs to float for strict response contracts."""
    if isinstance(value, int | float):
        converted = float(value)
    elif isinstance(value, str):
        try:
            converted = float(value)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid numeric value for {field_name}: {value}",
            ) from exc
    else:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid type for {field_name}: {type(value).__name__}",
        )
    try:
        require_finite_outputs({field_name: converted}, context="Scrubber")
    except NonFiniteOutputError as exc:
        raise HTTPException(status_code=422, detail=exc.as_detail()) from exc
    return converted


# Convergence controls for the area/flux/flooding/diameter iteration.
_FLUX_AREA_SEED_M2: Final[float] = 1.0  # initial cross-section guess [m2]
_FLUX_MAX_ITERATIONS: Final[int] = 50
_FLUX_AREA_REL_TOL: Final[float] = 1e-9  # relative area convergence tolerance


@dataclass(frozen=True)
class _FluxSolution:
    """Outcome of the area/flux/flooding/diameter fixed-point iteration.

    Attributes:
        flooding_velocity: Last flooding gas velocity [m/s] from the solve.
        column_result: Last diameter-solve payload (unit-tagged outputs).
        converged: True only when the relative area residual met tolerance.
        residual: Final relative area change (``inf`` when the solve stalled
            on a non-positive area).
        iterations: Number of fixed-point iterations actually performed.
        max_iterations: Declared iteration budget for this solve.
        tolerance: Relative area tolerance the residual is judged against.
    """

    flooding_velocity: float
    column_result: dict[str, Any]
    converged: bool
    residual: float
    iterations: int
    max_iterations: int
    tolerance: float


def _solve_flux_flooding_diameter(
    gas_flow_kg_hr: float,
    liquid_flow_kg_hr: float,
    gas_density: float,
    percent_of_flood: float,
    packing: Any,
    *,
    max_iterations: int = _FLUX_MAX_ITERATIONS,
    rel_tolerance: float = _FLUX_AREA_REL_TOL,
) -> _FluxSolution:
    """Iterate column area -> liquid flux -> flooding velocity -> diameter.

    The liquid mass flux is ``liquid_flow / (3600 * area)``, but the area is
    itself an output of the diameter solve, which depends on the flooding
    velocity, which depends on the flux. We therefore iterate to a fixed
    point so the flux used to size the column is self-consistent with the
    solved cross-sectional area (issue #3181), rather than silently assuming
    a 1 m2 basis.

    Returns a :class:`_FluxSolution` carrying the flooding velocity, the
    column payload and the convergence evidence (flag, residual, iterations).
    ``area`` is seeded at 1 m2; a non-positive solved area stops the iteration
    with ``converged=False`` and an infinite residual rather than presenting
    the stale seed as a solution.
    """
    from shared.python.sidekick.process_calculators.scrubber_calculator import (
        WATER_DENSITY,
        WATER_VISCOSITY,
        calculate_column_diameter,
        calculate_flooding_velocity,
    )

    area_m2 = _FLUX_AREA_SEED_M2
    flooding_velocity = 0.0
    column_result: dict[str, Any] = {}
    residual = math.inf
    converged = False
    iterations = 0

    for iteration in range(1, max_iterations + 1):
        iterations = iteration
        liquid_mass_flux = liquid_flow_kg_hr / (3600.0 * area_m2)  # kg/(m2.s)

        flooding_velocity = calculate_flooding_velocity(
            liquid_mass_flux=liquid_mass_flux,
            gas_density=gas_density,
            liquid_density=WATER_DENSITY,
            packing=packing,
            liquid_viscosity=WATER_VISCOSITY,
        )

        column_result = calculate_column_diameter(
            gas_flow_kg_hr=gas_flow_kg_hr,
            gas_density=gas_density,
            flooding_velocity=flooding_velocity,
            percent_of_flood=percent_of_flood,
        )

        new_area = _as_float(
            column_result.get("cross_section_m2", 0.0), "cross_section_m2"
        )
        if new_area <= 0.0:
            # Degenerate solve: no positive area exists, so the fixed point
            # cannot be satisfied. Report an infinite residual, not the seed.
            residual = math.inf
            break

        residual = abs(new_area - area_m2) / new_area
        area_m2 = new_area
        if residual <= rel_tolerance:
            converged = True
            break

    return _FluxSolution(
        flooding_velocity=flooding_velocity,
        column_result=column_result,
        converged=converged,
        residual=residual,
        iterations=iterations,
        max_iterations=max_iterations,
        tolerance=rel_tolerance,
    )


def _require_flux_convergence(solution: _FluxSolution) -> None:
    """Fail closed unless the fixed-point solve actually converged.

    The carried #6206 ruling is that a calculator may never report success
    without reading and verifying solver convergence. A converged flag, a
    finite residual and an iteration count within budget are all required.
    """
    if not solution.converged:
        raise HTTPException(
            status_code=422,
            detail=(
                "Scrubber flux solve did not converge: relative area residual "
                f"{solution.residual!r} after {solution.iterations} of "
                f"{solution.max_iterations} iterations"
            ),
        )
    if not math.isfinite(solution.residual):
        raise HTTPException(
            status_code=422,
            detail=f"Scrubber flux solve residual is not finite: {solution.residual!r}",
        )
    if solution.iterations > solution.max_iterations:
        raise HTTPException(
            status_code=422,
            detail=(
                "Scrubber flux solve exceeded its iteration budget: "
                f"{solution.iterations} > {solution.max_iterations}"
            ),
        )


@router.post("", response_model=ScrubberResponse)
def calculate_scrubber(request: ScrubberRequest) -> ScrubberResponse:
    """Calculate packed-bed scrubber column sizing and caustic requirements."""
    from shared.python.sidekick.process_calculators.scrubber_calculator import (
        PACKING_DATABASE,
        calculate_caustic_requirement,
        calculate_gas_density,
        calculate_gas_viscosity,
    )

    packing = PACKING_DATABASE.get(request.packing_type)
    if packing is None:
        available = ", ".join(sorted(PACKING_DATABASE.keys()))
        raise HTTPException(
            status_code=422,
            detail=f"Unknown packing type '{request.packing_type}'. Available: {available}",
        )

    try:
        gas_density = calculate_gas_density(
            request.gas_temperature_k,
            request.gas_pressure_pa,
            request.gas_molecular_weight,
        )
        # Attribute an overflowed density to its own field before the solve;
        # otherwise it only surfaces as a generic non-convergence (#6023).
        try:
            require_finite_outputs(
                {"gas_density_kg_m3": gas_density}, context="Scrubber"
            )
        except NonFiniteOutputError as exc:
            raise HTTPException(status_code=422, detail=exc.as_detail()) from exc
        # Gas viscosity calculated for reference but not directly needed by
        # the column-sizing functions called below.
        _ = calculate_gas_viscosity(
            request.gas_temperature_k, request.gas_molecular_weight
        )

        # Liquid mass flux depends on the (unknown) column cross-sectional
        # area: flux = liquid_flow / (3600 * area). Flooding velocity then
        # depends on the L/G flux ratio, and the solved diameter (hence area)
        # depends on the flooding velocity. Iterate area -> flux -> flooding
        # velocity -> diameter -> area to self-consistency so the flux used is
        # consistent with the solved diameter, instead of assuming a fixed
        # 1 m2 basis (issue #3181).
        solution = _solve_flux_flooding_diameter(
            gas_flow_kg_hr=request.gas_flow_kg_hr,
            liquid_flow_kg_hr=request.liquid_flow_kg_hr,
            gas_density=gas_density,
            percent_of_flood=request.percent_of_flood,
            packing=packing,
        )
        _require_flux_convergence(solution)
        flooding_velocity = solution.flooding_velocity
        column_result = solution.column_result

        caustic_result = calculate_caustic_requirement(
            acid_gas_removed=request.acid_gas_removed_kg_hr,
            caustic_concentration=request.caustic_concentration_pct,
        )
    except (ValueError, ZeroDivisionError, OverflowError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    sizing: dict[str, float] = {
        "gas_density_kg_m3": gas_density,
        "flooding_velocity_m_s": flooding_velocity,
        "design_velocity_m_s": _as_float(
            column_result.get("design_velocity_m_s", 0.0), "design_velocity_m_s"
        ),
        "column_diameter_m": _as_float(
            column_result.get("diameter_m", 0.0), "diameter_m"
        ),
        "column_diameter_ft": _as_float(
            column_result.get("diameter_ft", 0.0), "diameter_ft"
        ),
        "cross_section_m2": _as_float(
            column_result.get("cross_section_m2", 0.0), "cross_section_m2"
        ),
    }
    try:
        require_finite_outputs(
            {**sizing, "caustic_requirement": caustic_result}, context="Scrubber"
        )
    except NonFiniteOutputError as exc:
        raise HTTPException(status_code=422, detail=exc.as_detail()) from exc
    # Postcondition (#6206): positive flows cannot size a zero-velocity,
    # zero-diameter column; extreme finite inputs can underflow the
    # flooding solve to 0.0, which must fail closed, not publish HTTP 200.
    non_positive = sorted(name for name, value in sizing.items() if value <= 0)
    if non_positive:
        raise HTTPException(
            status_code=422,
            detail=f"Non-physical scrubber outputs: {', '.join(non_positive)}",
        )
    return build_contract_stage(
        ScrubberResponse,
        {
            "gas_density_kg_m3": sizing["gas_density_kg_m3"],
            "flooding_velocity_m_s": sizing["flooding_velocity_m_s"],
            "design_velocity_m_s": sizing["design_velocity_m_s"],
            "column_diameter_m": sizing["column_diameter_m"],
            "column_diameter_ft": sizing["column_diameter_ft"],
            "cross_section_m2": sizing["cross_section_m2"],
            "caustic_requirement": caustic_result,
        },
        stage="Scrubber column",
    )

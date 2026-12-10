"""Flare calculator router.  See issue #613."""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException

from ..contracts.flare import (
    FlareDesignOut,
    FlareRequest,
    FlareResponse,
    RadiationZonesOut,
)

router = APIRouter(prefix="/api/calc/flare", tags=["flare"])

_STRICTLY_POSITIVE_OUTPUTS = frozenset(
    {
        "height_m",
        "diameter_m",
        "exit_velocity_m_s",
        "heat_release_kw",
        "lethal_m",
        "damage_m",
        "safe_m",
        "comfort_m",
    }
)


def _is_non_physical(name: str, value: float) -> bool:
    """Return True when a finite output cannot describe a real flare."""
    if name in _STRICTLY_POSITIVE_OUTPUTS:
        return value <= 0
    if name == "radiation_intensity_kw_m2":
        return value < 0
    if name == "combustion_efficiency":
        return not 0.0 <= value <= 1.0
    return False


@router.post("", response_model=FlareResponse)
def calculate_flare(request: FlareRequest) -> FlareResponse:
    """Calculate flare size, radiation zones, and combustion efficiency."""
    from shared.python.sidekick.process_calculators import FlareCalculator

    calc = FlareCalculator()

    try:
        design = calc.calculate_flare_size(
            total_flow=request.total_flow_kg_hr,
            gas_composition=request.gas_composition,
            temperature=request.temperature_k,
            pressure=request.pressure_bar,
        )
        zones = calc.calculate_radiation_zones(design)
        efficiency = calc.calculate_combustion_efficiency(
            gas_composition=request.gas_composition,
            temperature=request.temperature_k,
            pressure=request.pressure_bar,
        )
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    values: dict[str, float] = {
        "height_m": design.height,
        "diameter_m": design.diameter,
        "exit_velocity_m_s": design.exit_velocity,
        "heat_release_kw": design.heat_release,
        "radiation_intensity_kw_m2": design.radiation_intensity,
        "combustion_efficiency": efficiency,
        **{f"{zone}_m": distance for zone, distance in zones.items()},
    }
    non_finite = sorted(
        name for name, value in values.items() if not math.isfinite(value)
    )
    if non_finite:
        raise HTTPException(
            status_code=422,
            detail=f"Non-finite flare outputs: {', '.join(non_finite)}",
        )
    non_physical = sorted(
        name for name, value in values.items() if _is_non_physical(name, value)
    )
    if non_physical:
        raise HTTPException(
            status_code=422,
            detail=f"Non-physical flare outputs: {', '.join(non_physical)}",
        )

    return FlareResponse(
        design=FlareDesignOut(
            height_m=design.height,
            diameter_m=design.diameter,
            exit_velocity_m_s=design.exit_velocity,
            heat_release_kw=design.heat_release,
            radiation_intensity_kw_m2=design.radiation_intensity,
        ),
        radiation_zones=RadiationZonesOut(
            lethal_m=zones["lethal"],
            damage_m=zones["damage"],
            safe_m=zones["safe"],
            comfort_m=zones["comfort"],
        ),
        combustion_efficiency=efficiency,
    )

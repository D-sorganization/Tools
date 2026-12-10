"""Temperature conversion router (epic #6019).

Reuses the canonical conversion helper from
``sidekick.calculators.conversion.core`` instead of duplicating the
Kelvin-pivot arithmetic.
"""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException

from shared.python.sidekick.calculators.conversion.core import convert_temperature

from ..contracts.temperature_conversion import (
    TemperatureConversionRequest,
    TemperatureConversionResponse,
)

router = APIRouter(
    prefix="/api/calc/temperature-conversion", tags=["temperature-conversion"]
)


@router.post("", response_model=TemperatureConversionResponse)
def convert_temperature_endpoint(
    request: TemperatureConversionRequest,
) -> TemperatureConversionResponse:
    """Convert a temperature between Kelvin, Celsius, Fahrenheit and Rankine."""
    try:
        result = convert_temperature(request.value, request.from_unit, request.to_unit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Postcondition (#6206): a finite input can overflow the float range during
    # conversion; fail closed instead of reporting success with a non-finite result.
    if not math.isfinite(result):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Conversion of {request.value} {request.from_unit} to "
                f"{request.to_unit} exceeds the finite numeric range"
            ),
        )

    return TemperatureConversionResponse(
        result=result,
        from_unit=request.from_unit,
        to_unit=request.to_unit,
    )

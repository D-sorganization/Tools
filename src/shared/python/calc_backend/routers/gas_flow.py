"""Gas flow conversion router (epic #6019).

SCFM, ACFM and Nm3/hr describe the same gas stream at different reference
states, so every conversion routes through SCFM at the requested standard
condition (``StandardCondition`` is the single source for those states).
"""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException

from shared.python.sidekick.calculators.conversion.core import (
    actual_to_standard_flow,
    scfm_to_standard_m3_per_hour,
    standard_m3_per_hour_to_scfm,
    standard_to_actual_flow,
)
from shared.python.sidekick.calculators.conversion.tables import (
    NORMAL_REFERENCE_CONDITION,
    StandardCondition,
)

from ..contracts.gas_flow import GasFlowConvertRequest, GasFlowConvertResponse

router = APIRouter(prefix="/api/calc/gas-flow", tags=["gas-flow"])


def _resolve_standard(name: str) -> StandardCondition:
    """Map a request string to a standard condition or fail closed."""
    try:
        return StandardCondition[name]
    except KeyError as exc:
        allowed = ", ".join(member.name for member in StandardCondition)
        raise HTTPException(
            status_code=422,
            detail=f"Unknown standard '{name}'. Must be one of: {allowed}",
        ) from exc


def _to_scfm(request: GasFlowConvertRequest, standard: StandardCondition) -> float:
    """Express the meter reading as SCFM at ``standard``."""
    if request.from_unit == "scfm":
        return request.value
    if request.from_unit == "acfm":
        return actual_to_standard_flow(
            request.value, request.temperature_k, request.pressure_pa, standard
        )
    return standard_m3_per_hour_to_scfm(
        request.value, NORMAL_REFERENCE_CONDITION, standard
    )


def _from_scfm(
    scfm: float,
    request: GasFlowConvertRequest,
    standard: StandardCondition,
) -> float:
    """Convert SCFM at ``standard`` into the requested meter unit."""
    if request.to_unit == "scfm":
        return scfm
    if request.to_unit == "acfm":
        return standard_to_actual_flow(
            scfm, request.temperature_k, request.pressure_pa, standard
        )
    return scfm_to_standard_m3_per_hour(scfm, standard, NORMAL_REFERENCE_CONDITION)


@router.post("", response_model=GasFlowConvertResponse)
def convert_gas_flow(request: GasFlowConvertRequest) -> GasFlowConvertResponse:
    """Convert a volumetric gas flow between SCFM, ACFM and Nm3/hr."""
    standard = _resolve_standard(request.standard)
    if request.from_unit == request.to_unit:
        result = request.value
    else:
        result = _from_scfm(_to_scfm(request, standard), request, standard)

    # Postcondition (#6206): a finite input can overflow the float range
    # during conversion; fail closed instead of reporting success.
    if not math.isfinite(result):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Conversion of {request.value} {request.from_unit} to "
                f"{request.to_unit} exceeds the finite numeric range"
            ),
        )

    return GasFlowConvertResponse(
        result=result,
        from_unit=request.from_unit,
        to_unit=request.to_unit,
    )

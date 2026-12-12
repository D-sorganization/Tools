"""REST/MCP adapter for the heat-exchanger LMTD calculator (Tools #6019)."""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException

from ..contracts.base import NonFiniteOutputError, require_finite_outputs
from ..contracts.heat_exchanger_lmtd import (
    AreaQuantity,
    HeatDutyQuantity,
    HeatExchangerLmtdRequest,
    HeatExchangerLmtdResponse,
    TemperatureDifferenceQuantity,
)

router = APIRouter(prefix="/api/calc/heat-exchanger-lmtd", tags=["heat-exchanger-lmtd"])

# Relative approach equality below which the L'Hopital limit applies
# (spec TC-EDGE-NONFINITE-004).
_EQUAL_APPROACH_RTOL = 1e-9


def _lmtd(delta_t_1: float, delta_t_2: float) -> float:
    """Log-mean temperature difference, with the equal-approach limit."""
    scale = max(abs(delta_t_1), abs(delta_t_2))
    if abs(delta_t_1 - delta_t_2) <= _EQUAL_APPROACH_RTOL * scale:
        return delta_t_1
    return (delta_t_2 - delta_t_1) / math.log(delta_t_2 / delta_t_1)


@router.post("", response_model=HeatExchangerLmtdResponse)
def calculate_heat_exchanger_lmtd(
    request: HeatExchangerLmtdRequest,
) -> HeatExchangerLmtdResponse:
    """Duty, LMTD and required area for a shell-and-tube style exchanger.

    Preconditions: positive flow/cp/U and a cooling hot stream.
    Postconditions: finite non-negative outputs, or HTTP 422 on a
    thermodynamic temperature crossover (either approach <= 0), which
    would otherwise make ln(delta_t_2/delta_t_1) NaN.
    """
    mass_flow = request.hot_mass_flow.to_si()
    specific_heat = request.hot_cp.to_si()
    overall_u = request.overall_u.to_si()
    hot_delta = request.t_hot_in.to_si() - request.t_hot_out.to_si()
    delta_t_1, delta_t_2 = request.approaches_k()
    if mass_flow <= 0 or specific_heat <= 0 or overall_u <= 0:
        raise HTTPException(
            status_code=422,
            detail="hot_mass_flow, hot_cp and overall_u must be positive",
        )
    if hot_delta <= 0:
        raise HTTPException(
            status_code=422,
            detail="hot stream must cool: t_hot_in must exceed t_hot_out",
        )
    if delta_t_1 <= 0 or delta_t_2 <= 0:
        raise HTTPException(
            status_code=422,
            detail=(
                "ERR_THERMODYNAMIC_TEMPERATURE_CROSSOVER: temperature crossover "
                f"(delta_t_1={delta_t_1:g} K, delta_t_2={delta_t_2:g} K); "
                "both approaches must be > 0"
            ),
        )
    heat_duty = mass_flow * specific_heat * hot_delta
    lmtd = _lmtd(delta_t_1, delta_t_2)
    if lmtd <= 0:  # DbC: positive approaches imply a positive LMTD.
        raise HTTPException(status_code=422, detail="non-positive LMTD")
    required_area = heat_duty / (overall_u * request.correction_factor_f * lmtd)
    try:
        require_finite_outputs(
            {
                "heat_duty": heat_duty,
                "lmtd": lmtd,
                "required_area": required_area,
            },
            context="Heat exchanger LMTD",
        )
    except NonFiniteOutputError as exc:
        raise HTTPException(status_code=422, detail=exc.as_detail()) from exc
    # Postcondition (#6206): positive flow/cp/U and a cooling hot stream
    # cannot underflow to a zero heat duty or a zero required area; a
    # zero-area exchanger for a positive duty is degenerate, not a result.
    degenerate = sorted(
        name
        for name, value in (
            ("heat_duty", heat_duty),
            ("required_area", required_area),
        )
        if value <= 0
    )
    if degenerate:
        raise HTTPException(
            status_code=422,
            detail=f"Non-physical heat-exchanger outputs: {', '.join(degenerate)}",
        )
    return HeatExchangerLmtdResponse(
        heat_duty=HeatDutyQuantity(value=heat_duty),
        delta_t_1=TemperatureDifferenceQuantity(value=delta_t_1),
        delta_t_2=TemperatureDifferenceQuantity(value=delta_t_2),
        lmtd=TemperatureDifferenceQuantity(value=lmtd),
        required_area=AreaQuantity(value=required_area),
    )

"""Baghouse calculator router.  See issue #613."""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException

from ..contracts.baghouse import BaghouseRequest, BaghouseResponse

router = APIRouter(prefix="/api/calc/baghouse", tags=["baghouse"])


def _fill_time_or_none(value: float, removed_rate: float) -> float | None:
    """Publish a drum fill time, or None when no solids are removed (#6206).

    Postcondition: a positive removed rate always yields a finite fill
    time here; the caller guards that case and fails closed (422) on
    overflow. Only an exactly zero removed rate maps the engine's
    ``inf`` ("never fills") to None.
    """
    if removed_rate == 0.0:
        if not math.isinf(value):
            raise ValueError("zero removed rate must mean never fills")
        return None
    return value


@router.post("", response_model=BaghouseResponse)
def calculate_baghouse(request: BaghouseRequest) -> BaghouseResponse:
    """Calculate baghouse filter performance."""
    from shared.python.sidekick.process_calculators import BaghouseCalculator

    calc = BaghouseCalculator()

    try:
        result = calc.calculate(
            gas_flow_kg_s=request.gas_flow_kg_s,
            inlet_temp_k=request.inlet_temp_k,
            pressure_pa=request.pressure_pa,
            composition=request.composition,
            solid_carbon_in_kg_hr=request.solid_carbon_in_kg_hr,
            ash_in_kg_hr=request.ash_in_kg_hr,
            carbon_removal_efficiency=request.carbon_removal_efficiency,
            ash_removal_efficiency=request.ash_removal_efficiency,
            heat_loss_w=request.heat_loss_w,
            drum_volume_m3=request.drum_volume_m3,
            solid_density_kg_m3=request.solid_density_kg_m3,
            bag_area_ft2=request.bag_area_ft2,
        )
    except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Fill times from an exactly zero removed rate are the engine's
    # legitimate inf ("never fills") and publish as null; a positive rate
    # whose fill time overflowed stays in the guard and fails closed.
    fill_time_values: dict[str, float] = {}
    if result.total_solids_removed_rate > 0:
        fill_time_values["drum_fill_time_hours"] = result.drum_fill_time_hours
        fill_time_values["drum_fill_time_days"] = result.drum_fill_time_days
    if result.carbon_removed_rate > 0:
        fill_time_values["carbon_only_fill_time_hours"] = (
            result.carbon_only_fill_time_hours
        )
    if result.ash_removed_rate > 0:
        fill_time_values["ash_only_fill_time_hours"] = result.ash_only_fill_time_hours

    values: dict[str, float] = {
        "carbon_removed_rate_kg_hr": result.carbon_removed_rate,
        "ash_removed_rate_kg_hr": result.ash_removed_rate,
        "total_solids_removed_rate_kg_hr": result.total_solids_removed_rate,
        **fill_time_values,
        "clean_gas_flow_rate_kg_hr": result.clean_gas_flow_rate,
        "flow_acfm": result.flow_acfm,
        "flow_scfm": result.flow_scfm,
        "air_to_cloth_ratio": result.air_to_cloth_ratio,
        "outlet_temperature_c": result.outlet_temperature_c,
        **{
            f"ash_stream_composition.{key}": value
            for key, value in result.ash_stream_composition.items()
        },
        **{
            f"removal_efficiency.{key}": value
            for key, value in result.removal_efficiency.items()
        },
    }
    non_finite = sorted(
        name for name, value in values.items() if not math.isfinite(value)
    )
    if non_finite:
        raise HTTPException(
            status_code=422,
            detail=f"Non-finite baghouse outputs: {', '.join(non_finite)}",
        )

    try:
        drum_fill_time_hours = _fill_time_or_none(
            result.drum_fill_time_hours, result.total_solids_removed_rate
        )
        drum_fill_time_days = _fill_time_or_none(
            result.drum_fill_time_days, result.total_solids_removed_rate
        )
        carbon_only_fill_time_hours = _fill_time_or_none(
            result.carbon_only_fill_time_hours, result.carbon_removed_rate
        )
        ash_only_fill_time_hours = _fill_time_or_none(
            result.ash_only_fill_time_hours, result.ash_removed_rate
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return BaghouseResponse(
        carbon_removed_rate_kg_hr=result.carbon_removed_rate,
        ash_removed_rate_kg_hr=result.ash_removed_rate,
        total_solids_removed_rate_kg_hr=result.total_solids_removed_rate,
        drum_fill_time_hours=drum_fill_time_hours,
        drum_fill_time_days=drum_fill_time_days,
        carbon_only_fill_time_hours=carbon_only_fill_time_hours,
        ash_only_fill_time_hours=ash_only_fill_time_hours,
        clean_gas_flow_rate_kg_hr=result.clean_gas_flow_rate,
        flow_acfm=result.flow_acfm,
        flow_scfm=result.flow_scfm,
        air_to_cloth_ratio=result.air_to_cloth_ratio,
        outlet_temperature_c=result.outlet_temperature_c,
        ash_stream_composition=result.ash_stream_composition,
        removal_efficiency=result.removal_efficiency,
    )

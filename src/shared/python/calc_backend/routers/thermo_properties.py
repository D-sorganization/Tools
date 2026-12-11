"""REST adapter for the ideal-gas mixture property calculator."""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException

from shared.python.sidekick.calculators.thermo.thermo_properties import (
    ThermoPropertiesCalculator,
    ThermoResult,
)

from ..contracts.thermo_properties import (
    ThermoPropertiesRequest,
    ThermoPropertiesResponse,
)

router = APIRouter(prefix="/api/calc/thermo-properties", tags=["thermo-properties"])

_CELSIUS_OFFSET = 273.15
_KPA_TO_PA = 1000.0
_STATE_TOLERANCE = 1e-9


def _matches(actual: float, expected: float) -> bool:
    scale = max(1.0, abs(expected))
    return abs(actual - expected) <= _STATE_TOLERANCE * scale


_NUMERIC_RESULT_FIELDS = (
    "temperature_k",
    "pressure_pa",
    "molecular_weight_g_mol",
    "molar_volume_m3_mol",
    "density_kg_m3",
    "enthalpy_j_mol",
    "entropy_j_molk",
    "gibbs_energy_j_mol",
    "cp_j_molk",
    "cv_j_molk",
    "gamma",
)


def _reject_non_finite_state(raw: ThermoResult) -> None:
    """Postcondition: every engine output is finite before projection.

    Extreme finite inputs can overflow the engine into inf/NaN outputs;
    those are a client-visible 422 (ValueError), never a 500 from the
    finite-only response contract.
    """
    for field_name in _NUMERIC_RESULT_FIELDS:
        if not math.isfinite(getattr(raw, field_name)):
            raise ValueError(f"engine returned non-finite {field_name}")


def _reject_inconsistent_state(
    request: ThermoPropertiesRequest, raw: ThermoResult
) -> None:
    """Postcondition: finite outputs, and reported T, P, and G match H - TS."""
    _reject_non_finite_state(raw)
    expected_temperature = request.temperature_c + _CELSIUS_OFFSET
    expected_pressure = request.pressure_kpa * _KPA_TO_PA
    gibbs = raw.enthalpy_j_mol - raw.temperature_k * raw.entropy_j_molk
    if not _matches(raw.temperature_k, expected_temperature):
        raise RuntimeError("temperature does not match the request")
    if not _matches(raw.pressure_pa, expected_pressure):
        raise RuntimeError("pressure does not match the request")
    if not _matches(raw.gibbs_energy_j_mol, gibbs):
        raise RuntimeError("Gibbs energy is not H - TS")
    if raw.database_used != "ideal_gas":
        raise RuntimeError("property model is not the ideal-gas table")


def _response(request: ThermoPropertiesRequest) -> ThermoPropertiesResponse:
    raw = ThermoPropertiesCalculator().calculate(
        temperature_c=request.temperature_c,
        pressure_kpa=request.pressure_kpa,
        composition=request.composition,
    )
    _reject_inconsistent_state(request, raw)
    return ThermoPropertiesResponse(
        temperature_k=raw.temperature_k,
        pressure_pa=raw.pressure_pa,
        molecular_weight_g_mol=raw.molecular_weight_g_mol,
        molar_volume_m3_mol=raw.molar_volume_m3_mol,
        density_kg_m3=raw.density_kg_m3,
        enthalpy_j_mol=raw.enthalpy_j_mol,
        entropy_j_molk=raw.entropy_j_molk,
        gibbs_energy_j_mol=raw.gibbs_energy_j_mol,
        cp_j_molk=raw.cp_j_molk,
        cv_j_molk=raw.cv_j_molk,
        gamma=raw.gamma,
        database_used="ideal_gas",
    )


@router.post("", response_model=ThermoPropertiesResponse)
def calculate_thermo_properties(
    request: ThermoPropertiesRequest,
) -> ThermoPropertiesResponse:
    """Evaluate constant-Cp ideal-gas mixture properties.

    Preconditions: temperature above absolute zero, positive pressure, and a
    non-empty composition of known species with non-negative fractions.
    Postcondition: finite density and gamma, or HTTP 422 when the engine
    rejects the mixture.
    """
    try:
        return _response(request)
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

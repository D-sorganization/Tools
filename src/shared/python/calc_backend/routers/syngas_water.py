"""Syngas water calculator router.  See issue #608."""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException

from shared.python.lifecycle import LifecycleStatus

from ..contracts.syngas_water import (
    CondensationRiskOut,
    SyngasCalculationStatus,
    SyngasNumericalFailureError,
    SyngasWaterRequest,
    SyngasWaterResponse,
    WaterContentOut,
)

router = APIRouter(prefix="/api/calc/syngas-water", tags=["syngas-water"])


def _require_finite(v: float, field_name: str = "") -> float:
    """Validate that a value is finite, raising SyngasNumericalFailureError if not."""
    if not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
        val = float(v) if isinstance(v, (int, float)) else float("nan")
        raise SyngasNumericalFailureError(field_name, val)
    return float(v)


_sanitize = _require_finite

#: Preset names accepted by ``SyngasWaterCalculator`` (``SYNGAS_PRESETS``).
COMPOSITION_KEYS: frozenset[str] = frozenset(
    {
        "typical_syngas",
        "biomass_syngas",
        "coal_syngas",
        "natural_gas_reforming",
        "custom",
    }
)
#: Vapor-pressure correlations accepted by ``calculate_vapor_pressure``.
METHODS: frozenset[str] = frozenset({"auto", "antoine", "buck", "iapws", "magnus"})

#: Magnus fit validity window in degC: characterised for liquid water between
#: freezing and boiling.  Local to the router so the boundary check does not
#: widen the frozen sidekick constants API.
MAGNUS_MIN_TEMPERATURE_C: float = 0.0
MAGNUS_MAX_TEMPERATURE_C: float = 100.0

#: Buck (1981) above-freezing validity window in degC.  The
#: ``BUCK_ABOVE_FREEZING_*`` constants in ``constants.py`` are sourced from
#: Buck, A.L. (1981) "New Equations for Computing Vapor Pressure", whose
#: over-water equation is characterised for liquid water from 0 C to 100 C;
#: the ``water_vapor_pressure`` contract states the same window.  Beyond it
#: the curve drifts far from IAPWS-IF97 (-31% at 374 C, issue #6439).
#: Explicit ``method="buck"`` below 0 C is refused to match that 0-100 C
#: liquid-water contract even though ``_buck_equation`` also contains an
#: internal over-ice branch (``WATER_VAPOR_A..D``), which ``auto`` uses
#: between -20 C and 0 C.
BUCK_MIN_TEMPERATURE_C: float = 0.0
BUCK_MAX_TEMPERATURE_C: float = 100.0

#: Antoine validity window in degC for the coefficients the syngas
#: calculator uses (``ANTOINE_WATER_A/B/C``), documented in ``constants.py``
#: as "Valid range: 1°C to 100°C" (the separate high-temperature Antoine set
#: for 100-374 C is not used by this calculator).
ANTOINE_MIN_TEMPERATURE_C: float = 1.0
ANTOINE_MAX_TEMPERATURE_C: float = 100.0

#: Auto-select validity window in degC: ``SyngasWaterCalculator`` routes
#: ``-20 <= T < 0`` to Buck over-ice (``WATER_VAPOR_A..D``, Buck 1981),
#: ``0 <= T <= 100`` to Magnus, and ``100 < T <= WATER_VAPOR_SCHEMA_MAX_C``
#: (374.0 C in ``constants.py``) to IAPWS-IF97.  Outside ``[-20, 374]`` C it
#: previously fell through to the 1-100 C Antoine fit.
AUTO_MIN_TEMPERATURE_C: float = -20.0
AUTO_MAX_TEMPERATURE_C: float = 374.0

#: Temperature validity window (min C, max C) of vapor-pressure methods
#: whose underlying correlations are bounded inside the request schema range.
METHOD_TEMPERATURE_RANGES: dict[str, tuple[float, float]] = {
    "auto": (AUTO_MIN_TEMPERATURE_C, AUTO_MAX_TEMPERATURE_C),
    "magnus": (MAGNUS_MIN_TEMPERATURE_C, MAGNUS_MAX_TEMPERATURE_C),
    "buck": (BUCK_MIN_TEMPERATURE_C, BUCK_MAX_TEMPERATURE_C),
    "antoine": (ANTOINE_MIN_TEMPERATURE_C, ANTOINE_MAX_TEMPERATURE_C),
}


def _require_known(field_name: str, value: str, allowed: frozenset[str]) -> None:
    """Fail closed on an unknown option instead of silently substituting a default."""
    if value not in allowed:
        raise HTTPException(
            status_code=422,
            detail={
                "status": LifecycleStatus.FAILED.name,
                "code": "UNKNOWN_OPTION",
                "field": field_name,
                "message": (f"{field_name}={value!r} is not one of {sorted(allowed)}"),
            },
        )


def _require_method_window(method: str, temperature_c: float) -> None:
    """Reject a method evaluated outside its correlation validity window."""
    window = METHOD_TEMPERATURE_RANGES.get(method)
    if window is None:
        return
    min_c, max_c = window
    if not min_c <= temperature_c <= max_c:
        raise HTTPException(
            status_code=422,
            detail={
                "status": LifecycleStatus.FAILED.name,
                "code": "METHOD_OUT_OF_RANGE",
                "field": "temperature_c",
                "message": (
                    f"method={method!r} is valid from {min_c:g} C to {max_c:g} C, "
                    f"got {temperature_c:g} C"
                ),
            },
        )


@router.post("", response_model=SyngasWaterResponse)
def calculate_syngas_water(request: SyngasWaterRequest) -> SyngasWaterResponse:
    """Calculate water content and condensation risk in syngas."""
    _require_known("composition_key", request.composition_key, COMPOSITION_KEYS)
    _require_known("method", request.method, METHODS)
    _require_method_window(request.method, request.temperature_c)
    try:
        try:
            from shared.python.sidekick.process_calculators import (
                syngas_water_calculator as _swc,
            )

            calculator = _swc.SyngasWaterCalculator()
            result = calculator.calculate_water_content(
                request.temperature_c,
                request.pressure_bar,
                request.composition_key,
                request.method,
            )
            risk = _swc.estimate_condensation_risk(
                request.temperature_c, request.pressure_bar
            )
        except ImportError:
            return _fallback_calculate(request)

        # Postcondition (#6206): a total pressure at or below the water
        # saturation pressure at the gas temperature clamps the engine's
        # water mole fraction to 1.0 (pure steam, not syngas). That is a
        # degenerate boundary result, so fail closed instead of publishing
        # a pure-steam "syngas" composition.
        if result.mole_fraction_water >= 1.0:
            raise HTTPException(
                status_code=422,
                detail={
                    "status": LifecycleStatus.FAILED.name,
                    "code": "PRESSURE_BELOW_SATURATION",
                    "field": "pressure_bar",
                    "message": (
                        "pressure_bar must exceed the water saturation "
                        f"pressure at {request.temperature_c:g} C; "
                        f"got {request.pressure_bar:g} bar"
                    ),
                },
            )
        _s = _sanitize
        r = result
        return SyngasWaterResponse(
            status=SyngasCalculationStatus.SUCCEEDED,
            water_content=WaterContentOut(
                mole_fraction_water=_s(r.mole_fraction_water, "mole_fraction_water"),
                water_content_mg_per_nm3=_s(
                    r.water_content_mg_per_nm3, "water_content_mg_per_nm3"
                ),
                water_content_ppmv=_s(r.water_content_ppmv, "water_content_ppmv"),
                water_content_g_per_m3=_s(
                    r.water_content_g_per_m3, "water_content_g_per_m3"
                ),
                water_content_lb_per_mmscf=_s(
                    r.water_content_lb_per_mmscf, "water_content_lb_per_mmscf"
                ),
                vapor_pressure_bar=_s(r.vapor_pressure_bar, "vapor_pressure_bar"),
                dew_point_c=_s(r.dew_point_c, "dew_point_c"),
                standard_basis=getattr(r, "standard_basis", "60F_14.696psia"),
            ),
            risk_assessment=CondensationRiskOut(
                temperature_margin_c=_s(
                    float(risk["temperature_margin_c"]), "temperature_margin_c"
                ),
                condensation_risk=str(risk["condensation_risk"]),
                recommended_temperature_c=_s(
                    float(risk["recommended_temperature_c"]),
                    "recommended_temperature_c",
                ),
            ),
        )
    except SyngasNumericalFailureError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "status": exc.status.value,
                "code": "NON_FINITE_OUTPUT",
                "field": exc.field_name,
                "message": str(exc),
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "status": LifecycleStatus.FAILED.name,
                "code": "CALCULATION_DOMAIN_ERROR",
                "message": str(exc),
            },
        ) from exc


def _fallback_calculate(request: SyngasWaterRequest) -> SyngasWaterResponse:
    """Basic fallback when full calculator is not available.

    All physical constants are imported from the canonical shared modules so
    the fallback path cannot silently drift from the authoritative values
    (issue #3678).  The Antoine vapor-pressure and inverse-dewpoint formulas
    delegate to the shared :mod:`water_vapor_pressure` kernel.
    """
    from shared.python.sidekick.process_calculators.constants import (
        ANTOINE_WATER_A,
        ANTOINE_WATER_B,
        ANTOINE_WATER_C,
        CELSIUS_TO_KELVIN_OFFSET,
        MW_WATER_GMOL,
    )
    from shared.python.sidekick.process_calculators.syngas_water_calculator import (
        water_content_units,
    )
    from shared.python.sidekick.process_calculators.water_vapor_pressure import (
        antoine_pressure_pa,
        antoine_temperature_c,
    )

    A, B, C = ANTOINE_WATER_A, ANTOINE_WATER_B, ANTOINE_WATER_C
    c_to_k = CELSIUS_TO_KELVIN_OFFSET
    mw_water_g_mol = MW_WATER_GMOL

    # Antoine equation for water vapor pressure (shared kernel returns Pa).
    vp_bar = antoine_pressure_pa(A, B, C, request.temperature_c) / 1e5

    # Simple water mole fraction from composition preset
    water_pct_map = {
        "typical_syngas": 10.0,
        "biomass_syngas": 20.0,
        "coal_syngas": 5.0,
        "natural_gas_reforming": 30.0,
    }
    water_pct = water_pct_map.get(request.composition_key, 10.0)
    mole_frac = min(water_pct / 100.0, vp_bar / request.pressure_bar)

    t_k = request.temperature_c + c_to_k
    p_pa = request.pressure_bar * 1e5
    units = water_content_units(
        y_water=mole_frac,
        p_pa=p_pa,
        t_k=t_k,
        mw_water=mw_water_g_mol,
    )

    # Dew point via inverse Antoine (shared kernel takes Pa).
    pp = mole_frac * request.pressure_bar
    dew_c = antoine_temperature_c(A, B, C, max(pp * 1e5, 1e-10)) if pp > 0 else -c_to_k

    margin = request.temperature_c - dew_c
    if margin < 0:
        risk_str = "Critical - Condensation Occurring"
    elif margin < 5:
        risk_str = "High"
    elif margin < 15:
        risk_str = "Medium"
    else:
        risk_str = "Low"

    _s = _sanitize
    return SyngasWaterResponse(
        status=SyngasCalculationStatus.SUCCEEDED,
        water_content=WaterContentOut(
            mole_fraction_water=_s(mole_frac, "mole_fraction_water"),
            water_content_mg_per_nm3=_s(units.mg_nm3, "water_content_mg_per_nm3"),
            water_content_ppmv=_s(units.ppmv, "water_content_ppmv"),
            water_content_g_per_m3=_s(units.g_m3, "water_content_g_per_m3"),
            water_content_lb_per_mmscf=_s(units.lb_mmscf, "water_content_lb_per_mmscf"),
            vapor_pressure_bar=_s(vp_bar, "vapor_pressure_bar"),
            dew_point_c=_s(dew_c, "dew_point_c"),
            standard_basis=units.standard_basis,
        ),
        risk_assessment=CondensationRiskOut(
            temperature_margin_c=_s(margin, "temperature_margin_c"),
            condensation_risk=risk_str,
            recommended_temperature_c=_s(dew_c + 15, "recommended_temperature_c"),
        ),
    )

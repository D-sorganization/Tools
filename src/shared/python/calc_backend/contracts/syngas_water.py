# ruff: noqa: E501
"""Pydantic contracts for syngas water calculator endpoints.  See issue #608."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import Field, field_validator

from .base import FiniteRequest, FiniteResponse


class SyngasCalculationStatus(StrEnum):
    """Status for syngas water calculation."""

    SUCCEEDED = "SUCCEEDED"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"


class SyngasNumericalFailureError(ValueError):
    """Raised when a syngas calculation produces a non-finite numerical result."""

    def __init__(
        self,
        field_name: str = "",
        value: float = float("nan"),
        message: str | None = None,
    ) -> None:
        self.status = SyngasCalculationStatus.NUMERICAL_FAILURE
        self.field_name = field_name
        self.value = value
        default_msg = (
            f"Calculated {field_name} is non-finite: {value}"
            if field_name
            else f"Non-finite value: {value}"
        )
        super().__init__(message or default_msg)


class SyngasWaterRequest(FiniteRequest):
    """Request model for syngas water content calculation."""

    temperature_c: float = Field(..., ge=-50, le=400, description="Gas temperature [C]")
    pressure_bar: float = Field(..., gt=0, le=500, description="System pressure [bar]")
    composition_key: str = Field(
        default="typical_syngas",
        description="Composition preset key: typical_syngas, biomass_syngas, coal_syngas, natural_gas_reforming",
    )
    method: str = Field(
        default="auto",
        description="Vapor pressure method: auto, antoine, buck, iapws, magnus",
    )

    @field_validator("temperature_c", mode="before")
    @classmethod
    def _reject_bool_temperature(cls, value: Any) -> Any:
        """Reject booleans: ``True`` would otherwise coerce to 1.0 C (#6439)."""
        if isinstance(value, bool):
            raise ValueError("temperature_c must be a number, not a boolean")
        return value


class WaterContentOut(FiniteResponse):
    """Calculated water content values."""

    mole_fraction_water: float
    water_content_mg_per_nm3: float
    water_content_ppmv: float
    water_content_g_per_m3: float
    water_content_lb_per_mmscf: float
    vapor_pressure_bar: float
    dew_point_c: float
    standard_basis: str = "60F_14.696psia"


class CondensationRiskOut(FiniteResponse):
    """Condensation risk assessment."""

    temperature_margin_c: float
    condensation_risk: str
    recommended_temperature_c: float


class SyngasWaterResponse(FiniteResponse):
    """Response model for syngas water calculation."""

    status: SyngasCalculationStatus = SyngasCalculationStatus.SUCCEEDED
    water_content: WaterContentOut
    risk_assessment: CondensationRiskOut

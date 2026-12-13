"""Pydantic contracts for gas flow conversion (epic #6019)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import FiniteRequest, FiniteResponse

GasFlowUnit = Literal["scfm", "acfm", "nm3_per_hour"]


class GasFlowConvertRequest(FiniteRequest):
    """Request model for standard/actual gas flow conversion."""

    value: float = Field(..., description="Volumetric flow value to convert")
    from_unit: GasFlowUnit = Field(..., description="Source unit")
    to_unit: GasFlowUnit = Field(..., description="Target unit")
    temperature_k: float = Field(
        ..., gt=0, description="Actual gas temperature at the meter [K]"
    )
    pressure_pa: float = Field(
        ..., gt=0, description="Actual gas pressure at the meter [Pa]"
    )
    standard: str = Field(
        default="SCFM_60F",
        description="StandardCondition name that defines the SCFM basis",
    )


class GasFlowConvertResponse(FiniteResponse):
    """Response model for gas flow conversion."""

    result: float = Field(description="Converted volumetric flow")
    from_unit: str = Field(description="Source unit")
    to_unit: str = Field(description="Target unit")

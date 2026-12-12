"""Pydantic contracts for temperature conversion (epic #6019)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import FiniteRequest, FiniteResponse

TemperatureUnit = Literal["K", "C", "F", "R"]


class TemperatureConversionRequest(FiniteRequest):
    """Request model for temperature unit conversion."""

    value: float = Field(..., description="Temperature value to convert")
    from_unit: TemperatureUnit = Field(..., description="Source unit")
    to_unit: TemperatureUnit = Field(..., description="Target unit")


class TemperatureConversionResponse(FiniteResponse):
    """Response model for temperature unit conversion."""

    result: float = Field(description="Converted temperature")
    unit: str = Field(description="Unit of the converted result (same as to_unit)")

"""Pydantic contracts for temperature conversion (epic #6019)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .base import FiniteRequest

TemperatureUnit = Literal["K", "C", "F", "R"]


class TemperatureConversionRequest(FiniteRequest):
    """Request model for temperature unit conversion."""

    value: float = Field(..., description="Temperature value to convert")
    from_unit: TemperatureUnit = Field(
        ..., description="Source unit: 'K', 'C', 'F' or 'R'"
    )
    to_unit: TemperatureUnit = Field(
        ..., description="Target unit: 'K', 'C', 'F' or 'R'"
    )


class TemperatureConversionResponse(BaseModel):
    """Response model for temperature unit conversion."""

    result: float = Field(description="Converted temperature")
    from_unit: str
    to_unit: str

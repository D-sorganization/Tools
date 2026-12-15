"""Temperature and pressure unit converters for the pressure drop calculator.

This module provides unit-conversion helpers that are used internally by
pressure_drop_interface.py and may be imported directly by callers that only
need unit conversion utilities.
"""

from __future__ import annotations

from ...calculators.conversion.core import convert_pressure as _guarded_convert_pressure

__all__ = [
    "annotations",
]


def convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    """Convert temperature between units."""
    if value is None:
        raise ValueError("value must be provided")
    from_unit = from_unit.upper()
    to_unit = to_unit.upper()

    # Convert to Kelvin first
    if from_unit == "K":
        temp_k = value
    elif from_unit == "C":
        temp_k = value + 273.15
    elif from_unit == "F":
        temp_k = (value - 32) * 5 / 9 + 273.15
    else:
        raise ValueError(f"Unknown temperature unit: {from_unit}")

    # Convert from Kelvin to target
    if to_unit == "K":
        return temp_k
    if to_unit == "C":
        return temp_k - 273.15
    if to_unit == "F":
        return (temp_k - 273.15) * 9 / 5 + 32
    raise ValueError(f"Unknown temperature unit: {to_unit}")


def convert_pressure(
    value: float,
    from_unit: str,
    to_unit: str,
    *,
    atmospheric_pressure_pa: float | None = None,
) -> float:
    """Convert pressure between units, keeping gauge and absolute distinct.

    Gauge units (psig, barg, kPag) are never silently treated as absolute;
    crossing between the bases requires ``atmospheric_pressure_pa``.
    """
    return _guarded_convert_pressure(
        value, from_unit, to_unit, atmospheric_pressure_pa=atmospheric_pressure_pa
    )


# Backward compatibility aliases for existing tests/callers
_convert_temperature = convert_temperature
_convert_pressure = convert_pressure

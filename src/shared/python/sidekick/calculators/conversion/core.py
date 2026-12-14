# ruff: noqa: E501
"""Functional helpers for unit conversion routines.

These helpers are intentionally stateless so that conversion math can be reused outside of
the service class and tested independently.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType

from ...utils.unit_constants import (
    BAR_TO_PASCAL,
    CELSIUS_OFFSET,
    KILOPASCAL_TO_PASCAL,
    PSI_TO_PASCAL,
    RANKINE_RATIO,
    SCFM_TO_CU_METER_PER_HOUR_AT_60F,
)
from .tables import ANGULAR_VELOCITY_FACTORS, PRESSURE_FACTORS, StandardCondition

__all__ = [
    "DimensionMismatchError",
    "PressureBasis",
    "PressureBasisError",
    "actual_to_standard_flow",
    "convert_angle",
    "convert_angular_velocity",
    "convert_pressure",
    "convert_temperature",
    "convert_via_table",
    "pressure_basis",
    "scfm_to_standard_m3_per_hour",
    "standard_m3_per_hour_to_scfm",
    "standard_to_actual_flow",
]


def _require_positive_finite(value: float, name: str) -> None:
    """Validate physical scalar inputs used in flow conversions."""
    if not math.isfinite(value) or value <= 0:
        msg = f"{name} must be positive and finite, got {value}"
        raise ValueError(msg)


def convert_via_table(
    value: float, from_unit: str, to_unit: str, table: Mapping[str, float]
) -> float:
    """Convert using a base-unit lookup table."""

    if value is None:
        raise ValueError("value must be provided")
    if from_unit == to_unit:
        return value
    if from_unit not in table:
        raise ValueError(f"Unknown source unit: {from_unit}")
    if to_unit not in table:
        raise ValueError(f"Unknown target unit: {to_unit}")
    base_value = value * table[from_unit]
    return base_value / table[to_unit]


def convert_temperature(value: float, from_unit: str, to_unit: str) -> float:
    """Perform temperature conversions via Kelvin as the pivot scale."""

    if from_unit == to_unit:
        return value

    if not math.isfinite(value):
        raise ValueError(f"temperature value must be finite, got {value}")

    if from_unit == "K":
        kelvin = value
    elif from_unit == "C":
        kelvin = value + CELSIUS_OFFSET
    elif from_unit == "F":
        kelvin = (value - 32.0) * 5.0 / 9.0 + CELSIUS_OFFSET
    elif from_unit == "R":
        kelvin = value * RANKINE_RATIO
    else:
        msg = f"Unknown temperature unit: {from_unit}"
        raise ValueError(msg)

    if to_unit == "K":
        return kelvin
    if to_unit == "C":
        return kelvin - CELSIUS_OFFSET
    if to_unit == "F":
        return (kelvin - CELSIUS_OFFSET) * 9.0 / 5.0 + 32.0
    if to_unit == "R":
        return kelvin / RANKINE_RATIO

    msg = f"Unknown temperature unit: {to_unit}"
    raise ValueError(msg)


def standard_to_actual_flow(
    scfm_value: float,
    temperature_k: float,
    pressure_pa: float,
    standard: StandardCondition,
) -> float:
    """Translate a standard volumetric flow in SCFM to ACFM at the given conditions."""
    if scfm_value is None:
        raise ValueError("scfm_value must be provided")
    _require_positive_finite(temperature_k, "temperature_k")
    _require_positive_finite(pressure_pa, "pressure_pa")
    std_temp, std_pressure_pa, _ = standard.value
    return scfm_value * (std_pressure_pa / pressure_pa) * (temperature_k / std_temp)


def actual_to_standard_flow(
    acfm_value: float,
    temperature_k: float,
    pressure_pa: float,
    standard: StandardCondition,
) -> float:
    """Translate an actual volumetric flow in ACFM back to SCFM at reference conditions."""
    if acfm_value is None:
        raise ValueError("acfm_value must be provided")
    _require_positive_finite(temperature_k, "temperature_k")
    _require_positive_finite(pressure_pa, "pressure_pa")
    std_temp, std_pressure_pa, _ = standard.value
    return acfm_value * (pressure_pa / std_pressure_pa) * (std_temp / temperature_k)


def scfm_to_standard_m3_per_hour(
    scfm_value: float, standard: StandardCondition, reference_std: StandardCondition
) -> float:
    """Convert SCFM at a non-default standard condition into standard m^3/hr."""

    if scfm_value is None:
        raise ValueError("scfm_value must be provided")
    m3_hr_std = scfm_value * SCFM_TO_CU_METER_PER_HOUR_AT_60F
    std_temp, std_pressure_pa, _ = standard.value
    ref_temp, ref_pressure_pa, _ = reference_std.value
    if std_temp != ref_temp or std_pressure_pa != ref_pressure_pa:
        return m3_hr_std * (ref_temp / std_temp) * (std_pressure_pa / ref_pressure_pa)
    return m3_hr_std


def standard_m3_per_hour_to_scfm(
    m3_hr_at_ref: float, reference_std: StandardCondition, standard: StandardCondition
) -> float:
    """Convert m³/hr at a reference standard condition to SCFM at the standard condition."""

    # First convert m³/hr at reference standard to m³/hr at SCFM standard condition
    if m3_hr_at_ref is None:
        raise ValueError("m3_hr_at_ref must be provided")
    ref_temp, ref_pressure_pa, _ = reference_std.value
    std_temp, std_pressure_pa, _ = standard.value
    if ref_temp != std_temp or ref_pressure_pa != std_pressure_pa:
        m3_hr_at_scfm_std = (
            m3_hr_at_ref * (std_temp / ref_temp) * (ref_pressure_pa / std_pressure_pa)
        )
    else:
        m3_hr_at_scfm_std = m3_hr_at_ref
    # Then convert to SCFM
    return m3_hr_at_scfm_std / SCFM_TO_CU_METER_PER_HOUR_AT_60F


# ---------------------------------------------------------------------------
# Design-by-contract dimensional guards
# ---------------------------------------------------------------------------
# A unit string does not prove a dimension: reject rpm-as-angle and
# gauge-as-absolute instead of returning a plausible but wrong number.


class DimensionMismatchError(ValueError):
    """Raised when a unit belongs to a different physical dimension."""


class PressureBasisError(ValueError):
    """Raised when gauge and absolute pressure are mixed without a reference."""


class PressureBasis(Enum):
    """Reference of a pressure unit: vacuum (absolute) or local atmosphere."""

    ABSOLUTE = "absolute"
    GAUGE = "gauge"


_ANGLE_FACTORS: Mapping[str, float] = MappingProxyType(
    {
        "rad": 1.0,
        "deg": math.pi / 180.0,
        "grad": math.pi / 200.0,
        "rev": 2.0 * math.pi,
    }
)
_PRESSURE_UNITS: Mapping[str, tuple[PressureBasis, float]] = MappingProxyType(
    {
        **{
            unit: (PressureBasis.ABSOLUTE, factor)
            for unit, factor in PRESSURE_FACTORS.items()
        },
        "psia": (PressureBasis.ABSOLUTE, PSI_TO_PASCAL),
        "psig": (PressureBasis.GAUGE, PSI_TO_PASCAL),
        "barg": (PressureBasis.GAUGE, BAR_TO_PASCAL),
        "kPag": (PressureBasis.GAUGE, KILOPASCAL_TO_PASCAL),
    }
)


def _require_finite(value: float, name: str) -> None:
    """Validate that ``value`` is a finite scalar."""
    if not math.isfinite(value):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)


def _angle_factor(unit: str) -> float:
    """Return the radian factor for an angle unit, rejecting other dimensions."""
    if unit in _ANGLE_FACTORS:
        return _ANGLE_FACTORS[unit]
    if unit in ANGULAR_VELOCITY_FACTORS:
        raise DimensionMismatchError(f"{unit!r} is an angular velocity, not an angle")
    raise ValueError(f"Unknown angle unit: {unit!r}")


def _angular_velocity_factor(unit: str) -> float:
    """Return the rad/s factor, rejecting an angle unit passed by mistake."""
    if unit in ANGULAR_VELOCITY_FACTORS:
        return ANGULAR_VELOCITY_FACTORS[unit]
    if unit in _ANGLE_FACTORS:
        hint = (
            f"did you mean {unit}/s?"
            if f"{unit}/s" in ANGULAR_VELOCITY_FACTORS
            else "use convert_angle"
        )
        raise DimensionMismatchError(f"{unit!r} is an angle, not a rate; {hint}")
    raise ValueError(f"Unknown angular velocity unit: {unit!r}")


def convert_angle(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a plane angle (rad, deg, grad, rev), rejecting other dimensions."""
    _require_finite(value, "angle")
    return value * _angle_factor(from_unit) / _angle_factor(to_unit)


def convert_angular_velocity(value: float, from_unit: str, to_unit: str) -> float:
    """Convert an angular velocity (rad/s, deg/s, rev/s, rpm), rejecting angles."""
    _require_finite(value, "angular velocity")
    return (
        value * _angular_velocity_factor(from_unit) / _angular_velocity_factor(to_unit)
    )


def _pressure_unit(unit: str) -> tuple[PressureBasis, float]:
    """Return the basis and pascal factor of a pressure unit."""
    try:
        return _PRESSURE_UNITS[unit]
    except KeyError:
        raise ValueError(f"Unknown pressure unit: {unit!r}") from None


def pressure_basis(unit: str) -> PressureBasis:
    """Classify a pressure unit as gauge or absolute (raises if unknown)."""
    return _pressure_unit(unit)[0]


def convert_pressure(
    value: float,
    from_unit: str,
    to_unit: str,
    *,
    atmospheric_pressure_pa: float | None = None,
) -> float:
    """Convert pressure without conflating gauge and absolute bases.

    Crossing the bases requires an explicit positive ``atmospheric_pressure_pa``;
    there is deliberately no silent 1 atm default.
    """
    _require_finite(value, "pressure")
    from_basis, from_factor = _pressure_unit(from_unit)
    to_basis, to_factor = _pressure_unit(to_unit)
    if from_basis is to_basis:
        return value * from_factor / to_factor
    if atmospheric_pressure_pa is None:
        msg = (
            f"Converting {from_unit} ({from_basis.value}) to {to_unit} "
            f"({to_basis.value}) crosses pressure bases; pass "
            "atmospheric_pressure_pa explicitly"
        )
        raise PressureBasisError(msg)
    _require_positive_finite(atmospheric_pressure_pa, "atmospheric_pressure_pa")
    absolute_pa = value * from_factor
    if from_basis is PressureBasis.GAUGE:
        absolute_pa += atmospheric_pressure_pa
    if to_basis is PressureBasis.GAUGE:
        absolute_pa -= atmospheric_pressure_pa
    return absolute_pa / to_factor

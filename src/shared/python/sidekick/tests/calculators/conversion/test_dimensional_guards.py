"""Design-by-contract dimensional guards for engineering unit conversions.

A unit string alone does not prove a dimension: rpm is not an angle, deg is
not an angular velocity, and gauge pressure is not absolute pressure. These
tests pin the contract that each mismatch fails loudly instead of returning a
plausible but wrong number.
"""

from __future__ import annotations

import math

import pytest
from sidekick.calculators.conversion.core import (
    DimensionMismatchError,
    PressureBasis,
    convert_angle,
    convert_angular_velocity,
    convert_pressure,
    pressure_basis,
)
from sidekick.calculators.conversion.service import UnitConversionService
from sidekick.process_calculators.pressure_drop_calculator.pressure_drop_units import (
    convert_pressure as convert_pressure_drop_pressure,
)
from sidekick.utils.unit_constants import (
    ATMOSPHERE_TO_PASCAL,
    BAR_TO_PASCAL,
    PSI_TO_PASCAL,
)

pytestmark = pytest.mark.unit

ATMOSPHERE_PA = ATMOSPHERE_TO_PASCAL
ONE_ATMOSPHERE_IN_PSI = ATMOSPHERE_TO_PASCAL / PSI_TO_PASCAL


def test_angle_deg_rad_round_trip() -> None:
    assert convert_angle(180.0, "deg", "rad") == pytest.approx(math.pi)
    assert convert_angle(math.pi / 2.0, "rad", "deg") == pytest.approx(90.0)
    assert convert_angle(1.0, "rev", "deg") == pytest.approx(360.0)
    assert convert_angle(200.0, "grad", "deg") == pytest.approx(180.0)
    radians = convert_angle(37.5, "deg", "rad")
    assert convert_angle(radians, "rad", "deg") == pytest.approx(37.5)


def test_angle_rejects_wrong_dimension_and_bad_units() -> None:
    with pytest.raises(DimensionMismatchError, match="angular velocity"):
        convert_angle(60.0, "rpm", "rad")
    with pytest.raises(ValueError, match="finite"):
        convert_angle(float("nan"), "deg", "rad")
    with pytest.raises(ValueError, match="Unknown angle unit"):
        convert_angle(1.0, "furlong", "rad")


def test_angular_velocity_conversions() -> None:
    assert convert_angular_velocity(60.0, "rpm", "rad/s") == pytest.approx(2 * math.pi)
    assert convert_angular_velocity(math.pi, "rad/s", "rpm") == pytest.approx(30.0)
    assert convert_angular_velocity(180.0, "deg/s", "rad/s") == pytest.approx(math.pi)


def test_angular_velocity_rejects_angle_unit() -> None:
    with pytest.raises(DimensionMismatchError, match="deg/s"):
        convert_angular_velocity(90.0, "deg", "rad/s")


def test_service_still_converts_rpm_to_rad_per_second() -> None:
    service = UnitConversionService()
    assert service.convert(30.0, "rpm", "rad/s").value == pytest.approx(math.pi)


def test_pressure_basis_classification() -> None:
    assert pressure_basis("psig") is PressureBasis.GAUGE
    assert pressure_basis("psia") is PressureBasis.ABSOLUTE
    assert pressure_basis("bar") is PressureBasis.ABSOLUTE
    with pytest.raises(ValueError, match="Unknown pressure unit"):
        pressure_basis("smoot")


def test_absolute_pressure_conversions() -> None:
    assert convert_pressure(ONE_ATMOSPHERE_IN_PSI, "psia", "Pa") == pytest.approx(
        ATMOSPHERE_PA, rel=1e-9
    )
    assert convert_pressure(1.0, "bar", "kPa") == pytest.approx(100.0)


def test_gauge_and_absolute_bases() -> None:
    with pytest.raises(ValueError, match="atmospheric_pressure_pa"):
        convert_pressure(10.0, "psig", "psia")
    with pytest.raises(ValueError, match="atmospheric_pressure_pa"):
        convert_pressure(0.0, "psig", "psia", atmospheric_pressure_pa=0.0)
    assert convert_pressure(
        0.0, "psig", "psia", atmospheric_pressure_pa=ATMOSPHERE_PA
    ) == pytest.approx(ONE_ATMOSPHERE_IN_PSI)
    assert convert_pressure(
        ATMOSPHERE_PA, "Pa", "psig", atmospheric_pressure_pa=ATMOSPHERE_PA
    ) == pytest.approx(0.0, abs=1e-9)
    assert convert_pressure(10.0, "psig", "barg") == pytest.approx(
        10.0 * PSI_TO_PASCAL / BAR_TO_PASCAL
    )


def test_pressure_drop_converter_keeps_psig_distinct() -> None:
    with pytest.raises(ValueError, match="atmospheric_pressure_pa"):
        convert_pressure_drop_pressure(1.0, "psig", "Pa")

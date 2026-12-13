"""Fail-closed non-finite I/O guards for the water-vapor-pressure kernels.

Issue #6206 (Wave B): every calculator must reject non-finite inputs and
never publish a non-finite result.  These tests pin that contract on the
shared Antoine / Buck / IAPWS / Magnus kernels.
"""

from __future__ import annotations

import math

import pytest

from shared.python.sidekick.process_calculators.constants import (
    ANTOINE_WATER_A,
    ANTOINE_WATER_B,
    ANTOINE_WATER_C,
)
from shared.python.sidekick.process_calculators.water_vapor_pressure import (
    antoine_pressure_pa,
    antoine_temperature_c,
    buck_pressure_pa,
    iapws_pressure_pa,
    magnus_pressure_pa,
    safe_exp,
)

NON_FINITE = [math.nan, math.inf, -math.inf]
BUCK_COEFFICIENTS = (0.61121, 18.678, 234.5, 257.14)


@pytest.mark.parametrize("value", NON_FINITE)
def test_safe_exp_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValueError, match="x must be finite"):
        safe_exp(value)


@pytest.mark.parametrize("temperature", NON_FINITE)
def test_antoine_pressure_rejects_non_finite_temperature(
    temperature: float,
) -> None:
    with pytest.raises(ValueError, match="temperature_c must be finite"):
        antoine_pressure_pa(
            ANTOINE_WATER_A, ANTOINE_WATER_B, ANTOINE_WATER_C, temperature
        )


@pytest.mark.parametrize("coefficient_index", range(3))
def test_antoine_pressure_rejects_non_finite_coefficient(
    coefficient_index: int,
) -> None:
    coefficients = [ANTOINE_WATER_A, ANTOINE_WATER_B, ANTOINE_WATER_C]
    coefficients[coefficient_index] = math.nan
    with pytest.raises(ValueError, match="must be finite"):
        antoine_pressure_pa(*coefficients, 60.0)


@pytest.mark.parametrize("pressure", [math.inf, -math.inf])
def test_antoine_temperature_rejects_non_finite_pressure(
    pressure: float,
) -> None:
    with pytest.raises(ValueError, match="pressure_pa must be finite"):
        antoine_temperature_c(
            ANTOINE_WATER_A, ANTOINE_WATER_B, ANTOINE_WATER_C, pressure
        )


def test_antoine_temperature_rejects_non_finite_coefficient() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        antoine_temperature_c(math.nan, ANTOINE_WATER_B, ANTOINE_WATER_C, 101325.0)


@pytest.mark.parametrize("temperature", NON_FINITE)
def test_buck_rejects_non_finite_temperature(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature_c must be finite"):
        buck_pressure_pa(*BUCK_COEFFICIENTS, temperature)


@pytest.mark.parametrize("a_kpa", NON_FINITE)
def test_buck_rejects_non_finite_prefactor(a_kpa: float) -> None:
    with pytest.raises(ValueError, match="a_kpa must be finite"):
        buck_pressure_pa(a_kpa, *BUCK_COEFFICIENTS[1:], 20.0)


def test_buck_rejects_non_finite_result() -> None:
    """Finite inputs that overflow the product must fail closed, not return inf."""
    with pytest.raises(ValueError, match="must be finite"):
        buck_pressure_pa(1e308, *BUCK_COEFFICIENTS[1:], 20.0)


@pytest.mark.parametrize("temperature", NON_FINITE)
def test_iapws_rejects_non_finite_temperature(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature_c must be finite"):
        iapws_pressure_pa(temperature)


@pytest.mark.parametrize("temperature", NON_FINITE)
def test_magnus_rejects_non_finite_temperature(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature_c must be finite"):
        magnus_pressure_pa(temperature)

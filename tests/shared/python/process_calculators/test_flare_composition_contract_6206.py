"""FlareCalculator fails closed on non-physical inputs (Tools #6206).

On ``main`` a negative mole percentage (``{"CH4": -50, "H2": 150}``) drove
the mixture molecular weight negative, and the calculator returned a design
with zero heat release and zero tip diameter instead of refusing the input.
An all-zero composition raised a raw ``ZeroDivisionError``, an unknown
species a raw ``KeyError``, and ``inf`` flow, temperature or pressure passed
the ``> 0`` preconditions. The REST and MCP flare endpoints call these
methods directly, so the contract has to hold here.
"""

from __future__ import annotations

import math

import pytest

from shared.python.sidekick.process_calculators.flare_calculator import (
    FlareCalculator,
)

_TEMPERATURE_K = 400.0
_PRESSURE_BAR = 1.5
_FLOW_KG_HR = 500.0

BAD_COMPOSITIONS = {
    "negative_component": {"CH4": -50.0, "H2": 150.0},
    "all_zero": {"CH4": 0.0, "H2": 0.0},
    "nan_component": {"CH4": math.nan, "H2": 50.0},
    "inf_component": {"CH4": math.inf},
}


@pytest.fixture
def calc() -> FlareCalculator:
    return FlareCalculator()


@pytest.mark.unit
class TestFlareCompositionContract:
    @pytest.mark.parametrize("label", sorted(BAD_COMPOSITIONS))
    def test_flare_size_rejects_non_physical_composition(
        self, calc: FlareCalculator, label: str
    ) -> None:
        with pytest.raises(ValueError, match="gas_composition"):
            calc.calculate_flare_size(
                _FLOW_KG_HR, BAD_COMPOSITIONS[label], _TEMPERATURE_K, _PRESSURE_BAR
            )

    @pytest.mark.parametrize("label", sorted(BAD_COMPOSITIONS))
    def test_efficiency_rejects_non_physical_composition(
        self, calc: FlareCalculator, label: str
    ) -> None:
        with pytest.raises(ValueError, match="gas_composition"):
            calc.calculate_combustion_efficiency(
                BAD_COMPOSITIONS[label], _TEMPERATURE_K, _PRESSURE_BAR
            )

    @pytest.mark.parametrize(
        "method", ["calculate_flare_size", "calculate_combustion_efficiency"]
    )
    def test_unknown_species_is_a_value_error_naming_it(
        self, calc: FlareCalculator, method: str
    ) -> None:
        composition = {"CH4": 95.0, "O2": 5.0}
        with pytest.raises(ValueError, match="O2"):
            if method == "calculate_flare_size":
                calc.calculate_flare_size(
                    _FLOW_KG_HR, composition, _TEMPERATURE_K, _PRESSURE_BAR
                )
            else:
                calc.calculate_combustion_efficiency(
                    composition, _TEMPERATURE_K, _PRESSURE_BAR
                )

    @pytest.mark.parametrize("field", ["total_flow", "temperature", "pressure"])
    @pytest.mark.parametrize("value", [math.nan, math.inf])
    def test_flare_size_rejects_non_finite_scalars(
        self, calc: FlareCalculator, field: str, value: float
    ) -> None:
        kwargs = {
            "total_flow": _FLOW_KG_HR,
            "gas_composition": {"CH4": 100.0},
            "temperature": _TEMPERATURE_K,
            "pressure": _PRESSURE_BAR,
        }
        kwargs[field] = value
        with pytest.raises(ValueError, match=field):
            calc.calculate_flare_size(**kwargs)

    @pytest.mark.parametrize("field", ["temperature", "pressure"])
    @pytest.mark.parametrize("value", [math.nan, math.inf, -1.0, 0.0])
    def test_efficiency_rejects_non_physical_state(
        self, calc: FlareCalculator, field: str, value: float
    ) -> None:
        kwargs = {
            "gas_composition": {"CH4": 100.0},
            "temperature": _TEMPERATURE_K,
            "pressure": _PRESSURE_BAR,
        }
        kwargs[field] = value
        with pytest.raises(ValueError, match=field):
            calc.calculate_combustion_efficiency(**kwargs)

    def test_zero_entries_beside_a_positive_total_still_accepted(
        self, calc: FlareCalculator
    ) -> None:
        """A listed-but-absent species (0 mol%) is a legitimate input."""
        design = calc.calculate_flare_size(
            _FLOW_KG_HR, {"CH4": 100.0, "H2S": 0.0}, _TEMPERATURE_K, _PRESSURE_BAR
        )
        assert design.heat_release > 0.0
        assert design.diameter > 0.0

"""BaghouseCalculator fails closed on non-physical feeds (Tools #6206).

On ``main``:

- ``composition={"N2": -1.0}`` made the mixture molecular weight non-positive,
  so the engine substituted the default molecular weight and still returned a
  result;
- ``{"CO2": 0.8, "N2": -0.5}`` kept a positive average and reported flows for
  a mixture no composition can be;
- ``solid_carbon_in_kg_hr=-20`` returned a negative carbon removal rate;
- a NaN ash rate or an infinite heat loss was accepted.

Zero solids and zero heat loss stay valid.
"""

from __future__ import annotations

import math

import pytest

from shared.python.sidekick.process_calculators.baghouse_calculator import (
    BaghouseCalculator,
    BaghouseResult,
)

_COMPOSITION = {"N2": 0.79, "CO2": 0.21}
_SOLIDS = (50.0, 30.0, 5000.0)


def _feed(
    calculator: BaghouseCalculator,
    composition: dict[str, float],
    solids: tuple[float, float, float],
) -> BaghouseResult:
    carbon_kg_hr, ash_kg_hr, heat_loss_w = solids
    return calculator.calculate(
        gas_flow_kg_s=1.0,
        inlet_temp_k=700.0,
        pressure_pa=101325.0,
        composition=composition,
        solid_carbon_in_kg_hr=carbon_kg_hr,
        ash_in_kg_hr=ash_kg_hr,
        carbon_removal_efficiency=0.99,
        ash_removal_efficiency=0.95,
        heat_loss_w=heat_loss_w,
        drum_volume_m3=0.2,
        solid_density_kg_m3=500.0,
        bag_area_ft2=200.0,
    )


@pytest.fixture
def calculator() -> BaghouseCalculator:
    return BaghouseCalculator()


@pytest.mark.unit
class TestBaghouseFeedContract:
    @pytest.mark.parametrize(
        "composition",
        [
            {"N2": -1.0},
            {"CO2": 0.8, "N2": -0.5},
            {"N2": math.nan},
            {"CO2": math.inf},
        ],
    )
    def test_non_physical_composition_rejected(
        self, calculator: BaghouseCalculator, composition: dict[str, float]
    ) -> None:
        with pytest.raises(ValueError, match="composition"):
            _feed(calculator, composition, _SOLIDS)

    @pytest.mark.parametrize("carbon", [-20.0, math.nan, math.inf])
    def test_non_physical_carbon_feed_rejected(
        self, calculator: BaghouseCalculator, carbon: float
    ) -> None:
        with pytest.raises(ValueError, match="solid_carbon_in_kg_hr"):
            _feed(calculator, _COMPOSITION, (carbon, 30.0, 5000.0))

    @pytest.mark.parametrize("ash", [-10.0, math.nan, math.inf])
    def test_non_physical_ash_feed_rejected(
        self, calculator: BaghouseCalculator, ash: float
    ) -> None:
        with pytest.raises(ValueError, match="ash_in_kg_hr"):
            _feed(calculator, _COMPOSITION, (50.0, ash, 5000.0))

    @pytest.mark.parametrize("heat_loss", [-5000.0, math.nan, math.inf])
    def test_non_physical_heat_loss_rejected(
        self, calculator: BaghouseCalculator, heat_loss: float
    ) -> None:
        with pytest.raises(ValueError, match="heat_loss_w"):
            _feed(calculator, _COMPOSITION, (50.0, 30.0, heat_loss))

    def test_zero_solids_and_heat_loss_still_accepted(
        self, calculator: BaghouseCalculator
    ) -> None:
        result = _feed(calculator, _COMPOSITION, (0.0, 0.0, 0.0))
        assert result.carbon_removed_rate == 0.0
        assert result.ash_removed_rate == 0.0
        assert result.flow_acfm > 0.0
        assert math.isfinite(result.outlet_temperature_c)

    def test_physical_feed_removes_the_stated_fraction(
        self, calculator: BaghouseCalculator
    ) -> None:
        result = _feed(calculator, _COMPOSITION, _SOLIDS)
        assert result.carbon_removed_rate == pytest.approx(49.5)
        assert result.ash_removed_rate == pytest.approx(28.5)
        assert result.flow_acfm > 0.0
        assert result.flow_scfm > 0.0
        assert math.isfinite(result.outlet_temperature_c)

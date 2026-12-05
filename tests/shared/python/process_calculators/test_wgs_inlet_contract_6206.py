"""WGSReactorEngine fails closed on non-physical inlet state (Tools #6206).

On ``main``:

- ``steam_ratio=-1`` returned SUCCEEDED with -50 % conversion and a
  negative CO2 mole percentage;
- a negative CO inlet (``{"CO": -20, ...}``) produced CO at the outlet from
  nothing and reported 0 % conversion;
- a NaN inlet amount or steam ratio returned an all-NaN composition and an
  infinite H2/CO ratio;
- ``temperature=inf`` passed the ``> 0`` precondition.

The empty / all-zero feed keeps its documented "zero conversion" result,
which existing tests pin.
"""

from __future__ import annotations

import math

import pytest

from shared.python.sidekick.process_calculators.wgs_reactor_calculator import (
    WGSReactorEngine,
)

_INLET = {"CO": 40.0, "H2": 30.0, "CO2": 10.0, "H2O": 20.0}
_TEMPERATURE_K = 600.0
_PRESSURE_BAR = 20.0


@pytest.fixture
def engine() -> WGSReactorEngine:
    return WGSReactorEngine()


@pytest.mark.unit
class TestWGSInletContract:
    @pytest.mark.parametrize("species", sorted(_INLET))
    @pytest.mark.parametrize("amount", [-20.0, math.nan, math.inf])
    def test_non_physical_inlet_amount_rejected(
        self, engine: WGSReactorEngine, species: str, amount: float
    ) -> None:
        inlet = {**_INLET, species: amount}
        with pytest.raises(ValueError, match=species):
            engine.calculate_equilibrium_composition(
                inlet, _TEMPERATURE_K, _PRESSURE_BAR
            )

    @pytest.mark.parametrize("steam_ratio", [-1.0, math.nan, math.inf])
    def test_non_physical_steam_ratio_rejected(
        self, engine: WGSReactorEngine, steam_ratio: float
    ) -> None:
        with pytest.raises(ValueError, match="steam_ratio"):
            engine.calculate_equilibrium_composition(
                _INLET, _TEMPERATURE_K, _PRESSURE_BAR, steam_ratio=steam_ratio
            )

    @pytest.mark.parametrize("temperature", [math.inf, math.nan, -1.0])
    def test_non_finite_temperature_rejected(
        self, engine: WGSReactorEngine, temperature: float
    ) -> None:
        with pytest.raises(ValueError, match="temperature"):
            engine.calculate_equilibrium_composition(_INLET, temperature, _PRESSURE_BAR)

    def test_zero_steam_ratio_still_accepted(self, engine: WGSReactorEngine) -> None:
        """No added steam is a legitimate case: only the inlet H2O reacts."""
        result = engine.calculate_equilibrium_composition(
            _INLET, _TEMPERATURE_K, _PRESSURE_BAR, steam_ratio=0.0
        )
        assert all(value >= 0.0 for value in result["composition"].values())

    def test_physical_inlet_yields_non_negative_composition(
        self, engine: WGSReactorEngine
    ) -> None:
        result = engine.calculate_equilibrium_composition(
            _INLET, _TEMPERATURE_K, _PRESSURE_BAR
        )
        assert all(value >= 0.0 for value in result["composition"].values())
        assert sum(result["composition"].values()) == pytest.approx(100.0)

"""Caustic requirement fails closed on non-physical feeds (Tools #6206).

On ``main``, ``calculate_caustic_requirement({"HCl": -36.458}, 10.0)``
returned ``naoh_pure_kg_hr == -46`` and ``salt_produced_kg_hr == -58.44``:
removing a negative mass of HCl created NaOH and salt. A positive HCl rate
paired with a negative SO2 rate stayed positive overall, so the invented
mass was hidden inside a successful result. A negative concentration flipped
the solution flow, and a non-positive excess factor flipped only the NaOH
term.

Zero removal stays valid. An unknown species with a non-negative rate is
still ignored, because rejecting it would break callers that pass a full
syngas composition.
"""

from __future__ import annotations

import math

import pytest

from shared.python.sidekick.process_calculators.scrubber_calculator import (
    calculate_caustic_requirement,
)

_HCL_KG_HR = 36.458  # 1000 mol/h at MW 36.458 g/mol
_CONCENTRATION_WT_PCT = 10.0
_EXPECTED_NAOH_KG_HR = 46.0  # 1000 mol/h * 1.15 * 40.00 g/mol
_EXPECTED_SALT_KG_HR = 58.44  # 1000 mol/h * 58.44 g/mol NaCl


@pytest.mark.unit
class TestScrubberCausticContract:
    @pytest.mark.parametrize(
        "removed",
        [
            {"HCl": -_HCL_KG_HR},
            {"HCl": _HCL_KG_HR, "SO2": -1.0},
            {"HCl": math.nan},
            {"HF": math.inf},
            {"CO2": -math.inf},
        ],
    )
    def test_non_physical_removal_rate_rejected(
        self, removed: dict[str, float]
    ) -> None:
        with pytest.raises(ValueError, match="acid_gas_removed"):
            calculate_caustic_requirement(removed, _CONCENTRATION_WT_PCT)

    @pytest.mark.parametrize("concentration", [-20.0, 0.0, math.nan, math.inf, 100.1])
    def test_non_physical_concentration_rejected(self, concentration: float) -> None:
        with pytest.raises(ValueError, match="caustic_concentration"):
            calculate_caustic_requirement({"HCl": _HCL_KG_HR}, concentration)

    @pytest.mark.parametrize("excess_factor", [0.0, -1.15, math.nan, math.inf])
    def test_non_physical_excess_factor_rejected(self, excess_factor: float) -> None:
        with pytest.raises(ValueError, match="excess_factor"):
            calculate_caustic_requirement(
                {"HCl": _HCL_KG_HR},
                _CONCENTRATION_WT_PCT,
                excess_factor=excess_factor,
            )

    def test_zero_removal_stays_valid(self) -> None:
        result = calculate_caustic_requirement(
            {"HCl": 0.0, "SO2": 0.0}, _CONCENTRATION_WT_PCT
        )
        assert result == {
            "naoh_pure_kg_hr": 0.0,
            "naoh_solution_kg_hr": 0.0,
            "naoh_solution_L_hr": 0.0,
            "salt_produced_kg_hr": 0.0,
        }

    def test_unknown_non_negative_species_stays_ignored(self) -> None:
        result = calculate_caustic_requirement(
            {"N2": 10.0, "HCl": 0.0}, _CONCENTRATION_WT_PCT
        )
        assert result["naoh_pure_kg_hr"] == 0.0
        assert result["salt_produced_kg_hr"] == 0.0

    def test_physical_hcl_feed_matches_stoichiometry(self) -> None:
        result = calculate_caustic_requirement(
            {"HCl": _HCL_KG_HR}, _CONCENTRATION_WT_PCT
        )
        assert result["naoh_pure_kg_hr"] == pytest.approx(_EXPECTED_NAOH_KG_HR)
        assert result["salt_produced_kg_hr"] == pytest.approx(_EXPECTED_SALT_KG_HR)
        assert result["naoh_solution_kg_hr"] == pytest.approx(
            _EXPECTED_NAOH_KG_HR / (_CONCENTRATION_WT_PCT / 100.0)
        )
        assert result["naoh_solution_L_hr"] > 0.0
        assert math.isfinite(result["naoh_solution_L_hr"])

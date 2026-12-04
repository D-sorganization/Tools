# ruff: noqa: E501
"""Baghouse Calculator
===================

Core calculation engine for baghouse filter performance, solid removal, and drum sizing.

This is a standalone calculator that operates using ideal gas approximations.
"""

import math
from dataclasses import dataclass
from typing import Any

from shared.python.contracts import require, require_positive

from .constants import (
    ATM_PA,
    CELSIUS_TO_KELVIN_OFFSET,
    CP_AR_500K,
    CP_CH4_500K,
    CP_CO2_500K,
    CP_CO_500K,
    CP_DEFAULT_FALLBACK,
    CP_H2_500K,
    CP_H2O_500K,
    CP_MASS_DEFAULT_FALLBACK,
    CP_N2_500K,
    CP_O2_500K,
    HOURS_PER_DAY,
    M3_S_TO_CFM,
    MW_AR_KG,
    MW_CH4_KG,
    MW_CO2_KG,
    MW_CO_KG,
    MW_DEFAULT_KG,
    MW_H2_KG,
    MW_H2O_KG,
    MW_N2_KG,
    MW_O2_KG,
    R_UNIVERSAL,
    SECONDS_PER_HOUR,
    STP_TEMPERATURE_K,
)

__all__ = [
    "BaghouseCalculator",
    "BaghouseResult",
]

STANDARD_BASIS_TEMPS_K: dict[str, float] = {
    "STP": STP_TEMPERATURE_K,  # 273.15 K (0 °C, 32 °F)
    "NTP": 293.15,  # 20 °C, 68 °F (EPA 40 CFR § 60.2 standard)
    "EPA": 293.15,  # Alias for NTP
    "STANDARD_60F": 288.71,  # 15.56 °C, 60 °F (industrial filtration basis)
    "SATP_60F": 288.71,  # Alias for 60 °F standard
}

# Standalone simplified calculations are the shared-layer contract. Importing
# downstream ``tools`` packages from src/shared violates the fleet dependency DAG.


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Simple temperature conversion fallback."""
    if value is None:
        raise ValueError("value must be provided")
    if from_unit == "K" and to_unit == "C":
        return float(value - CELSIUS_TO_KELVIN_OFFSET)
    if from_unit == "C" and to_unit == "K":
        return float(value + CELSIUS_TO_KELVIN_OFFSET)
    return value


def _require_nonnegative_finite(value: float, name: str) -> None:
    """Reject a feed that is not a finite, non-negative real number.

    ``NaN`` comparisons are false, and ``inf > 0`` is true, so a ``> 0``
    precondition lets both through. Callers then report a successful
    baghouse result for a feed that is not a physical rate.
    """
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be finite and non-negative, got {value}")


def _require_composition_fractions(composition: dict[str, float]) -> None:
    """Reject negative or non-finite mole fractions.

    A negative fraction pulls the mixture molecular weight the wrong way.
    When that average is non-positive the engine used to substitute the
    default molecular weight and still return a result (Tools #6206).
    """
    if composition is None:
        raise ValueError("composition must be provided")
    for species, fraction in composition.items():
        _require_nonnegative_finite(fraction, f"composition[{species!r}]")


@dataclass
class BaghouseResult:
    """Result data for baghouse calculation."""

    carbon_removed_rate: float  # kg/hr
    ash_removed_rate: float  # kg/hr
    total_solids_removed_rate: float  # kg/hr

    drum_fill_time_hours: float
    drum_fill_time_days: float
    carbon_only_fill_time_hours: float
    ash_only_fill_time_hours: float

    clean_gas_flow_rate: float  # kg/hr
    flow_acfm: float
    flow_scfm: float
    air_to_cloth_ratio: float  # ft/min

    outlet_temperature_c: float
    ash_stream_composition: dict[str, float]

    removal_efficiency: dict[str, float]


class BaghouseCalculator:
    """Core baghouse calculation engine.

    This calculator determines baghouse filter performance including solid removal
    rates, drum fill times, and air-to-cloth ratios using ideal gas approximations.
    """

    def __init__(self, thermo_calc: Any | None = None) -> None:
        """Initialize the baghouse calculator.

        Args:
            thermo_calc: Optional legacy parameter preserved for backwards compatibility.
        """
        self.thermo_calc = thermo_calc

    def _estimate_cp_ideal(self, composition: dict[str, float]) -> float:
        """Estimate Cp for gas mixture using ideal gas approximation.

        Uses constant Cp values for common syngas species.

        Args:
            composition: Mole fraction composition

        Returns:
            Estimated Cp in J/(kg·K)
        """
        # Approximate Cp values at ~500K in J/(mol·K)
        if composition is None:
            raise ValueError("composition must be provided")
        cp_data = {
            "H2": CP_H2_500K,
            "CO": CP_CO_500K,
            "CO2": CP_CO2_500K,
            "H2O": CP_H2O_500K,
            "N2": CP_N2_500K,
            "CH4": CP_CH4_500K,
            "O2": CP_O2_500K,
            "Ar": CP_AR_500K,
        }
        # Molecular weights in kg/mol
        mw_data = {
            "H2": MW_H2_KG,
            "CO": MW_CO_KG,
            "CO2": MW_CO2_KG,
            "H2O": MW_H2O_KG,
            "N2": MW_N2_KG,
            "CH4": MW_CH4_KG,
            "O2": MW_O2_KG,
            "Ar": MW_AR_KG,
        }

        cp_mol = 0.0
        mw_avg = 0.0
        for species, frac in composition.items():
            cp_mol += frac * cp_data.get(species, CP_DEFAULT_FALLBACK)
            mw_avg += frac * mw_data.get(species, MW_DEFAULT_KG)

        if mw_avg > 0:
            return cp_mol / mw_avg  # J/(kg·K)
        return float(CP_MASS_DEFAULT_FALLBACK)  # Default fallback

    def _estimate_volume_flow(
        self,
        mass_flow_kg_s: float,
        temperature_k: float,
        pressure_pa: float,
        composition: dict[str, float],
        standard_basis: str = "STP",
    ) -> tuple[float, float]:
        """Estimate volumetric flow rates using ideal gas law.

        Returns:
            (acfm, scfm) - Actual and standard cubic feet per minute
        """
        if mass_flow_kg_s is None:
            raise ValueError("mass_flow_kg_s must be provided")

        basis_key = standard_basis.upper()
        if basis_key not in STANDARD_BASIS_TEMPS_K:
            raise ValueError(
                f"Unsupported standard_basis: {standard_basis!r}. "
                f"Supported bases: {sorted(STANDARD_BASIS_TEMPS_K.keys())}"
            )

        mw_data = {
            "H2": MW_H2_KG,
            "CO": MW_CO_KG,
            "CO2": MW_CO2_KG,
            "H2O": MW_H2O_KG,
            "N2": MW_N2_KG,
            "CH4": MW_CH4_KG,
            "O2": MW_O2_KG,
            "Ar": MW_AR_KG,
        }

        mw_avg = sum(
            frac * mw_data.get(species, MW_DEFAULT_KG)
            for species, frac in composition.items()
        )
        if mw_avg <= 0:
            mw_avg = MW_DEFAULT_KG

        r_specific = R_UNIVERSAL / mw_avg  # J/(kg·K)

        density_actual = (
            pressure_pa / (r_specific * temperature_k) if temperature_k > 0 else 1.0
        )
        vol_flow_actual_m3_s = (
            mass_flow_kg_s / density_actual if density_actual > 0 else 0.0
        )
        acfm = vol_flow_actual_m3_s * M3_S_TO_CFM

        # Standard conditions: T_std based on standard_basis, P = 101,325 Pa
        t_std = STANDARD_BASIS_TEMPS_K[basis_key]
        density_std = ATM_PA / (r_specific * t_std)
        vol_flow_std_m3_s = mass_flow_kg_s / density_std if density_std > 0 else 0.0
        scfm = vol_flow_std_m3_s * M3_S_TO_CFM

        return acfm, scfm

    def _estimate_gas_constant(self, composition: dict[str, float]) -> float:
        """Estimate specific gas constant for mixture."""
        if composition is None:
            raise ValueError("composition must be provided")
        mw_data = {
            "H2": MW_H2_KG,
            "CO": MW_CO_KG,
            "CO2": MW_CO2_KG,
            "H2O": MW_H2O_KG,
            "N2": MW_N2_KG,
            "CH4": MW_CH4_KG,
            "O2": MW_O2_KG,
            "Ar": MW_AR_KG,
        }
        mw_avg = sum(
            frac * mw_data.get(species, MW_DEFAULT_KG)
            for species, frac in composition.items()
        )
        if mw_avg <= 0:
            mw_avg = MW_DEFAULT_KG
        return float(R_UNIVERSAL / mw_avg)

    def _calculate_outlet_thermal(
        self,
        gas_flow_kg_s: float,
        inlet_temp_k: float,
        pressure_pa: float,
        composition: dict[str, float],
        heat_loss_w: float,
        standard_basis: str = "STP",
    ) -> tuple[float, float, float]:
        """Compute outlet temperature and volume flows using ideal gas approximations.

        Returns:
            (outlet_temp_c, flow_acfm, flow_scfm)
        """
        if gas_flow_kg_s is None:
            raise ValueError("gas_flow_kg_s must be provided")

        basis_key = standard_basis.upper()
        if basis_key not in STANDARD_BASIS_TEMPS_K:
            raise ValueError(
                f"Unsupported standard_basis: {standard_basis!r}. "
                f"Supported bases: {sorted(STANDARD_BASIS_TEMPS_K.keys())}"
            )

        cp_mass = self._estimate_cp_ideal(composition)
        temp_drop = (
            heat_loss_w / (gas_flow_kg_s * cp_mass)
            if gas_flow_kg_s > 0 and cp_mass > 0
            else 0.0
        )
        outlet_temp_k = max(inlet_temp_k - temp_drop, 0.0)

        r_spec = self._estimate_gas_constant(composition)
        density_actual = (
            pressure_pa / (r_spec * outlet_temp_k) if outlet_temp_k > 0 else 1.0
        )
        flow_actual_m3_s = gas_flow_kg_s / density_actual if density_actual > 0 else 0.0
        flow_acfm = flow_actual_m3_s * M3_S_TO_CFM

        # Standard conditions: T_std based on standard_basis, P_std = 101,325 Pa
        t_std = STANDARD_BASIS_TEMPS_K[basis_key]
        density_std = ATM_PA / (r_spec * t_std)
        flow_std_m3_s = gas_flow_kg_s / density_std if density_std > 0 else 0.0
        flow_scfm = flow_std_m3_s * M3_S_TO_CFM

        return convert(outlet_temp_k, "K", "C"), flow_acfm, flow_scfm

    @staticmethod
    def _calculate_drum_sizing(
        solid_carbon_in_kg_hr: float,
        ash_in_kg_hr: float,
        carbon_removal_efficiency: float,
        ash_removal_efficiency: float,
        drum_volume_m3: float,
        solid_density_kg_m3: float,
    ) -> tuple[float, float, float, float, float, float, float]:
        """Compute solids removal rates and drum fill times.

        Returns:
            (carbon_removed, ash_removed, total_solids,
             fill_time_hours, fill_time_days,
             carbon_only_fill_hours, ash_only_fill_hours)
        """
        if solid_carbon_in_kg_hr is None:
            raise ValueError("solid_carbon_in_kg_hr must be provided")
        carbon_removed = solid_carbon_in_kg_hr * carbon_removal_efficiency
        ash_removed = ash_in_kg_hr * ash_removal_efficiency
        total_solids = carbon_removed + ash_removed
        drum_cap = solid_density_kg_m3 * drum_volume_m3

        fill_hrs = drum_cap / total_solids if total_solids > 0 else float("inf")
        fill_days = (
            fill_hrs / HOURS_PER_DAY if fill_hrs != float("inf") else float("inf")
        )
        c_fill = drum_cap / carbon_removed if carbon_removed > 0 else float("inf")
        a_fill = drum_cap / ash_removed if ash_removed > 0 else float("inf")

        return (
            carbon_removed,
            ash_removed,
            total_solids,
            fill_hrs,
            fill_days,
            c_fill,
            a_fill,
        )

    def calculate(
        self,
        gas_flow_kg_s: float,
        inlet_temp_k: float,
        pressure_pa: float,
        composition: dict[str, float],
        solid_carbon_in_kg_hr: float,
        ash_in_kg_hr: float,
        carbon_removal_efficiency: float,  # 0-1
        ash_removal_efficiency: float,  # 0-1
        heat_loss_w: float,
        drum_volume_m3: float,
        solid_density_kg_m3: float,
        bag_area_ft2: float,
        standard_basis: str = "STP",
    ) -> BaghouseResult:
        """Calculate baghouse performance.

        Args:
            gas_flow_kg_s: Gas mass flow rate [kg/s]
            inlet_temp_k: Inlet temperature [K]
            pressure_pa: Pressure [Pa]
            composition: Gas composition dictionary
            solid_carbon_in_kg_hr: Solid carbon input rate [kg/hr]
            ash_in_kg_hr: Ash input rate [kg/hr]
            carbon_removal_efficiency: Carbon removal efficiency (0-1)
            ash_removal_efficiency: Ash removal efficiency (0-1)
            heat_loss_w: Heat loss rate [W]
            drum_volume_m3: Collection drum volume [m³]
            solid_density_kg_m3: Density of collected solids [kg/m³]
            bag_area_ft2: Total bag filter area [ft²]
            standard_basis: Standard reference condition basis ('STP', 'EPA'/'NTP', 'STANDARD_60F')

        Returns:
            BaghouseResult object

        Raises:
            ValueError: If a composition fraction, solid feed, or heat loss
                is negative or non-finite.
        """
        # Always-on feed contract. ``require_positive`` is skipped when
        # contracts are OFF, and it does not cover these fields.
        _require_composition_fractions(composition)
        _require_nonnegative_finite(solid_carbon_in_kg_hr, "solid_carbon_in_kg_hr")
        _require_nonnegative_finite(ash_in_kg_hr, "ash_in_kg_hr")
        _require_nonnegative_finite(heat_loss_w, "heat_loss_w")

        # DbC preconditions on physical quantities
        require_positive(gas_flow_kg_s, "gas_flow_kg_s")
        require_positive(inlet_temp_k, "inlet_temp_k")
        require_positive(pressure_pa, "pressure_pa")
        require(
            0 <= carbon_removal_efficiency <= 1,
            "carbon_removal_efficiency must be in [0, 1]",
            carbon_removal_efficiency,
        )
        require(
            0 <= ash_removal_efficiency <= 1,
            "ash_removal_efficiency must be in [0, 1]",
            ash_removal_efficiency,
        )
        require_positive(drum_volume_m3, "drum_volume_m3")
        require_positive(solid_density_kg_m3, "solid_density_kg_m3")
        require_positive(bag_area_ft2, "bag_area_ft2")

        outlet_temp_c, flow_acfm, flow_scfm = self._calculate_outlet_thermal(
            gas_flow_kg_s,
            inlet_temp_k,
            pressure_pa,
            composition,
            heat_loss_w,
            standard_basis=standard_basis,
        )

        (
            carbon_removed,
            ash_removed,
            total_solids,
            fill_hrs,
            fill_days,
            c_fill,
            a_fill,
        ) = self._calculate_drum_sizing(
            solid_carbon_in_kg_hr,
            ash_in_kg_hr,
            carbon_removal_efficiency,
            ash_removal_efficiency,
            drum_volume_m3,
            solid_density_kg_m3,
        )

        air_to_cloth = flow_acfm / bag_area_ft2 if bag_area_ft2 > 0 else 0.0

        ash_stream_comp = {
            "carbon_fraction": (
                carbon_removed / total_solids if total_solids > 0 else 0.0
            ),
            "ash_fraction": (ash_removed / total_solids if total_solids > 0 else 0.0),
        }

        return BaghouseResult(
            carbon_removed_rate=carbon_removed,
            ash_removed_rate=ash_removed,
            total_solids_removed_rate=total_solids,
            drum_fill_time_hours=fill_hrs,
            drum_fill_time_days=fill_days,
            carbon_only_fill_time_hours=c_fill,
            ash_only_fill_time_hours=a_fill,
            clean_gas_flow_rate=gas_flow_kg_s * SECONDS_PER_HOUR,
            flow_acfm=flow_acfm,
            flow_scfm=flow_scfm,
            air_to_cloth_ratio=air_to_cloth,
            outlet_temperature_c=outlet_temp_c,
            ash_stream_composition=ash_stream_comp,
            removal_efficiency={
                "carbon": carbon_removal_efficiency * 100.0,
                "ash": ash_removal_efficiency * 100.0,
            },
        )

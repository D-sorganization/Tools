# ruff: noqa: E501
"""Flare Calculator
===============

Core calculation engine for flare system design and analysis.
"""

import math
from dataclasses import dataclass
from typing import Final

from .constants import (
    BAR_TO_PA,
    FLARE_BASE_EFFICIENCY,
    FLARE_CO_EFFICIENCY_PENALTY,
    FLARE_CO_THRESHOLD,
    FLARE_COLD_TEMP_K,
    FLARE_COLD_TEMP_PENALTY,
    FLARE_FLAME_EMISSIVITY,
    FLARE_H2_EFFICIENCY_BOOST,
    FLARE_H2_THRESHOLD,
    FLARE_H2S_EFFICIENCY_PENALTY,
    FLARE_H2S_THRESHOLD,
    FLARE_HOT_TEMP_BOOST,
    FLARE_HOT_TEMP_K,
    FLARE_MAX_EFFICIENCY,
    FLARE_MAX_EXIT_VELOCITY,
    FLARE_MIN_EFFICIENCY,
    FLARE_MIN_HEIGHT,
    FLARE_SAFE_RADIATION_INTENSITY,
    G_MOL_TO_KG_MOL,
    R_UNIVERSAL,
    RADIATION_COMFORT,
    RADIATION_DAMAGE,
    RADIATION_LETHAL,
    RADIATION_SAFE,
    SECONDS_PER_HOUR,
)

__all__ = [
    "FlareCalculator",
    "FlareDesign",
    "GAS_PROPERTIES",
]

# Standard Gas Properties (Molecular Weight [g/mol], Heating Value [kJ/kg], Cp [kJ/kg-K])
GAS_PROPERTIES: Final[dict[str, dict[str, float]]] = {
    "H2": {"mw": 2.016, "hv": 119930, "cp": 14.3},
    "CO": {"mw": 28.01, "hv": 10100, "cp": 1.04},
    "CH4": {"mw": 16.04, "hv": 50010, "cp": 2.22},
    "C2H6": {"mw": 30.07, "hv": 47520, "cp": 1.75},
    "C3H8": {"mw": 44.10, "hv": 46360, "cp": 1.67},
    "C4H10": {"mw": 58.12, "hv": 45720, "cp": 1.66},
    "H2S": {"mw": 34.08, "hv": 16500, "cp": 1.05},
    "N2": {"mw": 28.01, "hv": 0, "cp": 1.04},
    "CO2": {"mw": 44.01, "hv": 0, "cp": 0.84},
    "H2O": {"mw": 18.02, "hv": 0, "cp": 1.87},
}


def _require_positive_finite(name: str, value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is a finite number above zero."""
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite, got {value}")


def _mole_fractions(gas_composition: dict[str, float]) -> dict[str, float]:
    """Return ``gas_composition`` (mol%) normalised to mole fractions.

    Preconditions (Tools #6206): every species is a key of
    :data:`GAS_PROPERTIES`, every amount is finite and non-negative, and the
    total is positive.  A negative amount used to drive the mixture
    molecular weight negative and yield a zero-heat-release design.

    Raises:
        ValueError: if any precondition fails.
    """
    if not gas_composition:
        raise ValueError("gas_composition must not be empty")
    unknown = sorted(set(gas_composition) - set(GAS_PROPERTIES))
    if unknown:
        raise ValueError(
            f"gas_composition has unknown species {unknown}; "
            f"allowed: {sorted(GAS_PROPERTIES)}"
        )
    for gas, amount in gas_composition.items():
        if not (math.isfinite(amount) and amount >= 0):
            raise ValueError(
                f"gas_composition[{gas!r}] must be finite and non-negative, "
                f"got {amount}"
            )
    total = sum(gas_composition.values())
    if total <= 0:
        raise ValueError("gas_composition must have a positive total")
    return {gas: amount / total for gas, amount in gas_composition.items()}


@dataclass
class FlareDesign:
    """Flare design parameters."""

    height: float  # m
    diameter: float  # m
    exit_velocity: float  # m/s
    heat_release: float  # kW
    radiation_intensity: float  # kW/m²


class FlareCalculator:
    """Core flare calculation engine."""

    def __init__(self) -> None:
        """Initialize the flare calculator."""
        self.gas_properties = GAS_PROPERTIES

    def calculate_flare_size(
        self,
        total_flow: float,  # kg/hr
        gas_composition: dict[str, float],  # mol %
        temperature: float,  # K
        pressure: float,  # bar
    ) -> FlareDesign:
        """Calculate flare size based on flow conditions.

        Args:
            total_flow: Total gas flow rate (kg/hr)
            gas_composition: Gas composition (mol%)
            temperature: Gas temperature (K)
            pressure: Gas pressure (bar)

        Returns:
            FlareDesign object with calculated parameters

        Raises:
            ValueError: if ``total_flow``, ``temperature`` or ``pressure`` is
                not finite and positive, or ``gas_composition`` is empty, has
                an unknown species, a non-finite or negative amount, or a
                zero total.
        """
        # DbC preconditions — explicit raises (not bare assert, which is
        # stripped under ``python -O``; issue #3103 F4).
        _require_positive_finite("total_flow", total_flow)
        _require_positive_finite("temperature", temperature)
        _require_positive_finite("pressure", pressure)
        comp_fractions = _mole_fractions(gas_composition)

        # Calculate mixture molecular weight (mole-fraction weighted — correct).
        mix_mw = sum(
            comp_fractions[gas] * self.gas_properties[gas]["mw"]
            for gas in comp_fractions
        )

        # Mixture heating value [kJ/kg].
        #
        # ``hv`` values in GAS_PROPERTIES are MASS-basis lower heating values
        # (kJ/kg). A mass-specific mixture property must be averaged by MASS
        # fractions, not mole fractions (issue #3385). The mass fraction of a
        # component is w_i = x_i * MW_i / MW_mix.  Using mole fractions inflated
        # the heat release of any light-gas-rich stream (e.g. +47% for 50/50
        # mol H2/CH4) and propagated into the radiation-sized flare height.
        if mix_mw > 0:
            mass_fractions = {
                gas: comp_fractions[gas] * self.gas_properties[gas]["mw"] / mix_mw
                for gas in comp_fractions
            }
        else:
            mass_fractions = dict.fromkeys(comp_fractions, 0.0)
        mix_hv = sum(
            mass_fractions[gas] * self.gas_properties[gas]["hv"]
            for gas in comp_fractions
        )

        # Calculate heat release
        # kg/hr * kJ/kg * (1 hr / 3600 s) = kJ/s = kW
        heat_release = total_flow * mix_hv / SECONDS_PER_HOUR

        # Calculate gas density [kg/m³] using Ideal Gas Law
        # P = density * R_specific * T
        # density = P / (R_specific * T)
        # R_specific = R_universal / MW
        # Pressure in Pa, MW in kg/mol (g/mol / 1000)
        pressure_pa = pressure * BAR_TO_PA  # bar to Pa
        mix_mw_kg = mix_mw / G_MOL_TO_KG_MOL  # g/mol to kg/mol

        if temperature > 0:
            gas_density = pressure_pa / ((R_UNIVERSAL / mix_mw_kg) * temperature)
        else:
            gas_density = 1.0  # Fallback

        # Calculate flare diameter (simplified API 521 method)
        # Exit velocity target: 0.5 Mach for smokeless operation or max 170 m/s
        # Using simplified target velocity
        target_velocity = FLARE_MAX_EXIT_VELOCITY  # m/s

        # Calculate required cross-sectional area
        mass_flow_kg_s = total_flow / SECONDS_PER_HOUR
        if gas_density > 0 and target_velocity > 0:
            area = mass_flow_kg_s / (gas_density * target_velocity)
            diameter = math.sqrt(4 * area / math.pi)
        else:
            diameter = 0.0

        # Calculate flare height (simplified radiation method)
        # Target radiation intensity: 1.6 kW/m² at ground level for safe access
        target_radiation = FLARE_SAFE_RADIATION_INTENSITY  # kW/m²
        emissivity = FLARE_FLAME_EMISSIVITY  # Typical for clean hydrocarbon flames

        # Simplified height calculation from point source model
        # I = (tau * F * Q) / (4 * pi * R^2)
        # Assuming tau(transmissivity) integrated into emissivity or simplistic model
        # D = sqrt((tau * F * Q) / (4 * pi * K))
        # Here matching original logic: H = sqrt(em * Q / (4 * pi * I))
        if target_radiation > 0:
            height = math.sqrt(
                emissivity * heat_release / (4 * math.pi * target_radiation)
            )
        else:
            height = 0.0

        # Ensure minimum height
        height = max(height, FLARE_MIN_HEIGHT)

        result = FlareDesign(
            height=height,
            diameter=diameter,
            exit_velocity=target_velocity,
            heat_release=heat_release,
            radiation_intensity=target_radiation,
        )
        # DbC postconditions — explicit raises (not stripped under ``python -O``).
        if not (result.height >= FLARE_MIN_HEIGHT):
            raise ValueError(
                f"Flare height must be >= minimum ({FLARE_MIN_HEIGHT}), "
                f"got {result.height}"
            )
        if not (result.diameter >= 0):
            raise ValueError(
                f"Flare diameter must be non-negative, got {result.diameter}"
            )
        return result

    def calculate_radiation_zones(self, flare_design: FlareDesign) -> dict[str, float]:
        """Calculate radiation zones around the flare.

        Args:
            flare_design: Flare design parameters

        Returns:
            Dictionary with zone distances (m)
        """
        if flare_design is None:
            raise ValueError("flare_design must be provided")
        zones = {
            "lethal": 0.0,  # 37.5 kW/m²
            "damage": 0.0,  # 12.5 kW/m²
            "safe": 0.0,  # 1.6 kW/m²
            "comfort": 0.0,  # 0.5 kW/m²
        }

        emissivity = FLARE_FLAME_EMISSIVITY
        heat_release = flare_design.heat_release

        # Calculate distances for each radiation level
        radiation_levels = {
            "lethal": RADIATION_LETHAL,
            "damage": RADIATION_DAMAGE,
            "safe": RADIATION_SAFE,
            "comfort": RADIATION_COMFORT,
        }

        for zone, level in radiation_levels.items():
            if level > 0:
                # Distance based on point source model
                distance = math.sqrt(emissivity * heat_release / (4 * math.pi * level))
                zones[zone] = distance

        return zones

    def calculate(
        self,
        total_flow: float,
        gas_composition: dict[str, float],
        temperature: float,
        pressure: float,
    ) -> FlareDesign:
        """Alias for calculate_flare_size fulfilling ProcessCalculator protocol."""
        return self.calculate_flare_size(
            total_flow=total_flow,
            gas_composition=gas_composition,
            temperature=temperature,
            pressure=pressure,
        )

    def calculate_combustion_efficiency(
        self,
        gas_composition: dict[str, float],
        temperature: float,
        pressure: float,
    ) -> float:
        """Calculate combustion efficiency.

        Args:
            gas_composition: Gas composition (mol%)
            temperature: Gas temperature (K)
            pressure: Gas pressure (bar)

        Returns:
            Combustion efficiency (0-1)

        Raises:
            ValueError: if ``temperature`` or ``pressure`` is not finite and
                positive, or ``gas_composition`` violates the same contract
                as :meth:`calculate_flare_size`.
        """
        # Simplified efficiency calculation
        if gas_composition is None:
            raise ValueError("gas_composition must be provided")
        _require_positive_finite("temperature", temperature)
        _require_positive_finite("pressure", pressure)
        fractions = _mole_fractions(gas_composition)
        efficiency = FLARE_BASE_EFFICIENCY  # Base efficiency

        h2_frac = fractions.get("H2", 0.0)
        co_frac = fractions.get("CO", 0.0)
        h2s_frac = fractions.get("H2S", 0.0)

        if h2_frac > FLARE_H2_THRESHOLD:
            efficiency += FLARE_H2_EFFICIENCY_BOOST

        if co_frac > FLARE_CO_THRESHOLD:
            efficiency -= FLARE_CO_EFFICIENCY_PENALTY

        if h2s_frac > FLARE_H2S_THRESHOLD:
            efficiency -= FLARE_H2S_EFFICIENCY_PENALTY

        # Temperature effects
        if temperature < FLARE_COLD_TEMP_K:
            efficiency -= FLARE_COLD_TEMP_PENALTY
        elif temperature > FLARE_HOT_TEMP_K:
            efficiency += FLARE_HOT_TEMP_BOOST

        return float(max(FLARE_MIN_EFFICIENCY, min(FLARE_MAX_EFFICIENCY, efficiency)))

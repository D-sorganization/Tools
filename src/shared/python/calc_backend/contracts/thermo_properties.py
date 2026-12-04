"""Typed ideal-gas mixture property contract shared by REST and MCP."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from shared.python.sidekick.calculators.thermo.thermo_properties import (
    MOLECULAR_WEIGHTS,
)

from .base import FiniteRequest

# 0 K on the Celsius scale. Temperature must stay strictly above this.
_ABSOLUTE_ZERO_C = -273.15


class ThermoPropertiesRequest(FiniteRequest):
    """Constant-Cp ideal-gas mixture at one temperature and pressure."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    temperature_c: float = Field(
        gt=_ABSOLUTE_ZERO_C, description="Mixture temperature [degC]"
    )
    pressure_kpa: float = Field(gt=0, description="Absolute pressure [kPa]")
    composition: dict[str, float] = Field(
        description="Species mole fractions or percentages [mol fraction]"
    )

    @model_validator(mode="after")
    def _composition_is_physical(self) -> ThermoPropertiesRequest:
        """Require known species and a positive composition total."""
        if not self.composition:
            raise ValueError("composition must be non-empty")
        unknown = sorted(
            species for species in self.composition if species not in MOLECULAR_WEIGHTS
        )
        if unknown:
            raise ValueError("unknown species: " + ", ".join(unknown))
        total = 0.0
        for species, fraction in self.composition.items():
            if fraction < 0.0:
                raise ValueError(f"{species} mole fraction must be >= 0")
            total += fraction
        if total <= 0.0:
            raise ValueError("composition must sum to a positive value")
        return self


class ThermoPropertiesResponse(FiniteRequest):
    """Constant-Cp departure from 298.15 K and 101325 Pa. Not a design approval."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    temperature_k: float = Field(gt=0, description="Absolute temperature [K]")
    pressure_pa: float = Field(gt=0, description="Absolute pressure [Pa]")
    molecular_weight_g_mol: float = Field(
        gt=0, description="Mixture molar mass [g/mol]"
    )
    molar_volume_m3_mol: float = Field(
        gt=0, description="Ideal-gas molar volume [m3/mol]"
    )
    density_kg_m3: float = Field(gt=0, description="Mass density [kg/m3]")
    enthalpy_j_mol: float = Field(description="Enthalpy relative to 298.15 K [J/mol]")
    entropy_j_molk: float = Field(
        description="Entropy relative to 298.15 K and 101325 Pa [J/(mol·K)]"
    )
    gibbs_energy_j_mol: float = Field(description="Gibbs energy H - TS [J/mol]")
    cp_j_molk: float = Field(
        gt=0, description="Mixture heat capacity at 298 K [J/(mol·K)]"
    )
    cv_j_molk: float = Field(gt=0, description="Cp minus R [J/(mol·K)]")
    gamma: float = Field(gt=1, description="Heat-capacity ratio Cp/Cv")
    database_used: Literal["ideal_gas"] = Field(
        description="Property model that produced the values"
    )

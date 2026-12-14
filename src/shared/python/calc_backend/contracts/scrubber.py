"""Pydantic contracts for scrubber calculator endpoints.  See issues #613, #6023."""

from __future__ import annotations

import math
from typing import Annotated, Final

from pydantic import Field, field_validator, model_validator

from .base import (
    GEOMETRY_REL_TOL,
    FiniteRequest,
    FiniteResponse,
    require_matches,
    require_not_above,
    require_supported_keys,
)

#: Acid gases ``calculate_caustic_requirement`` carries stoichiometry for. Any
#: other key is dropped by that lookup, so it must not reach the engine.
ACID_GAS_SPECIES: Final[tuple[str, ...]] = ("CO2", "HCl", "HF", "H2S", "SO2")

#: Exact definition of the international foot [m/ft]. ``column_diameter_m`` and
#: ``column_diameter_ft`` publish one diameter twice, so the contract pins the
#: factor to its exact definition instead of to the rounded published constant.
METRES_PER_FOOT: Final[float] = 0.3048

#: A removal rate is a mass flow; a negative one would create NaOH demand out of
#: nothing, which the engine rejects but only after the balance is already wrong.
_RemovalRateKgHr = Annotated[float, Field(ge=0)]


class ScrubberRequest(FiniteRequest):
    """Request model for packed-bed scrubber column sizing.

    Preconditions: every flow, temperature and pressure is finite, positive and
    in the unit its field name declares; ``acid_gas_removed_kg_hr`` names only
    gases the stoichiometry table knows, each with a non-negative rate.
    """

    gas_flow_kg_hr: float = Field(..., gt=0, description="Gas mass flow rate [kg/hr]")
    gas_temperature_k: float = Field(..., gt=0, description="Inlet gas temperature [K]")
    gas_pressure_pa: float = Field(..., gt=0, description="Gas pressure [Pa]")
    gas_molecular_weight: float = Field(
        ..., gt=0, description="Average gas molecular weight [kg/kmol]"
    )
    liquid_flow_kg_hr: float = Field(
        ..., gt=0, description="Liquid (scrubbing solution) flow rate [kg/hr]"
    )
    packing_type: str = Field(
        default="Metal Pall Rings",
        description="Packing type from database",
    )
    percent_of_flood: float = Field(
        default=70.0,
        gt=0,
        le=100,
        description="Design velocity as percent of flooding [%]",
    )
    acid_gas_removed_kg_hr: dict[str, _RemovalRateKgHr] = Field(
        default_factory=dict,
        description=(
            "Acid gas removal rates [kg/hr].  Keys must be from: "
            "HCl, SO2, H2S, HF, CO2 (case-insensitive)."
        ),
    )
    caustic_concentration_pct: float = Field(
        default=10.0, gt=0, le=50, description="NaOH solution concentration [wt%]"
    )

    @field_validator("acid_gas_removed_kg_hr")
    @classmethod
    def _reject_gases_without_stoichiometry(
        cls, value: dict[str, float]
    ) -> dict[str, float]:
        """Fail closed on a species the caustic balance cannot see (#6023).

        The engine folds keys to lower case before its lookup, so mixed case is
        accepted here too; an unknown species would otherwise vanish and report a
        caustic requirement that is too low.
        """
        require_supported_keys(
            value,
            ACID_GAS_SPECIES,
            label="acid_gas_removed_kg_hr",
            normalize=str.lower,
        )
        return value


class ScrubberResponse(FiniteResponse):
    """Response model for scrubber calculation.

    Invariants: every sizing output is finite and positive, the design velocity
    never exceeds the flooding velocity it is a percentage of, and the reported
    cross-section and imperial diameter both agree with the reported metric
    diameter -- one circle, two unit systems, one geometry.
    """

    gas_density_kg_m3: float = Field(..., gt=0, description="Gas density [kg/m3]")
    flooding_velocity_m_s: float = Field(
        ..., gt=0, description="Flooding velocity [m/s]"
    )
    design_velocity_m_s: float = Field(..., gt=0, description="Design velocity [m/s]")
    column_diameter_m: float = Field(..., gt=0, description="Column diameter [m]")
    column_diameter_ft: float = Field(..., gt=0, description="Column diameter [ft]")
    cross_section_m2: float = Field(..., gt=0, description="Cross-section [m2]")
    caustic_requirement: dict[str, Annotated[float, Field(ge=0)]] = Field(
        description=(
            "Caustic demand: naoh_pure_kg_hr and naoh_solution_kg_hr [kg/hr], "
            "naoh_solution_L_hr [L/hr], salt_produced_kg_hr [kg/hr]"
        )
    )

    @model_validator(mode="after")
    def _check_unit_and_geometry_consistency(self) -> ScrubberResponse:
        """Reject a sizing set whose members describe different columns."""
        require_not_above(
            self.design_velocity_m_s,
            self.flooding_velocity_m_s,
            label="design_velocity_m_s",
        )
        require_matches(
            self.cross_section_m2,
            math.pi / 4.0 * self.column_diameter_m**2,
            label="cross_section_m2",
            rel_tol=GEOMETRY_REL_TOL,
        )
        require_matches(
            self.column_diameter_ft * METRES_PER_FOOT,
            self.column_diameter_m,
            label="column_diameter_ft",
        )
        return self

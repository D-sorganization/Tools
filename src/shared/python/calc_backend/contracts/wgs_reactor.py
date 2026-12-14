"""Pydantic contracts for WGS reactor calculator endpoints.  See issues #613, #6023."""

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

#: Species the equilibrium balance reads. ``WGSReactorEngine`` looks each one up
#: by its exact chemical formula, so a key outside this set -- including a
#: lower-case ``co`` -- never enters the mole balance.
WGS_SPECIES: Final[tuple[str, ...]] = ("CO", "CO2", "H2", "H2O")

_MolarAmount = Annotated[float, Field(ge=0)]
_MolPercent = Annotated[float, Field(ge=0, le=100)]


class WGSReactorRequest(FiniteRequest):
    """Request model for WGS reactor equilibrium calculation.

    Preconditions: a finite positive temperature and pressure, a non-negative
    finite feed, and an inlet whose species all belong to the WGS system, so no
    declared amount is quietly left out of the balance.
    """

    inlet_composition: dict[str, _MolarAmount] = Field(
        ...,
        description=(
            "Inlet molar amounts on one consistent basis [mol].  The balance is "
            "scale-free, so mol% and mole-fraction inputs give the same "
            "conversion.  Keys must be from: CO, H2O, CO2, H2."
        ),
    )
    temperature_k: float = Field(..., gt=0, description="Reactor temperature [K]")
    pressure_bar: float = Field(..., gt=0, description="Reactor pressure [bar]")
    steam_ratio: float = Field(
        default=2.0, gt=0, description="Steam-to-CO molar ratio [mol/mol]"
    )
    feed_rate_kmol_hr: float = Field(
        default=0.0,
        ge=0,
        description="Feed rate [kmol/hr] (0 = skip reactor sizing)",
    )
    catalyst_type: str = Field(
        default="HTS", description="Catalyst type label for sizing lookup"
    )

    @field_validator("inlet_composition")
    @classmethod
    def _reject_species_outside_the_balance(
        cls, value: dict[str, float]
    ) -> dict[str, float]:
        """Fail closed on a feed the engine would drop (#6023)."""
        require_supported_keys(value, WGS_SPECIES, label="inlet_composition")
        return value


class WGSEquilibriumOut(FiniteResponse):
    """Equilibrium results from the WGS reaction.

    Invariants: conversion cannot exceed the CO that entered, the outlet is a
    mol% composition, and neither the H2/CO ratio nor K_eq can be negative.
    Conversion may be negative when the balance shifts backwards, so no lower
    bound is claimed for it.
    """

    conversion_pct: float = Field(
        ...,
        le=100,
        description="CO conversion [%]; negative when the shift runs in reverse",
    )
    composition: dict[str, _MolPercent] = Field(description="Outlet composition [mol%]")
    h2_co_ratio: float = Field(
        ..., ge=0, description="H2/CO molar ratio at equilibrium [mol/mol]"
    )
    equilibrium_constant: float = Field(
        ..., gt=0, description="K_eq at reactor temperature [-]"
    )
    heat_released_kj: float = Field(
        ...,
        description=(
            "Reaction heat for the converted CO on the declared feed basis [kJ]"
        ),
    )


class WGSSizingOut(FiniteResponse):
    """Reactor sizing results.

    Invariants: every dimension and rate is positive, the catalyst never fills
    more than the reactor, and the published volume is the volume of the
    published cylinder.
    """

    reactor_volume_m3: float = Field(..., gt=0, description="Reactor volume [m3]")
    catalyst_volume_m3: float = Field(..., gt=0, description="Catalyst volume [m3]")
    diameter_m: float = Field(..., gt=0, description="Reactor diameter [m]")
    length_m: float = Field(..., gt=0, description="Reactor length [m]")
    heat_duty_kw: float = Field(
        ..., description="Heat duty [kW]; negative when the shift runs in reverse"
    )
    ghsv: float = Field(..., gt=0, description="Gas hourly space velocity [Nm3/(h*m3)]")

    @model_validator(mode="after")
    def _check_volume_matches_geometry(self) -> WGSSizingOut:
        """Reject a sizing whose volume and geometry describe different beds.

        A volume that disagrees with its own bore and stroke is the TOOLS-10
        (#5801) failure mode: the reactor was sized 22.4x away from the cylinder
        the same response reported.
        """
        require_not_above(
            self.catalyst_volume_m3, self.reactor_volume_m3, label="catalyst_volume_m3"
        )
        require_matches(
            self.reactor_volume_m3,
            math.pi / 4.0 * self.diameter_m**2 * self.length_m,
            label="reactor_volume_m3",
            rel_tol=GEOMETRY_REL_TOL,
        )
        return self


class WGSReactorResponse(FiniteResponse):
    """Response model for WGS reactor calculation."""

    equilibrium: WGSEquilibriumOut
    sizing: WGSSizingOut | None = Field(
        default=None,
        description="Reactor sizing (None when feed_rate is 0)",
    )

"""Typed heat-exchanger LMTD contract shared by REST and MCP (Tools #6019).

Every physical input is a value+unit ``Quantity`` so a caller cannot smuggle
a dimensionally wrong unit (e.g. kinematic viscosity ``cSt`` for ``hot_cp``)
past the schema boundary. Outputs use the same wrapping in canonical units.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from .base import FiniteRequest, FiniteResponse

MassFlowUnit = Literal["kg/s", "kg/h", "lb/h"]
SpecificHeatUnit = Literal["J/(kg*K)", "kJ/(kg*K)", "BTU/(lb*degF)"]
TemperatureUnit = Literal["K", "degC", "degF"]
HeatTransferUnit = Literal["W/(m2*K)", "BTU/(h*ft2*degF)"]

_MASS_FLOW_TO_KG_S = {"kg/s": 1.0, "kg/h": 1.0 / 3600.0, "lb/h": 0.45359237 / 3600.0}
_SPECIFIC_HEAT_TO_J_PER_KG_K = {
    "J/(kg*K)": 1.0,
    "kJ/(kg*K)": 1000.0,
    # 1 BTU/(lb*degF) = 1055.05585262 J / (0.45359237 kg * 5/9 K).
    "BTU/(lb*degF)": 1055.05585262 / (0.45359237 * 5.0 / 9.0),
}
_U_TO_W_PER_M2_K = {
    "W/(m2*K)": 1.0,
    # 1 BTU/(h*ft2*degF) = 1055.05585262 J / (3600 s * 0.09290304 m2 * 5/9 K).
    "BTU/(h*ft2*degF)": 1055.05585262 / (3600.0 * 0.09290304 * (5.0 / 9.0)),
}


def _reject_non_finite(value: object) -> float:
    """Coerce a quantity value, rejecting booleans and non-finite tokens."""
    if isinstance(value, bool) or value is None:
        raise ValueError("quantity value must be a finite number")
    return float(value)  # type: ignore[arg-type]  # allow_inf_nan rejects NaN/Inf.


class _Quantity(FiniteRequest, ABC):
    """Base quantity: one finite numeric value plus its unit."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    value: float
    unit: str

    @field_validator("value", mode="before")
    @classmethod
    def _finite_value(cls, value: object) -> float:
        return _reject_non_finite(value)

    @abstractmethod
    def to_si(self) -> float:
        """Return this quantity converted to its canonical SI unit."""


class MassFlowQuantity(_Quantity):
    """Mass flow rate; converts to kg/s."""

    unit: MassFlowUnit

    def to_si(self) -> float:
        """Return mass flow [kg/s]."""
        return self.value * _MASS_FLOW_TO_KG_S[self.unit]


class SpecificHeatQuantity(_Quantity):
    """Specific heat; converts to J/(kg*K)."""

    unit: SpecificHeatUnit

    def to_si(self) -> float:
        """Return specific heat [J/(kg*K)]."""
        return self.value * _SPECIFIC_HEAT_TO_J_PER_KG_K[self.unit]


class AbsoluteTemperatureQuantity(_Quantity):
    """Absolute temperature; converts to K."""

    unit: TemperatureUnit

    def to_si(self) -> float:
        """Return temperature [K]."""
        if self.unit == "K":
            return self.value
        if self.unit == "degC":
            return self.value + 273.15
        return (self.value - 32.0) * (5.0 / 9.0) + 273.15


class HeatTransferCoeffQuantity(_Quantity):
    """Overall coefficient U; converts to W/(m2*K)."""

    unit: HeatTransferUnit

    def to_si(self) -> float:
        """Return U [W/(m2*K)]."""
        return self.value * _U_TO_W_PER_M2_K[self.unit]


class HeatExchangerLmtdRequest(FiniteRequest):
    """LMTD inputs (Bergman et al., Incropera's Principles of Heat Transfer).

    Preconditions: positive mass flow, specific heat and U; hot stream cools
    (t_hot_in > t_hot_out); correction factor in (0, 1].
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    arrangement: Literal["COUNTER_CURRENT", "CO_CURRENT"] = Field(
        description="Flow arrangement: COUNTER_CURRENT or CO_CURRENT"
    )
    hot_mass_flow: MassFlowQuantity = Field(description="Hot mass flow [kg/s]")
    hot_cp: SpecificHeatQuantity = Field(description="Hot specific heat [J/(kg*K)]")
    t_hot_in: AbsoluteTemperatureQuantity = Field(description="Hot inlet [K]")
    t_hot_out: AbsoluteTemperatureQuantity = Field(description="Hot outlet [K]")
    t_cold_in: AbsoluteTemperatureQuantity = Field(description="Cold inlet [K]")
    t_cold_out: AbsoluteTemperatureQuantity = Field(description="Cold outlet [K]")
    overall_u: HeatTransferCoeffQuantity = Field(description="Overall U [W/(m2*K)]")
    correction_factor_f: float = Field(
        default=1.0, gt=0, le=1.0, description="LMTD correction factor F [-]"
    )

    def approaches_k(self) -> tuple[float, float]:
        """Return terminal approaches (delta_t_1, delta_t_2) [K].

        Counter-current pairs hot-in with cold-out; co-current pairs each
        hot end with the cold end at the same exchanger end.
        """
        t_hot_in = self.t_hot_in.to_si()
        t_hot_out = self.t_hot_out.to_si()
        t_cold_in = self.t_cold_in.to_si()
        t_cold_out = self.t_cold_out.to_si()
        if self.arrangement == "COUNTER_CURRENT":
            return t_hot_in - t_cold_out, t_hot_out - t_cold_in
        return t_hot_in - t_cold_in, t_hot_out - t_cold_out


class _OutputQuantity(FiniteResponse):
    """Canonical-unit output quantity."""

    value: float = Field(ge=0, description="Magnitude in the canonical unit")
    unit: str


class HeatDutyQuantity(_OutputQuantity):
    """Heat duty in watts."""

    unit: Literal["W"] = "W"


class TemperatureDifferenceQuantity(_OutputQuantity):
    """Temperature difference / LMTD in kelvin."""

    unit: Literal["K"] = "K"


class AreaQuantity(_OutputQuantity):
    """Required area in square metres."""

    unit: Literal["m2"] = "m2"


class HeatExchangerLmtdResponse(FiniteResponse):
    """Finite LMTD results in canonical units (W, K, m2)."""

    heat_duty: HeatDutyQuantity = Field(description="Heat duty [W]")
    delta_t_1: TemperatureDifferenceQuantity = Field(description="Approach 1 [K]")
    delta_t_2: TemperatureDifferenceQuantity = Field(description="Approach 2 [K]")
    lmtd: TemperatureDifferenceQuantity = Field(description="LMTD [K]")
    required_area: AreaQuantity = Field(description="Required area [m2]")


__all__ = [
    "AbsoluteTemperatureQuantity",
    "HeatDutyQuantity",
    "HeatExchangerLmtdRequest",
    "HeatExchangerLmtdResponse",
    "HeatTransferCoeffQuantity",
    "MassFlowQuantity",
    "SpecificHeatQuantity",
]

"""Typed two-stage PSA mass-balance contract shared by REST and MCP."""

from __future__ import annotations

from pydantic import ConfigDict, Field, model_validator

from .base import FiniteRequest

_REQUIRED_SPECIES = frozenset({"H2", "O2"})


class PSAComponentInput(FiniteRequest):
    """One species in the fresh feed, with stage removal percentages."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1, description="Species name")
    feed_pct: float = Field(ge=0, description="Fresh-feed share [%]")
    stage1_removal_pct: float = Field(ge=0, le=100, description="Stage 1 removal [%]")
    stage2_removal_pct: float = Field(ge=0, le=100, description="Stage 2 removal [%]")


class PSAMassBalanceRequest(FiniteRequest):
    """Algebraic two-stage PSA balance. Components default to the Excel slate."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    total_feed_scfm: float = Field(gt=0, description="Fresh feed [SCFM]")
    s2_tail_recycle_frac: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="Stage 2 tail recycled to the feed [fraction]",
    )
    product_recycle_frac: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Gross product recycled to the feed [fraction]",
    )
    components: list[PSAComponentInput] | None = Field(
        default=None,
        description="Species slate. Omit to use the Excel base-case slate.",
    )

    @model_validator(mode="after")
    def _components_can_close_a_balance(self) -> PSAMassBalanceRequest:
        """Require H2 and O2 so recovery, purity, and tail oxygen are defined."""
        if self.components is None:
            return self
        if not self.components:
            raise ValueError("components must be non-empty when provided")
        names = [item.name for item in self.components]
        if len(names) != len(set(names)):
            raise ValueError("component names must be unique")
        missing = sorted(_REQUIRED_SPECIES - set(names))
        if missing:
            raise ValueError(f"components must include {', '.join(missing)}")
        if sum(item.feed_pct for item in self.components) <= 0.0:
            raise ValueError("component feed percentages must sum to > 0")
        return self


class PSAMassBalanceResponse(FiniteRequest):
    """Stream metrics from the algebraic PSA balance. Not a design approval."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    h2_recovery_pct: float = Field(description="Net H2 recovered from fresh feed [%]")
    h2_purity_pct: float = Field(description="Hydrogen in the net product [%]")
    total_net_product_scfm: float = Field(description="Net product flow [SCFM]")
    total_exhaust_scfm: float = Field(description="Stage 1 exhaust flow [SCFM]")
    total_s2_tail_vent_scfm: float = Field(description="Vented stage 2 tail [SCFM]")
    mass_balance_error: float = Field(
        description="Fresh feed minus exhaust, vent, and net product [SCFM]"
    )
    s2_tail_h2_pct: float = Field(description="Hydrogen in the stage 2 tail [%]")
    s2_tail_o2_pct: float = Field(description="Oxygen in the stage 2 tail [%]")
    flammability_status: str = Field(
        description="Tail-gas status from the PSA flammability screen"
    )

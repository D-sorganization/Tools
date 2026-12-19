"""Shared types and validated inputs for the impact-basin parity gate (#6449).

Split out of :mod:`.impact_basin_parity_gate` to meet the file-size budget;
the gate module re-exports every public name defined here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "ALPHA_LIMIT_RAD",
    "GRAZING_EPS_MAX",
    "PARITY_TOL_MAX",
    "BasinCellInput",
    "BasinCellResult",
    "BasinParityReport",
    "ImpactBasinGateError",
    "ImpactOutcome",
]


ALPHA_LIMIT_RAD: float = math.pi / 4.0
GRAZING_EPS_MAX: float = 1e-6
PARITY_TOL_MAX: float = 1e-6


class ImpactBasinGateError(ValueError):
    """Precondition, domain, or parity-gate failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class ImpactOutcome(StrEnum):
    """Discrete impact-basin classification outcomes."""

    FREE_FLIGHT = "free_flight"
    GRAZING_TANGENCY = "grazing_tangency"
    SINGLE_IMPACT = "single_impact"
    CHATTERING_CAPTURE = "chattering_capture"


def _canon_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _require_f64(name: str, val: object) -> float:
    if isinstance(val, bool):
        raise ImpactBasinGateError("BOOL_NOT_ALLOWED", f"{name} must not be bool")
    if not isinstance(val, (int, float)):
        raise ImpactBasinGateError(
            "INVALID_SCALAR", f"{name} must be a real scalar, got {type(val).__name__}"
        )
    try:
        out = float(val)
    except OverflowError as exc:
        raise ImpactBasinGateError(
            "INVALID_SCALAR", f"{name} is out of float64 range"
        ) from exc
    if not math.isfinite(out):
        raise ImpactBasinGateError(
            "INVALID_SCALAR", f"{name} must be finite, got {val!r}"
        )
    return _canon_zero(out)


@dataclass(frozen=True, slots=True)
class BasinCellInput:
    """Validated SI inputs for a single impact-map cell."""

    alpha_rad: float
    initial_clearance_m: float
    normal_velocity_m_s: float
    restitution: float
    t_max_s: float
    g0_m_s2: float = 9.80665
    grazing_eps: float = 1e-9

    def __post_init__(self) -> None:
        alpha = _require_f64("alpha_rad", self.alpha_rad)
        clearance = _require_f64("initial_clearance_m", self.initial_clearance_m)
        v_n0 = _require_f64("normal_velocity_m_s", self.normal_velocity_m_s)
        rest = _require_f64("restitution", self.restitution)
        t_max = _require_f64("t_max_s", self.t_max_s)
        g0 = _require_f64("g0_m_s2", self.g0_m_s2)
        eps = _require_f64("grazing_eps", self.grazing_eps)

        if abs(alpha) > ALPHA_LIMIT_RAD:
            raise ImpactBasinGateError(
                "TILT_OUT_OF_DOMAIN", f"abs(alpha_rad)={abs(alpha)} exceeds pi/4"
            )
        if rest < 0.0 or rest > 1.0:
            raise ImpactBasinGateError(
                "RESTITUTION_OUT_OF_DOMAIN", f"restitution={rest} not in [0, 1]"
            )
        if clearance <= 0.0 or t_max <= 0.0 or g0 <= 0.0 or eps <= 0.0 or v_n0 < 0.0:
            raise ImpactBasinGateError(
                "DOMAIN_BOUND_VIOLATION",
                "clearance, t_max, g0, grazing_eps must be > 0 and v_n0 >= 0",
            )
        if eps > GRAZING_EPS_MAX:
            raise ImpactBasinGateError(
                "DOMAIN_BOUND_VIOLATION",
                f"grazing_eps={eps} exceeds cap {GRAZING_EPS_MAX}",
            )

        object.__setattr__(self, "alpha_rad", alpha)
        object.__setattr__(self, "initial_clearance_m", clearance)
        object.__setattr__(self, "normal_velocity_m_s", v_n0)
        object.__setattr__(self, "restitution", rest)
        object.__setattr__(self, "t_max_s", t_max)
        object.__setattr__(self, "g0_m_s2", g0)
        object.__setattr__(self, "grazing_eps", eps)


def _require_optional_time(name: str, val: object) -> float | None:
    if val is None:
        return None
    return _require_f64(name, val)


@dataclass(frozen=True, slots=True)
class BasinCellResult:
    """Reference classification and event-timing outputs for one cell."""

    outcome: ImpactOutcome
    discriminant: float
    t_impact_s: float | None
    t_capture_s: float | None
    impact_speed_m_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, ImpactOutcome):
            raise ImpactBasinGateError(
                "INVALID_OUTCOME_LABEL",
                f"outcome must be an ImpactOutcome, got {type(self.outcome).__name__}",
            )
        disc = _require_f64("discriminant", self.discriminant)
        speed = _require_f64("impact_speed_m_s", self.impact_speed_m_s)
        t1 = _require_optional_time("t_impact_s", self.t_impact_s)
        tcap = _require_optional_time("t_capture_s", self.t_capture_s)
        for name, val in (("t_impact_s", t1), ("t_capture_s", tcap)):
            if val is not None and val < 0.0:
                raise ImpactBasinGateError(
                    "POSTCONDITION_VIOLATION", f"{name} must be >= 0"
                )
        if speed < 0.0:
            raise ImpactBasinGateError(
                "POSTCONDITION_VIOLATION", "impact_speed_m_s must be >= 0"
            )
        mismatch = ImpactBasinGateError(
            "POSTCONDITION_VIOLATION",
            f"fields inconsistent with outcome {self.outcome.value}",
        )
        if self.outcome is ImpactOutcome.FREE_FLIGHT:
            if t1 is not None or tcap is not None or speed != 0.0:
                raise mismatch
        elif self.outcome is ImpactOutcome.GRAZING_TANGENCY:
            if t1 is None or tcap is not None or speed != 0.0:
                raise mismatch
        elif self.outcome is ImpactOutcome.SINGLE_IMPACT:
            if t1 is None or t1 <= 0.0 or tcap is not None or speed <= 0.0:
                raise mismatch
        elif self.outcome is ImpactOutcome.CHATTERING_CAPTURE:
            if t1 is None or tcap is None or t1 <= 0.0 or tcap < t1 or speed <= 0.0:
                raise mismatch
        object.__setattr__(self, "discriminant", disc)
        object.__setattr__(self, "impact_speed_m_s", speed)
        object.__setattr__(self, "t_impact_s", t1)
        object.__setattr__(self, "t_capture_s", tcap)


@dataclass(frozen=True, slots=True)
class BasinParityReport:
    """Summary of a passing batch parity verification."""

    passed: bool
    cells_checked: int
    max_disc_err: float
    max_time_err: float
    max_speed_err: float

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise ImpactBasinGateError("INVALID_SCALAR", "passed must be bool")
        if isinstance(self.cells_checked, bool) or not isinstance(
            self.cells_checked, int
        ):
            raise ImpactBasinGateError("INVALID_SCALAR", "cells_checked must be an int")
        if self.cells_checked < 0 or (self.passed and self.cells_checked < 1):
            raise ImpactBasinGateError(
                "INVALID_SCALAR", "cells_checked must be >= 1 for a passing report"
            )
        for name in ("max_disc_err", "max_time_err", "max_speed_err"):
            err = _require_f64(name, getattr(self, name))
            if err < 0.0:
                raise ImpactBasinGateError("INVALID_SCALAR", f"{name} must be >= 0")
            object.__setattr__(self, name, err)

"""Plane Tilts Phase 2 impact-map grazing-bifurcation & basin parity gate (#6383).

Provides a ``python -O``-safe, stdlib-only float64 reference classifier and
parity verifier for the four planar impact basins (``free_flight``,
``grazing_tangency``, ``single_impact``, and ``chattering_capture``).

Geometry/sign convention (audit #6449 F1): the plane is a floor at normal
clearance ``h > 0``; the body approaches it at ``v_n0 >= 0`` while gravity
``g_perp = g0*cos(|alpha|) > 0`` accelerates it toward the floor, so
``s(t) = h - v_n0*t - g_perp*t^2/2`` and the discriminant is
``v_n0^2 + 2*g_perp*h`` (always positive for ``h > 0``). Rebounds leave the
floor against gravity and therefore return, so Zeno chattering capture is
physically reachable. ``grazing_tangency`` is retained in the outcome enum
for parity-schema compatibility but is unreachable for ``h > 0`` under this
sign convention (it would require an impact speed of exactly zero).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
    "classify_impact_basin",
    "verify_basin_parity",
]

ALPHA_LIMIT_RAD: float = math.pi / 4.0
GRAZING_EPS_MAX: float = 1e-6
PARITY_TOL_MAX: float = 1e-6
_CANDIDATE_KEYS: frozenset[str] = frozenset(
    {
        "outcome",
        "discriminant",
        "t_impact_s",
        "t_capture_s",
        "impact_speed_m_s",
    }
)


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


def _disc_scale(inp: BasinCellInput) -> float:
    """Conditioning scale of ``v^2 + 2*g_perp*h`` recomputed from the inputs.

    Float64 rounding error in the discriminant scales with the larger term,
    not with the result alone. Both the grazing band and parity tolerances
    derive from this recomputed (never candidate-derived) scale.
    """
    g_perp = inp.g0_m_s2 * math.cos(abs(inp.alpha_rad))
    v = inp.normal_velocity_m_s
    return max(v * v, 2.0 * g_perp * inp.initial_clearance_m)


def _validate_result_postconditions(res: BasinCellResult, t_max_s: float) -> None:
    if not math.isfinite(res.discriminant) or not math.isfinite(res.impact_speed_m_s):
        raise ImpactBasinGateError(
            "POSTCONDITION_VIOLATION", "non-finite scalar in result"
        )
    if res.outcome is ImpactOutcome.FREE_FLIGHT:
        if (
            res.t_impact_s is not None
            or res.t_capture_s is not None
            or res.impact_speed_m_s != 0.0
        ):
            raise ImpactBasinGateError(
                "POSTCONDITION_VIOLATION", "invalid free_flight invariants"
            )
    elif res.outcome is ImpactOutcome.GRAZING_TANGENCY:
        if (
            res.t_impact_s is None
            or not (0.0 <= res.t_impact_s <= t_max_s)
            or res.t_capture_s is not None
            or res.impact_speed_m_s != 0.0
        ):
            raise ImpactBasinGateError(
                "POSTCONDITION_VIOLATION", "invalid grazing invariants"
            )
    elif res.outcome is ImpactOutcome.SINGLE_IMPACT:
        if (
            res.t_impact_s is None
            or not (0.0 < res.t_impact_s <= t_max_s)
            or res.t_capture_s is not None
            or res.impact_speed_m_s <= 0.0
            or res.discriminant <= 0.0
            or not math.isclose(
                res.impact_speed_m_s,
                math.sqrt(res.discriminant),
                rel_tol=1e-12,
                abs_tol=0.0,
            )
        ):
            raise ImpactBasinGateError(
                "POSTCONDITION_VIOLATION", "invalid single_impact invariants"
            )
    elif res.outcome is ImpactOutcome.CHATTERING_CAPTURE:
        if (
            res.t_impact_s is None
            or res.t_capture_s is None
            or not (0.0 < res.t_impact_s <= res.t_capture_s <= t_max_s)
            or res.impact_speed_m_s <= 0.0
            or res.discriminant <= 0.0
            or not math.isclose(
                res.impact_speed_m_s,
                math.sqrt(res.discriminant),
                rel_tol=1e-12,
                abs_tol=0.0,
            )
        ):
            raise ImpactBasinGateError(
                "POSTCONDITION_VIOLATION", "invalid chattering invariants"
            )


def classify_impact_basin(inp: BasinCellInput) -> BasinCellResult:
    """Classify a single planar impact cell and compute exact event timings."""
    if not isinstance(inp, BasinCellInput):
        raise ImpactBasinGateError("INVALID_INPUT", "inp must be a BasinCellInput")

    g_perp = inp.g0_m_s2 * math.cos(abs(inp.alpha_rad))
    # Floor gravity accelerates the approach: disc = v^2 + 2*g_perp*h > 0.
    disc = _canon_zero(
        inp.normal_velocity_m_s * inp.normal_velocity_m_s
        + 2.0 * g_perp * inp.initial_clearance_m
    )
    if not math.isfinite(disc):
        raise ImpactBasinGateError(
            "POSTCONDITION_VIOLATION", "non-finite discriminant (overflow)"
        )
    v_imp = _canon_zero(math.sqrt(disc))
    if not math.isfinite(v_imp):
        raise ImpactBasinGateError(
            "POSTCONDITION_VIOLATION", "non-finite impact speed (overflow)"
        )
    denom = inp.normal_velocity_m_s + v_imp
    if denom == 0.0 or not math.isfinite(denom):
        raise ImpactBasinGateError(
            "POSTCONDITION_VIOLATION", "degenerate impact-time denominator"
        )
    t_1 = _canon_zero((2.0 * inp.initial_clearance_m) / denom)
    if not math.isfinite(t_1):
        raise ImpactBasinGateError(
            "POSTCONDITION_VIOLATION", "non-finite impact time (overflow)"
        )

    # grazing_eps scales with the larger discriminant term so the band is
    # relative to the velocity/clearance magnitude, never a bare absolute.
    # With eps capped at 1e-6 and disc >= disc_scale, grazing is unreachable
    # for h > 0; the branch is retained for enum/schema completeness.
    disc_scale = _disc_scale(inp)
    grazing_eps_eff = inp.grazing_eps * disc_scale
    if disc <= grazing_eps_eff:
        if t_1 <= inp.t_max_s:
            res = BasinCellResult(ImpactOutcome.GRAZING_TANGENCY, disc, t_1, None, 0.0)
        else:
            res = BasinCellResult(ImpactOutcome.FREE_FLIGHT, disc, None, None, 0.0)
    elif disc > grazing_eps_eff:
        if t_1 > inp.t_max_s:
            res = BasinCellResult(ImpactOutcome.FREE_FLIGHT, disc, None, None, 0.0)
        elif inp.restitution < 1.0:
            t_cap = _canon_zero(
                t_1
                + (2.0 * inp.restitution * v_imp) / (g_perp * (1.0 - inp.restitution))
            )
            if t_cap <= inp.t_max_s:
                res = BasinCellResult(
                    ImpactOutcome.CHATTERING_CAPTURE, disc, t_1, t_cap, v_imp
                )
            else:
                res = BasinCellResult(
                    ImpactOutcome.SINGLE_IMPACT, disc, t_1, None, v_imp
                )
        else:
            res = BasinCellResult(ImpactOutcome.SINGLE_IMPACT, disc, t_1, None, v_imp)
    else:
        res = BasinCellResult(ImpactOutcome.FREE_FLIGHT, disc, None, None, 0.0)

    _validate_result_postconditions(res, inp.t_max_s)
    return res


def _parse_outcome(raw: object) -> ImpactOutcome:
    if isinstance(raw, ImpactOutcome):
        return raw
    if isinstance(raw, str):
        try:
            return ImpactOutcome(raw)
        except ValueError as exc:
            raise ImpactBasinGateError(
                "INVALID_OUTCOME_LABEL", f"unknown outcome label {raw!r}"
            ) from exc
    raise ImpactBasinGateError(
        "INVALID_OUTCOME_LABEL", f"invalid outcome type {type(raw).__name__}"
    )


def _optional_time_err(name: str, cand_val: object, ref_val: float | None) -> float:
    if cand_val is None and ref_val is None:
        return 0.0
    if cand_val is None or ref_val is None:
        raise ImpactBasinGateError(
            "PARITY_TOLERANCE_EXCEEDED",
            f"{name} presence mismatch: cand={cand_val!r}, ref={ref_val!r}",
        )
    cand_time = _require_f64(name, cand_val)
    if cand_time < 0.0:
        raise ImpactBasinGateError(
            "INVALID_CANDIDATE", f"{name} must be >= 0, got {cand_time}"
        )
    return abs(cand_time - ref_val)


def _require_sequence(name: str, val: object, code: str) -> Sequence[object]:
    if isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise ImpactBasinGateError(
            code, f"{name} must be a Sequence, got {type(val).__name__}"
        )
    return val


def verify_basin_parity(
    inputs: Sequence[BasinCellInput],
    candidates: Sequence[Mapping[str, object]],
    *,
    disc_tol: float = 1e-9,
    time_tol: float = 1e-9,
    speed_tol: float = 1e-9,
) -> BasinParityReport:
    """Verify candidate basin outputs against the float64 reference classifier."""
    d_tol = _require_f64("disc_tol", disc_tol)
    t_tol = _require_f64("time_tol", time_tol)
    s_tol = _require_f64("speed_tol", speed_tol)
    if d_tol < 0.0 or t_tol < 0.0 or s_tol < 0.0:
        raise ImpactBasinGateError("DOMAIN_BOUND_VIOLATION", "tolerances must be >= 0")
    if d_tol > PARITY_TOL_MAX or t_tol > PARITY_TOL_MAX or s_tol > PARITY_TOL_MAX:
        raise ImpactBasinGateError(
            "DOMAIN_BOUND_VIOLATION",
            f"tolerances must be <= {PARITY_TOL_MAX} (non-widening cap)",
        )

    _require_sequence("inputs", inputs, "INVALID_INPUT")
    _require_sequence("candidates", candidates, "INVALID_CANDIDATE")
    if len(inputs) == 0 or len(inputs) != len(candidates):
        raise ImpactBasinGateError(
            "BATCH_LENGTH_MISMATCH",
            f"inputs ({len(inputs)}) and candidates ({len(candidates)}) "
            "must be non-empty and equal",
        )

    max_disc_err = 0.0
    max_time_err = 0.0
    max_speed_err = 0.0

    for idx, (inp, cand) in enumerate(zip(inputs, candidates, strict=True)):
        if not isinstance(cand, Mapping):
            raise ImpactBasinGateError(
                "INVALID_CANDIDATE", f"candidate[{idx}] must be a Mapping"
            )
        if set(cand.keys()) != _CANDIDATE_KEYS:
            raise ImpactBasinGateError(
                "INVALID_CANDIDATE",
                f"candidate[{idx}] keys must be exactly {sorted(_CANDIDATE_KEYS)}, "
                f"got {sorted(str(k) for k in cand.keys())}",
            )
        cand_outcome = _parse_outcome(cand.get("outcome"))
        ref = classify_impact_basin(inp)
        if cand_outcome is not ref.outcome:
            raise ImpactBasinGateError(
                "BASIN_CLASSIFICATION_MISMATCH",
                f"cell {idx}: expected {ref.outcome.value}, got {cand_outcome.value}",
            )

        cand_disc = _require_f64("discriminant", cand.get("discriminant"))
        cand_speed = _require_f64("impact_speed_m_s", cand.get("impact_speed_m_s"))
        if cand_disc < 0.0 or cand_speed < 0.0:
            raise ImpactBasinGateError(
                "INVALID_CANDIDATE",
                f"cell {idx}: discriminant and impact speed must be >= 0, "
                f"got disc={cand_disc}, speed={cand_speed}",
            )
        disc_err = abs(cand_disc - ref.discriminant)
        speed_err = abs(cand_speed - ref.impact_speed_m_s)
        t1_err = _optional_time_err(
            "t_impact_s", cand.get("t_impact_s"), ref.t_impact_s
        )
        tcap_err = _optional_time_err(
            "t_capture_s", cand.get("t_capture_s"), ref.t_capture_s
        )
        time_err = max(t1_err, tcap_err)

        # Tolerances scale with the conditioning scale recomputed from the
        # inputs (never candidate magnitude, never |ref.discriminant|):
        # near grazing |disc| ~ 0 while its float64 error is ~ulp(disc_scale).
        # Speed propagates through sqrt(disc), so it scales by sqrt(disc_scale).
        disc_scale = _disc_scale(inp)
        disc_lim = d_tol * disc_scale
        speed_lim = s_tol * max(1.0, math.sqrt(disc_scale))
        time_scale = max(
            1.0,
            abs(ref.t_impact_s or 0.0),
            abs(ref.t_capture_s or 0.0),
        )
        if (
            disc_err > disc_lim
            or time_err > t_tol * time_scale
            or speed_err > speed_lim
        ):
            raise ImpactBasinGateError(
                "PARITY_TOLERANCE_EXCEEDED",
                f"cell {idx} exceeded tolerances: "
                f"disc={disc_err}, time={time_err}, speed={speed_err}",
            )

        max_disc_err = max(max_disc_err, disc_err)
        max_time_err = max(max_time_err, time_err)
        max_speed_err = max(max_speed_err, speed_err)

    return BasinParityReport(
        passed=True,
        cells_checked=len(inputs),
        max_disc_err=_canon_zero(max_disc_err),
        max_time_err=_canon_zero(max_time_err),
        max_speed_err=_canon_zero(max_speed_err),
    )

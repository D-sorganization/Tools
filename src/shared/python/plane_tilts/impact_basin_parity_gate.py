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

from .impact_basin_types import (
    ALPHA_LIMIT_RAD,
    GRAZING_EPS_MAX,
    PARITY_TOL_MAX,
    BasinCellInput,
    BasinCellResult,
    BasinParityReport,
    ImpactBasinGateError,
    ImpactOutcome,
    _canon_zero,
    _require_f64,
)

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

_CANDIDATE_KEYS: frozenset[str] = frozenset(
    {
        "outcome",
        "discriminant",
        "t_impact_s",
        "t_capture_s",
        "impact_speed_m_s",
    }
)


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
    if not math.isfinite(g_perp) or g_perp <= 0.0:
        raise ImpactBasinGateError(
            "POSTCONDITION_VIOLATION",
            "degenerate normal gravity g_perp (underflow/overflow)",
        )
    # Floor gravity accelerates the approach: disc = v^2 + 2*g_perp*h > 0.
    disc = _canon_zero(
        inp.normal_velocity_m_s * inp.normal_velocity_m_s
        + 2.0 * g_perp * inp.initial_clearance_m
    )
    if not math.isfinite(disc) or disc <= 0.0:
        raise ImpactBasinGateError(
            "POSTCONDITION_VIOLATION",
            "degenerate discriminant (underflow/overflow)",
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
            cap_denom = g_perp * (1.0 - inp.restitution)
            if not math.isfinite(cap_denom) or cap_denom <= 0.0:
                raise ImpactBasinGateError(
                    "POSTCONDITION_VIOLATION",
                    "degenerate capture-time denominator (underflow/overflow)",
                )
            t_cap = _canon_zero(t_1 + (2.0 * inp.restitution * v_imp) / cap_denom)
            if not math.isfinite(t_cap):
                raise ImpactBasinGateError(
                    "POSTCONDITION_VIOLATION",
                    "non-finite capture time (overflow)",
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


def _optional_time_err(
    name: str, cand_val: object, ref_val: float | None
) -> tuple[float, float | None]:
    if cand_val is None and ref_val is None:
        return 0.0, None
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
    return abs(cand_time - ref_val), cand_time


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
    if d_tol <= 0.0 or t_tol <= 0.0 or s_tol <= 0.0:
        raise ImpactBasinGateError("DOMAIN_BOUND_VIOLATION", "tolerances must be > 0")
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
        # Structural postconditions are exact, not tolerance-scaled: a
        # non-impacting outcome has exactly zero impact speed, and an
        # impacting outcome has positive discriminant and impact speed.
        # Scaled tolerances must never admit a forged zero/nonzero speed.
        if ref.outcome in (ImpactOutcome.FREE_FLIGHT, ImpactOutcome.GRAZING_TANGENCY):
            if cand_speed != 0.0:
                raise ImpactBasinGateError(
                    "INVALID_CANDIDATE",
                    f"cell {idx}: {ref.outcome.value} impact speed must be 0, "
                    f"got {cand_speed}",
                )
        elif cand_disc <= 0.0 or cand_speed <= 0.0:
            raise ImpactBasinGateError(
                "INVALID_CANDIDATE",
                f"cell {idx}: {ref.outcome.value} requires positive discriminant "
                f"and impact speed, got disc={cand_disc}, speed={cand_speed}",
            )
        disc_err = abs(cand_disc - ref.discriminant)
        speed_err = abs(cand_speed - ref.impact_speed_m_s)
        t1_err, cand_t1 = _optional_time_err(
            "t_impact_s", cand.get("t_impact_s"), ref.t_impact_s
        )
        tcap_err, cand_tcap = _optional_time_err(
            "t_capture_s", cand.get("t_capture_s"), ref.t_capture_s
        )
        # Structural time postconditions are exact: impacting outcomes
        # require t_impact > 0 and capture cannot precede impact.
        if ref.outcome in (
            ImpactOutcome.SINGLE_IMPACT,
            ImpactOutcome.CHATTERING_CAPTURE,
        ) and (cand_t1 is None or cand_t1 <= 0.0):
            raise ImpactBasinGateError(
                "INVALID_CANDIDATE",
                f"cell {idx}: {ref.outcome.value} t_impact_s must be > 0, "
                f"got {cand_t1}",
            )
        if cand_t1 is not None and cand_tcap is not None and cand_tcap < cand_t1:
            raise ImpactBasinGateError(
                "INVALID_CANDIDATE",
                f"cell {idx}: t_capture_s ({cand_tcap}) precedes "
                f"t_impact_s ({cand_t1})",
            )
        time_err = max(t1_err, tcap_err)

        # Tolerances scale with the conditioning scale recomputed from the
        # inputs (never candidate magnitude, never |ref.discriminant|):
        # near grazing |disc| ~ 0 while its float64 error is ~ulp(disc_scale).
        # Speed propagates through sqrt(disc), so it scales by sqrt(disc_scale).
        disc_scale = _disc_scale(inp)
        disc_lim = d_tol * disc_scale
        # No bare absolute floor: a max(1.0, ...) term would admit forged
        # candidates orders of magnitude off at tiny SI scales. Speed scales
        # by sqrt(disc_scale) (its conditioning scale) and each time by its
        # own recomputed reference magnitude (never a shared max, which
        # would admit a forged t_impact when t_capture >> t_impact).
        speed_lim = s_tol * math.sqrt(disc_scale)
        t1_lim = t_tol * abs(ref.t_impact_s or 0.0)
        tcap_lim = t_tol * abs(ref.t_capture_s or 0.0)
        if (
            disc_err > disc_lim
            or t1_err > t1_lim
            or tcap_err > tcap_lim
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

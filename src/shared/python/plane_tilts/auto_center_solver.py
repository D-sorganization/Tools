"""Bracketed Auto-Center tilt solver: a pure-Python oracle for the web lab (#6383).

The web lab (``planeTiltsAutoCenter.ts``) picks the spin-axis tilt that cancels the
landing lateral offset with Illinois-modified regula falsi on a bracket. This module is
the independent Python statement of that contract over any landing model, so the
two implementations can be compared on the same residual function.

The solve is fail-closed: it returns a tilt whose residual meets the tolerance or raises
:class:`AutoCenterError`; it never returns an unconverged iterate. Every guard is an
explicit ``if ...: raise`` so ``python -O`` keeps them. The module is pure: no I/O, RNG
or clocks.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np

__all__ = [
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_RESIDUAL_TOL_M",
    "MAX_ITERATIONS_CEILING",
    "MAX_RESIDUAL_TOL_M",
    "AutoCenterError",
    "AutoCenterResult",
    "solve_auto_center_tilt",
    "verify_auto_center_result",
]

MAX_TILT_RAD = math.pi / 2.0
MAX_ITERATIONS_CEILING = 100
DEFAULT_MAX_ITERATIONS = 50
MAX_RESIDUAL_TOL_M = 1e-3
DEFAULT_RESIDUAL_TOL_M = 1e-6


class AutoCenterError(ValueError):
    """A precondition failed, the bracket has no root, or the solve did not converge."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class AutoCenterResult:
    """Converged solve: tilt, the landing offset there, and interior evaluations."""

    optimal_tilt_rad: float
    lateral_dispersion_m: float
    iterations: int


@dataclass(frozen=True, slots=True)
class _Sample:
    """Keep the measured landing separate from the Illinois interpolation weight."""

    tilt: float
    landing: float
    residual: float
    within_tolerance: bool


def _within_tolerance(landing: float, target: float, tolerance: float) -> bool:
    """Compare the measured difference with an inclusive binary64 bound."""
    distance = abs(landing - target)
    if distance != tolerance:
        return distance < tolerance
    # Only a rounded tie can hide a difference just outside the bound.
    return abs(Fraction(landing) - Fraction(target)) <= Fraction(tolerance)


def _real(code: str, name: str, value: object) -> float:
    """Coerce a real, non-bool scalar to a finite float64; fold ``-0.0`` to ``0.0``."""
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise AutoCenterError(
            code, f"{name} must be a real number, got {type(value).__name__}"
        )
    try:
        out = float(np.float64(value))
    except OverflowError as exc:
        raise AutoCenterError(code, f"{name} is not finite") from exc
    if not math.isfinite(out):
        raise AutoCenterError(code, f"{name}={out} is not finite")
    return out + 0.0


def _checked_bracket(bracket: object) -> tuple[float, float]:
    """Validate a strictly increasing two-element bracket inside ``[-pi/2, pi/2]``."""
    if not isinstance(bracket, (tuple, list)) or len(bracket) != 2:
        raise AutoCenterError(
            "BAD_BRACKET", "tilt_bracket_rad must be a (low, high) pair"
        )
    low = _real("BAD_BRACKET", "tilt_bracket_rad[0]", bracket[0])
    high = _real("BAD_BRACKET", "tilt_bracket_rad[1]", bracket[1])
    for name, tilt in (("low", low), ("high", high)):
        if abs(tilt) > MAX_TILT_RAD:
            raise AutoCenterError(
                "TILT_OUT_OF_RANGE", f"bracket {name}={tilt} outside +/-{MAX_TILT_RAD}"
            )
    if not low < high:
        raise AutoCenterError(
            "BAD_BRACKET", "tilt_bracket_rad must be strictly increasing"
        )
    return low, high


def _checked_iterations(value: object, *, reported: bool = False) -> int:
    """A budget requires one probe, but a verified endpoint root needs none."""
    label, code, minimum = (
        ("iterations", "BAD_RESULT", 0)
        if reported
        else ("max_iterations", "BAD_MAX_ITERATIONS", 1)
    )
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, np.integer)
    ):
        raise AutoCenterError(code, f"{label} must be an integer")
    count = int(value)
    if not minimum <= count <= MAX_ITERATIONS_CEILING:
        raise AutoCenterError(
            code, f"{label}={count} outside [{minimum}, {MAX_ITERATIONS_CEILING}]"
        )
    return count


def _checked_tolerance(residual_tol_m: object) -> float:
    """Validate a residual tolerance in ``(0, MAX_RESIDUAL_TOL_M]``."""
    tol = _real("BAD_RESIDUAL_TOL", "residual_tol_m", residual_tol_m)
    if not 0.0 < tol <= MAX_RESIDUAL_TOL_M:
        raise AutoCenterError(
            "BAD_RESIDUAL_TOL",
            f"residual_tol_m={tol} outside (0, {MAX_RESIDUAL_TOL_M}]",
        )
    return tol


def _sign(value: float) -> int:
    """Return -1, 0 or 1 for the sign of ``value``."""
    return (value > 0.0) - (value < 0.0)


def _secant_tilt(low: _Sample, high: _Sample) -> float:
    """Round the bracketed secant once, after dividing by the weight span."""
    if not (math.isfinite(low.residual) and math.isfinite(high.residual)):
        raise AutoCenterError("BAD_LANDING_VALUE", "non-finite landing residual")
    # A pair of rounded products can miss an exactly representable tilt.
    # Convert the measured binary64 weights, including any Illinois halving.
    left, right = Fraction(low.residual), Fraction(high.residual)
    numerator = Fraction(low.tilt) * right - Fraction(high.tilt) * left
    tilt = float(numerator / (right - left))
    if not low.tilt <= tilt <= high.tilt:
        raise AutoCenterError("AUTO_CENTER_NOT_CONVERGED", "secant left the bracket")
    return tilt


def _result(sample: _Sample, iterations: int) -> AutoCenterResult:
    """Build the result; the dispersion is the raw landing offset, not the residual."""
    return AutoCenterResult(
        optimal_tilt_rad=sample.tilt + 0.0,
        lateral_dispersion_m=sample.landing,
        iterations=iterations,
    )


def solve_auto_center_tilt(
    landing_lateral_m: Callable[[float], float],
    tilt_bracket_rad: tuple[float, float],
    *,
    target_lateral_m: float = 0.0,
    max_iterations: int | np.integer = DEFAULT_MAX_ITERATIONS,
    residual_tol_m: float = DEFAULT_RESIDUAL_TOL_M,
) -> AutoCenterResult:
    """Find the spin-axis tilt whose landing lateral offset equals the target.

    Illinois-modified regula falsi on the bracket: always bracketed, deterministic.

    Args:
        landing_lateral_m: landing offset in metres for a spin-axis tilt in radians.
        tilt_bracket_rad: strictly increasing ``(low, high)`` inside ``[-pi/2, pi/2]``.
        target_lateral_m: finite offset to hit (default 0).
        max_iterations: integer interior-evaluation budget in ``[1, 100]``.
        residual_tol_m: acceptance tolerance in ``(0, 1e-3]`` metres.

    Returns:
        The converged tilt, the landing offset there, and the interior evaluation count
        (0 when a bracket endpoint is already a root).

    Raises:
        AutoCenterError: a bad argument or model value, ``AUTO_CENTER_UNBRACKETED`` when
            the residual does not change sign across the bracket, or
            ``AUTO_CENTER_NOT_CONVERGED`` when the budget runs out.
    """
    if not callable(landing_lateral_m):
        raise AutoCenterError("BAD_LANDING_FN", "landing_lateral_m must be callable")
    low_tilt, high_tilt = _checked_bracket(tilt_bracket_rad)
    target = _real("BAD_TARGET", "target_lateral_m", target_lateral_m)
    budget = _checked_iterations(max_iterations)
    tol = _checked_tolerance(residual_tol_m)

    def evaluate(tilt: float) -> _Sample:
        """Residual of the landing model against the target at ``tilt``."""
        landing = _real(
            "BAD_LANDING_VALUE", "landing_lateral_m(tilt)", landing_lateral_m(tilt)
        )
        return _Sample(
            tilt, landing, landing - target, _within_tolerance(landing, target, tol)
        )

    return _solve_bracket(evaluate, (low_tilt, high_tilt), budget, tol)


def _solve_bracket(
    evaluate: Callable[[float], _Sample],
    bracket: tuple[float, float],
    budget: int,
    tol: float,
) -> AutoCenterResult:
    """Accept only measured samples, never a reweighted Illinois residual."""
    low, high = evaluate(bracket[0]), evaluate(bracket[1])
    for endpoint in (low, high):
        if endpoint.within_tolerance:
            return _result(endpoint, 0)
    if _sign(low.residual) == _sign(high.residual):
        raise AutoCenterError(
            "AUTO_CENTER_UNBRACKETED",
            "landing offset does not change sign across the bracket",
        )
    side = 0
    for iteration in range(1, budget + 1):
        probe = evaluate(_secant_tilt(low, high))
        if probe.within_tolerance:
            return _result(probe, iteration)
        if _sign(probe.residual) == _sign(low.residual):
            low = probe
            if side == -1:
                high = replace(high, residual=high.residual / 2.0)
            side = -1
        else:
            high = probe
            if side == 1:
                low = replace(low, residual=low.residual / 2.0)
            side = 1
    raise AutoCenterError(
        "AUTO_CENTER_NOT_CONVERGED", f"residual above {tol} m after {budget} iterations"
    )


def verify_auto_center_result(
    candidate: AutoCenterResult,
    landing_lateral_m: Callable[[float], float],
    tilt_bracket_rad: tuple[float, float],
    *,
    target_lateral_m: float = 0.0,
    residual_tol_m: float = DEFAULT_RESIDUAL_TOL_M,
    rel_tol: float = 1e-9,
) -> None:
    """Fail closed unless ``candidate`` is a converged solve for the model.

    Re-evaluates ``landing_lateral_m`` at the claimed tilt: the tilt must lie
    in the bracket. Both landings must meet ``residual_tol_m`` and agree within
    the relative comparison tolerance. Check the probe ceiling and endpoint
    convention without replaying the solver's full iteration history.

    Raises:
        AutoCenterError: ``BAD_RESULT``/``RESULT_MISMATCH``/
            ``AUTO_CENTER_NOT_CONVERGED`` or a checked-argument code.
    """
    if not isinstance(candidate, AutoCenterResult):
        raise AutoCenterError("BAD_RESULT", "candidate must be an AutoCenterResult")
    if not callable(landing_lateral_m):
        raise AutoCenterError("BAD_LANDING_FN", "landing_lateral_m must be callable")
    low_tilt, high_tilt = _checked_bracket(tilt_bracket_rad)
    target = _real("BAD_TARGET", "target_lateral_m", target_lateral_m)
    tol = _checked_tolerance(residual_tol_m)
    rel = _real("BAD_REL_TOL", "rel_tol", rel_tol)
    if not 0.0 < rel <= 1.0:
        raise AutoCenterError("BAD_REL_TOL", f"rel_tol={rel} outside (0, 1]")
    iterations = _checked_iterations(candidate.iterations, reported=True)
    tilt = _real("BAD_RESULT", "candidate.optimal_tilt_rad", candidate.optimal_tilt_rad)
    if not low_tilt <= tilt <= high_tilt:
        raise AutoCenterError("RESULT_MISMATCH", "tilt lies outside the bracket")
    if (iterations == 0) != (tilt in (low_tilt, high_tilt)):
        raise AutoCenterError("RESULT_MISMATCH", "only endpoint roots use zero probes")
    landing = _real(
        "BAD_LANDING_VALUE", "landing_lateral_m(tilt)", landing_lateral_m(tilt)
    )
    if not _within_tolerance(landing, target, tol):
        raise AutoCenterError(
            "AUTO_CENTER_NOT_CONVERGED", "claimed tilt residual exceeds tolerance"
        )
    claimed = _real(
        "BAD_RESULT", "candidate.lateral_dispersion_m", candidate.lateral_dispersion_m
    )
    if not _within_tolerance(claimed, target, tol):
        raise AutoCenterError("RESULT_MISMATCH", "reported landing misses the target")
    if abs(claimed - landing) > rel * max(1.0, abs(landing)):
        raise AutoCenterError(
            "RESULT_MISMATCH", "claimed dispersion disagrees with recomputed landing"
        )

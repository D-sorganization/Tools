"""Bracketed Auto-Center tilt solver oracle for the Plane Tilts Lab (#6383)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from shared.python.plane_tilts.auto_center_solver import (
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOL_M,
    MAX_ITERATIONS_CEILING,
    MAX_RESIDUAL_TOL_M,
    AutoCenterError,
    AutoCenterResult,
    solve_auto_center_tilt,
    verify_auto_center_result,
)

pytestmark = pytest.mark.unit

HALF_PI = math.pi / 2.0
BRACKET = (-0.5, 0.5)


def _landing(
    slope_m_per_rad: float, tilt0_rad: float = 0.0
) -> Callable[[float], float]:
    """Return a monotone landing-offset model crossing zero at ``tilt0_rad``."""

    def landing(tilt_rad: float) -> float:
        """Landing lateral offset for ``tilt_rad``."""
        return slope_m_per_rad * (tilt_rad - tilt0_rad) ** 3 + 0.1 * (
            tilt_rad - tilt0_rad
        )

    return landing


def test_finds_the_zero_crossing_within_tolerance() -> None:
    """The solver returns an in-bracket tilt whose residual meets the tolerance."""
    result = solve_auto_center_tilt(_landing(40.0, 0.12), BRACKET)
    assert isinstance(result, AutoCenterResult)
    assert BRACKET[0] <= result.optimal_tilt_rad <= BRACKET[1]
    assert abs(result.lateral_dispersion_m) <= DEFAULT_RESIDUAL_TOL_M
    assert result.optimal_tilt_rad == pytest.approx(0.12, abs=1e-5)
    assert 1 <= result.iterations <= DEFAULT_MAX_ITERATIONS


def test_target_offset_is_subtracted_and_dispersion_is_the_raw_landing() -> None:
    """Residual is landing minus target; the dispersion reports the raw landing."""
    landing = _landing(40.0, 0.12)
    result = solve_auto_center_tilt(landing, BRACKET, target_lateral_m=2.0)
    assert result.lateral_dispersion_m == pytest.approx(2.0, abs=DEFAULT_RESIDUAL_TOL_M)
    assert landing(result.optimal_tilt_rad) == pytest.approx(
        result.lateral_dispersion_m
    )


def test_endpoint_root_returns_with_zero_iterations() -> None:
    """A root at a bracket endpoint is returned without interior evaluations."""
    result = solve_auto_center_tilt(_landing(1.0, -0.5), BRACKET)
    assert result.iterations == 0
    assert result.optimal_tilt_rad == -0.5


def test_result_is_deterministic_and_never_signed_zero() -> None:
    """Identical inputs give identical results, and a zero tilt is +0.0."""
    first = solve_auto_center_tilt(_landing(40.0, 0.0), BRACKET)
    second = solve_auto_center_tilt(_landing(40.0, 0.0), BRACKET)
    assert first == second
    assert math.copysign(1.0, first.optimal_tilt_rad) == 1.0


def test_illinois_halving_beats_plain_regula_falsi_on_a_convex_residual() -> None:
    """A strongly convex residual still converges inside the default budget."""
    result = solve_auto_center_tilt(
        lambda tilt: math.exp(8.0 * tilt) - 2.0, (-1.0, 1.0)
    )
    assert result.optimal_tilt_rad == pytest.approx(math.log(2.0) / 8.0, abs=1e-5)
    assert result.iterations < DEFAULT_MAX_ITERATIONS


def test_unbracketed_residual_fails_closed() -> None:
    """The same sign at both endpoints raises AUTO_CENTER_UNBRACKETED, never a guess."""
    with pytest.raises(AutoCenterError) as caught:
        solve_auto_center_tilt(lambda tilt: 1.0 + tilt * tilt, BRACKET)
    assert caught.value.code == "AUTO_CENTER_UNBRACKETED"


def test_unconverged_solve_fails_closed() -> None:
    """Running out of iterations raises AUTO_CENTER_NOT_CONVERGED, never an iterate."""
    with pytest.raises(AutoCenterError) as caught:
        solve_auto_center_tilt(
            lambda tilt: math.exp(8.0 * tilt) - 2.0, (-1.0, 1.0), max_iterations=1
        )
    assert caught.value.code == "AUTO_CENTER_NOT_CONVERGED"


@pytest.mark.parametrize(
    "bracket",
    [
        (0.5, -0.5),
        (0.1, 0.1),
        (-HALF_PI - 0.01, 0.0),
        (0.0, HALF_PI + 0.01),
        (True, 0.5),
        (float("nan"), 0.5),
        (-0.5, float("inf")),
        ("a", 0.5),
        (-0.5,),
        (-0.5, 0.0, 0.5),
        [-0.5, 0.5, 1.0],
        None,
    ],
)
def test_bad_bracket_is_rejected(bracket: object) -> None:
    """Reversed, empty, out-of-range, bool, NaN, inf, mistyped, short brackets fail."""
    with pytest.raises(AutoCenterError) as caught:
        solve_auto_center_tilt(_landing(40.0), bracket)  # type: ignore[arg-type]
    assert caught.value.code.startswith("BAD_") or caught.value.code.endswith(
        "_OUT_OF_RANGE"
    )


@pytest.mark.parametrize(
    "max_iterations", [0, MAX_ITERATIONS_CEILING + 1, 5.0, True, "5", None]
)
def test_bad_max_iterations_is_rejected(max_iterations: object) -> None:
    """``max_iterations`` must be a real int in [1, ceiling]; bool, float refused."""
    with pytest.raises(AutoCenterError):
        solve_auto_center_tilt(
            _landing(40.0),
            BRACKET,
            max_iterations=max_iterations,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "tol",
    [0.0, -1e-6, MAX_RESIDUAL_TOL_M * 2, float("nan"), float("inf"), True, "1e-6"],
)
def test_bad_residual_tolerance_is_rejected(tol: object) -> None:
    """The tolerance must be finite and in (0, ceiling]."""
    with pytest.raises(AutoCenterError):
        solve_auto_center_tilt(_landing(40.0), BRACKET, residual_tol_m=tol)  # type: ignore[arg-type]


@pytest.mark.parametrize("target", [float("nan"), float("inf"), True, "0", None])
def test_bad_target_is_rejected(target: object) -> None:
    """The target offset must be a finite real, not bool."""
    with pytest.raises(AutoCenterError):
        solve_auto_center_tilt(_landing(40.0), BRACKET, target_lateral_m=target)  # type: ignore[arg-type]


def test_non_callable_landing_is_rejected() -> None:
    """The landing model must be callable."""
    with pytest.raises(AutoCenterError) as caught:
        solve_auto_center_tilt(0.0, BRACKET)  # type: ignore[arg-type]
    assert caught.value.code == "BAD_LANDING_FN"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "1", None])
def test_landing_model_must_return_a_finite_real(bad: object) -> None:
    """A landing model returning NaN, inf, bool or a non-number breaks the contract."""
    with pytest.raises(AutoCenterError) as caught:
        solve_auto_center_tilt(lambda _tilt: bad, BRACKET)  # type: ignore[arg-type, return-value]
    assert caught.value.code == "BAD_LANDING_VALUE"


def test_numpy_scalars_are_accepted() -> None:
    """NumPy floating and integer scalars are real numbers."""
    result = solve_auto_center_tilt(
        lambda tilt: np.float64(40.0) * (tilt - 0.12) ** 3 + 0.1 * (tilt - 0.12),
        (np.float64(-0.5), np.float64(0.5)),
        max_iterations=np.int64(20),
    )
    assert result.optimal_tilt_rad == pytest.approx(0.12, abs=1e-5)


def test_tiny_landing_survives_a_larger_nonzero_target() -> None:
    """A residual within tolerance can round away the entire measured offset."""
    landing = 2.0**-100
    calls: list[float] = []

    def model(tilt: float) -> float:
        calls.append(tilt)
        return landing

    result = solve_auto_center_tilt(model, BRACKET, target_lateral_m=2.0**-21)
    assert result == AutoCenterResult(BRACKET[0], landing, 0)
    assert calls == list(BRACKET)


@pytest.mark.parametrize("slope", [2.0**1023, -(2.0**1023)])
def test_symmetric_secant_does_not_send_nan_to_model(slope: float) -> None:
    """Both endpoints are finite even though the secant products overflow."""
    calls: list[float] = []

    def model(tilt: float) -> float:
        calls.append(tilt)
        assert -1.5 <= tilt <= 1.5
        return slope * tilt

    result = solve_auto_center_tilt(model, (-1.5, 1.5), max_iterations=1)
    assert result == AutoCenterResult(0.0, 0.0, 1)
    assert calls == [-1.5, 1.5, 0.0]


def test_overflowing_residual_never_enters_the_secant() -> None:
    """Reject an unrepresentable difference before calling the model again."""
    calls: list[float] = []

    def model(tilt: float) -> float:
        calls.append(tilt)
        return tilt * 1.5e308

    with pytest.raises(AutoCenterError) as error:
        solve_auto_center_tilt(model, (-1.0, 1.0), target_lateral_m=1e308)
    assert error.value.code == "BAD_LANDING_VALUE"
    assert all(math.isfinite(tilt) for tilt in calls)
    assert len(calls) <= 2


def test_asymmetric_secant_recovers_nonzero_root_with_overflowing_span() -> None:
    """A finite numerator over an overflowing denominator must not yield zero."""
    result = solve_auto_center_tilt(
        lambda tilt: 2.0**1023 * (tilt - 0.25), (-1.0, 1.5), max_iterations=1
    )
    assert result == AutoCenterResult(0.25, 0.0, 1)


def test_exact_endpoint_needs_no_interpolation_of_overflowing_residual() -> None:
    """An exact endpoint still solves the problem when the other offset is huge."""
    target = 2.0**1023
    result = solve_auto_center_tilt(
        lambda tilt: tilt * target, (-1.0, 1.0), target_lateral_m=target
    )
    assert result == AutoCenterResult(1.0, target, 0)


def test_duration_cannot_be_used_as_a_probe_budget_or_landing() -> None:
    """NumPy durations are integer subclasses whose tick counts depend on units."""
    with pytest.raises(AutoCenterError, match="BAD_MAX_ITERATIONS"):
        solve_auto_center_tilt(
            lambda tilt: tilt,
            BRACKET,
            max_iterations=np.timedelta64(1, "ns"),  # type: ignore[arg-type]
        )
    with pytest.raises(AutoCenterError, match="BAD_LANDING_VALUE"):
        solve_auto_center_tilt(lambda _: np.timedelta64(0, "ns"), BRACKET)  # type: ignore[arg-type,return-value]


@pytest.mark.parametrize("sign", [-1, 1])
def test_quarter_tilt_from_web_landings_in_one_probe(sign: int) -> None:
    """Replay the binary64 offsets measured in planeTiltsSecant.test.ts."""
    edge = 5 * 2.0**-45
    outer = float.fromhex("0x1.48f541cc4a2c4p-37")
    root, target = sign * edge / 4, sign * outer / 4
    samples = {-edge: -outer, edge: outer, root: target}
    result = solve_auto_center_tilt(
        samples.__getitem__,
        (-edge, edge),
        target_lateral_m=target,
        residual_tol_m=math.ulp(0.0),
        max_iterations=1,
    )
    assert result == AutoCenterResult(root, target, 1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_subnormal_midpoint_is_not_rounded_twice(sign: int) -> None:
    """A common rescaling of the weights can discard both odd endpoint bits."""
    unit = math.ulp(0.0)
    root = sign * 3 * unit
    bracket = (unit, 5 * unit) if sign > 0 else (-5 * unit, -unit)
    result = solve_auto_center_tilt(
        lambda tilt: (tilt - root) / unit, bracket, max_iterations=1
    )
    assert result == AutoCenterResult(root, 0.0, 1)


@pytest.mark.parametrize("sign", [-1, 1])
def test_only_the_nearer_endpoint_meets_the_exact_bound(sign: int) -> None:
    """Opposite offsets round to the same residual magnitude near zero."""
    tolerance = 2.0**-12
    target = sign * 2.0**-67
    result = solve_auto_center_tilt(
        lambda tilt: tilt * tolerance,
        (-1.0, 1.0),
        target_lateral_m=target,
        residual_tol_m=tolerance,
    )
    assert result == AutoCenterResult(float(sign), sign * tolerance, 0)


def test_interior_probe_cannot_round_into_tolerance() -> None:
    """Both endpoint weights round to unit magnitude, so the probe is zero."""
    tolerance = 2.0**-12
    offsets = {-1.0: -1.0, 0.0: -tolerance, 1.0: 1.0}
    with pytest.raises(AutoCenterError, match="AUTO_CENTER_NOT_CONVERGED"):
        solve_auto_center_tilt(
            offsets.__getitem__,
            (-1.0, 1.0),
            target_lateral_m=2.0**-67,
            residual_tol_m=tolerance,
            max_iterations=1,
        )


@pytest.mark.parametrize(
    ("replay_misses", "code"),
    [(True, "AUTO_CENTER_NOT_CONVERGED"), (False, "RESULT_MISMATCH")],
)
def test_verifier_checks_both_sides_of_the_tolerance_boundary(
    replay_misses: bool, code: str
) -> None:
    """A rounded subtraction must not validate the model or a forged result."""
    tolerance = 2.0**-12
    inside = math.nextafter(-tolerance, 0.0)
    reported, replay = (inside, -tolerance) if replay_misses else (-tolerance, inside)
    with pytest.raises(AutoCenterError, match=code):
        verify_auto_center_result(
            AutoCenterResult(0.0, reported, 1),
            lambda _: replay,
            BRACKET,
            target_lateral_m=2.0**-67,
            residual_tol_m=tolerance,
        )

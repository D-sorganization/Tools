"""Synthetic capability and solution records, independent of any solver run."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from shared.python.swing_sim.flight import (
    CapabilityParameter,
    ClubCapability,
    FlightMetricId,
    ForwardStatus,
    ImpactSolutionResult,
    InverseFlightResult,
    ModelAvailability,
    ModelManifest,
    ObjectiveMode,
    ObjectiveResidual,
    ParameterValue,
    PlayerCapabilityProfile,
    SolutionCandidate,
    SolverStatus,
)
from shared.python.swing_sim.flight.impact_solution_result import (
    FamilyMember,
    MetricSensitivity,
    MetricValue,
    ParameterCorrelation,
    ParameterInterval,
    RejectedCandidate,
    SolutionFamily,
)

_SPEED = "clubhead_speed_mps"
_FACE = "face_angle_deg"
_BALL = FlightMetricId.BALL_SPEED
_SOURCE = (("source", "synthetic"), ("case", "two-parameter"))
_PARAMETERS = (
    CapabilityParameter(_SPEED, "m/s", 20, 60, 30, 50, 40, 0, 2),
    CapabilityParameter(_FACE, "deg", -8, 8, -5, 5, 0, 0, 3),
)


def _club() -> ClubCapability:
    return ClubCapability(
        "demo", _PARAMETERS, "correlation", ((1, -0.5), (-0.5, 1)), "synthetic", 0.8
    )


def test_dimensional_covariance_is_scaled_once_in_parameter_order() -> None:
    """Use variances 2², 3² and cross term (-1/2)·2·3 in (m/s)·deg."""
    club = _club()
    expected = ((4.0, -3.0), (-3.0, 9.0))
    assert club.covariance_matrix() == expected
    direct = replace(club, matrix_kind="covariance", matrix=expected)
    profile = PlayerCapabilityProfile("profile", (direct,), "synthetic", 0.5)
    loaded = PlayerCapabilityProfile.from_dict(profile.to_dict())
    assert loaded.club("demo").covariance_matrix() == expected
    with pytest.raises(ValueError, match="unknown club"):
        loaded.club("missing")


def test_zero_variance_and_perfect_correlation_are_admissible() -> None:
    """Singular uncertainty must not gain artificial independent noise."""
    perfect = replace(_club(), matrix=((1, -1), (-1, 1)))
    assert perfect.covariance_matrix() == ((4, -6), (-6, 9))
    fixed = replace(_PARAMETERS[0], standard_deviation=0)
    mixed = replace(perfect, parameters=(fixed, _PARAMETERS[1]))
    assert mixed.covariance_matrix() == ((0, 0), (0, 9))
    # A declared variance below zero, even by one ulp at unit scale, is invalid.
    negative = ((-math.ulp(1.0), 0.0), (0.0, 1.0))
    with pytest.raises(ValueError, match="diagonal|positive semidefinite"):
        replace(mixed, matrix_kind="covariance", matrix=negative)


def test_parameter_order_and_bounds_must_be_unambiguous() -> None:
    """Each row needs a unique definition and a safe baseline in stated units."""
    speed = _PARAMETERS[0]
    with pytest.raises(ValueError, match="parameter unit"):
        replace(speed, unit=" ")
    with pytest.raises(ValueError, match="bounds must be ordered"):
        replace(speed, upper_bound=19)
    with pytest.raises(ValueError, match="baseline"):
        replace(speed, baseline=61)
    with pytest.raises(ValueError, match="unique"):
        replace(_club(), parameters=(speed, speed))
    with pytest.raises(ValueError, match="matrix_kind"):
        replace(_club(), matrix_kind="unspecified")
    with pytest.raises(ValueError, match="unique"):
        PlayerCapabilityProfile("demo", (_club(), _club()), "synthetic", 1)


@pytest.mark.parametrize(
    ("matrix", "reason"),
    [
        (((1.0,),), "shape"),
        (((1, math.nan), (math.nan, 1)), "values"),
        (((1, 0), (0.5, 1)), "symmetric"),
        (((1, 0), (0, 2)), "unit diagonal"),
    ],
)
def test_invalid_correlations_are_rejected(
    matrix: tuple[tuple[float, ...], ...], reason: str
) -> None:
    """Do not turn unusable evidence into a diagonal fallback."""
    with pytest.raises(ValueError, match=reason):
        replace(_club(), matrix=matrix)


def test_missing_confidence_and_invalid_spread_are_distinct_from_zero() -> None:
    """Check both levels of the declared confidence interval."""
    with pytest.raises(ValueError, match="standard_deviation"):
        replace(_PARAMETERS[0], standard_deviation=-1)
    with pytest.raises(ValueError, match="finite"):
        replace(_club(), confidence=math.nan)
    with pytest.raises(ValueError, match="club confidence"):
        replace(_club(), confidence=1.1)
    profile = PlayerCapabilityProfile("demo", (_club(),), "synthetic", 0)
    with pytest.raises(ValueError, match="schema_version"):
        replace(profile, schema_version="unknown")
    with pytest.raises(ValueError, match="profile confidence"):
        replace(profile, confidence=-0.1)
    incomplete = profile.to_dict()
    del incomplete["confidence"]
    with pytest.raises(ValueError, match="fields"):
        PlayerCapabilityProfile.from_dict(incomplete)


def _parameters(speed: float, face: float) -> tuple[ParameterValue, ...]:
    return (ParameterValue(_SPEED, "m/s", speed), ParameterValue(_FACE, "deg", face))


def _candidate(index: int, speed: float, face: float) -> SolutionCandidate:
    # Synthetic linear map with target 61 m/s, tolerance 4 m/s and unit weight.
    actual = 1.5 * speed
    normalized = (actual - 61.0) / 4.0
    residual = ObjectiveResidual(
        _BALL, "m/s", ObjectiveMode.TARGET, actual, 61.0, normalized, 0.0, "synthetic"
    )
    return SolutionCandidate(
        1, index, True, abs(normalized), _parameters(speed, face), (residual,)
    )


@pytest.fixture
def inverse() -> InverseFlightResult:
    """One successful sample alongside one no-impact and two failed attempts."""
    return InverseFlightResult(
        "demo",
        SolverStatus.SOLVED,
        "within_tolerance",
        4,
        1,
        1,
        2,
        (_candidate(2, 40.0, 1.0),),
        _SOURCE,
    )


def test_inverse_wire_keeps_signed_miss_and_all_cohorts(
    inverse: InverseFlightResult,
) -> None:
    """The signed quarter-tolerance miss and its absolute score differ."""
    wire = inverse.to_json()
    parsed = InverseFlightResult.from_dict(json.loads(wire))
    assert parsed == inverse
    assert replace(inverse, provenance=_SOURCE[::-1]).to_json() == wire
    (candidate,) = parsed.candidates
    assert candidate.parameter(_SPEED) == ParameterValue(_SPEED, "m/s", 40.0)
    assert candidate.residual(_BALL).normalized_residual == -0.25
    assert candidate.score == 0.25
    assert (
        parsed.evaluations_completed,
        parsed.no_impact_count,
        parsed.failed_count,
    ) == (1, 1, 2)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("problem_id", " ", "problem_id"),
        ("evaluations_attempted", 3, "sum"),
        ("evaluations_completed", True, "integers"),
        ("no_impact_count", -1, "integers"),
        ("candidates", None, "invalid types"),
        ("provenance", {"source": " "}, "nonempty"),
        ("schema_version", "unknown", "schema_version"),
    ],
)
def test_invalid_result_diagnostics(
    inverse: InverseFlightResult, field: str, value: object, reason: str
) -> None:
    """Reject inconsistent cardinalities and missing identity on import."""
    with pytest.raises(ValueError, match=reason):
        InverseFlightResult.from_dict({**inverse.to_dict(), field: value})


def test_result_rank_and_identity_are_not_interchangeable(
    inverse: InverseFlightResult,
) -> None:
    """An evaluation index is zero based, but the first returned rank is one."""
    (candidate,) = inverse.candidates
    with pytest.raises(ValueError, match="schema_version"):
        replace(inverse, schema_version="unknown")
    with pytest.raises(ValueError, match="out of range"):
        replace(candidate, evaluation_index=-1)
    with pytest.raises(ValueError, match="contiguous"):
        replace(inverse, candidates=(replace(candidate, rank=2),))
    with pytest.raises(ValueError, match="unique"):
        replace(candidate, parameters=candidate.parameters * 2)
    with pytest.raises(ValueError, match="unique"):
        replace(candidate, residuals=candidate.residuals * 2)
    with pytest.raises(ValueError, match="unique"):
        replace(inverse, provenance=_SOURCE * 2)


def test_negative_miss_is_valid_but_negative_violation_is_not() -> None:
    """A constraint violation is a nonnegative magnitude, even below target."""
    candidate = _candidate(0, 40, 1)
    residual = candidate.residual(_BALL)
    assert residual.normalized_residual == -0.25
    assert residual.constraint_violation == 0
    with pytest.raises(ValueError, match="constraint_violation"):
        replace(residual, constraint_violation=-0.25)
    with pytest.raises(ValueError, match="nonempty"):
        replace(candidate, residuals=())


def test_missing_observations_do_not_form_a_candidate(
    inverse: InverseFlightResult,
) -> None:
    """A null collection is distinct from a valid list of residuals."""
    entry = {**inverse.candidates[0].to_dict(), "residuals": None}
    with pytest.raises(ValueError, match="must be lists"):
        InverseFlightResult.from_dict({**inverse.to_dict(), "candidates": [entry]})


def test_output_records_require_units_at_each_boundary() -> None:
    """A dimensioned number loses its meaning when the unit is missing."""
    with pytest.raises(ValueError, match="unit"):
        ParameterValue(_SPEED, " ", 40)
    with pytest.raises(ValueError, match="unit"):
        replace(_candidate(0, 40, 1).residual(_BALL), unit="")
    with pytest.raises(ValueError, match="unit"):
        MetricValue(_BALL, "", 60, "launch", "synthetic")
    with pytest.raises(ValueError, match="unit"):
        ParameterInterval(_SPEED, "", 40, 42)
    with pytest.raises(ValueError, match="nonempty"):
        MetricSensitivity(_SPEED, "", _BALL, "m/s", 1.5, "secant")


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_nonfinite_observations_never_serialize(invalid: float) -> None:
    """Interchange records require finite measurements and diagnostics."""
    candidate = _candidate(0, 40.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        replace(candidate.parameter(_SPEED), value=invalid)
    with pytest.raises(ValueError, match="finite"):
        replace(candidate.residual(_BALL), actual_value=invalid)
    with pytest.raises(ValueError, match="target_value"):
        replace(candidate.residual(_BALL), target_value=invalid)
    with pytest.raises(ValueError, match="score"):
        replace(candidate, score=invalid)
    with pytest.raises(ValueError, match="score"):
        replace(_member(candidate), score=invalid)
    with pytest.raises(ValueError, match="finite"):
        MetricValue(_BALL, "m/s", invalid, "launch", "synthetic")
    with pytest.raises(ValueError, match="finite"):
        MetricSensitivity(_SPEED, "m/s", _BALL, "m/s", invalid, "secant")


def _member(candidate: SolutionCandidate) -> FamilyMember:
    speed = candidate.residual(_BALL).actual_value
    launch = MetricValue(_BALL, "m/s", speed, "launch", "synthetic")
    return FamilyMember(
        candidate.evaluation_index,
        True,
        candidate.score,
        candidate.parameters,
        (launch,),
        candidate.residuals,
        (),
    )


@pytest.fixture
def impact_result() -> ImpactSolutionResult:
    """Two opposite changes give Pearson -1, and a miss supplies no launch."""
    first = _member(_candidate(2, 40.0, 1.0))
    second = _member(_candidate(0, 42.0, -1.0))
    rejected = RejectedCandidate(
        1, ForwardStatus.NO_IMPACT, "miss", _parameters(38.0, 3.0)
    )
    intervals = (
        ParameterInterval(_SPEED, "m/s", 40.0, 42.0),
        ParameterInterval(_FACE, "deg", -1.0, 1.0),
    )
    family = SolutionFamily(
        "one",
        1,
        2,
        (first, second),
        intervals,
        (ParameterCorrelation(_SPEED, _FACE, -1.0, 2),),
        (),
        first.launch_residuals,
        (),
    )
    available = ModelAvailability.AVAILABLE
    manifest = ModelManifest(
        "demo-impact", available, "demo-flight", available, _SOURCE
    )
    return ImpactSolutionResult(
        "demo",
        SolverStatus.SOLVED,
        "within_tolerance",
        3,
        (family,),
        (rejected,),
        manifest,
        _SOURCE,
    )


def test_unavailable_probe_and_zero_derivative_are_distinct(
    impact_result: ImpactSolutionResult,
) -> None:
    """The linear example depends on speed alone. A face-angle secant is zero."""
    restored = ImpactSolutionResult.from_dict(json.loads(impact_result.to_json()))
    assert restored == impact_result
    assert restored.families[0].sensitivities == ()
    assert restored.rejected_candidates[0].status is ForwardStatus.NO_IMPACT
    measured = (
        MetricSensitivity(_SPEED, "m/s", _BALL, "m/s", 1.5, "secant"),
        MetricSensitivity(_FACE, "deg", _BALL, "m/s", 0.0, "secant"),
    )
    family = replace(restored.families[0], sensitivities=measured)
    wire = replace(restored, families=(family,)).to_json()
    assert ImpactSolutionResult.from_dict(json.loads(wire)).families == (family,)


def test_impact_partition_requires_each_evaluation_exactly_once(
    impact_result: ImpactSolutionResult,
) -> None:
    """Conserving the total count is insufficient if an index is reused."""
    result = impact_result
    (family,) = result.families
    (rejected,) = result.rejected_candidates
    with pytest.raises(ValueError, match="representative"):
        replace(family, representative_evaluation_index=0)
    with pytest.raises(ValueError, match="contiguous"):
        replace(result, families=(replace(family, rank=2),))
    with pytest.raises(ValueError, match="counts"):
        replace(result, rejected_candidates=())
    with pytest.raises(ValueError, match="exactly once"):
        replace(result, rejected_candidates=(replace(rejected, evaluation_index=3),))
    with pytest.raises(ValueError, match="exactly once"):
        replace(result, rejected_candidates=(replace(rejected, evaluation_index=0),))


def test_impact_evidence_cannot_disappear_from_the_record(
    impact_result: ImpactSolutionResult,
) -> None:
    """Retain interval evidence, launch data, rejection reason and provenance."""
    (family,) = impact_result.families
    with pytest.raises(ValueError, match="intervals"):
        replace(family, intervals=())
    with pytest.raises(ValueError, match="launch values"):
        replace(family.members[0], launch_values=())
    with pytest.raises(ValueError, match="rejected candidate"):
        replace(impact_result.rejected_candidates[0], reason="")
    with pytest.raises(ValueError, match="provenance"):
        replace(impact_result, provenance=())
    with pytest.raises(ValueError, match="identity"):
        replace(impact_result, schema_version="unknown")


def test_intervals_and_correlations_require_evidence() -> None:
    """Two observations are the minimum for a nonconstant Pearson pair."""
    with pytest.raises(ValueError, match="at least two"):
        ParameterCorrelation(_SPEED, _FACE, 1.0, 1)
    with pytest.raises(ValueError, match="coefficient"):
        ParameterCorrelation(_SPEED, _FACE, 1.01, 2)
    with pytest.raises(ValueError, match="ordered"):
        ParameterCorrelation(_SPEED, _SPEED, 1.0, 2)
    with pytest.raises(ValueError, match="ordered"):
        ParameterInterval(_SPEED, "m/s", 42.0, 40.0)

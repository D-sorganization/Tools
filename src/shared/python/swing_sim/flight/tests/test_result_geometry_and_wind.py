"""Analytic target-frame geometry and paired meteorological wind contracts."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from shared.python.swing_sim.flight import (
    AvailabilityReason,
    FlightMetricInputs,
    FlightRunManifest,
    ScalarDistribution,
    ValueStatus,
    WindEstimateError,
    WindTrial,
    WindUncertaintySpec,
    derive_flight_metric_result,
    flight_metric_catalog,
    sample_wind_trials,
)
from shared.python.swing_sim.flight import (
    FlightMetricId as Metric,
)
from shared.python.swing_sim.flight import (
    MetricTrajectoryPoint as Point,
)

_MANIFEST = FlightRunManifest(
    "synthetic", "1", "complete", "first_contact", (), (), "deterministic"
)
_ZERO = (0.0, 0.0, 0.0)


def test_translated_oblique_flight_stops_at_first_interpolated_contact() -> None:
    """Resolve signed curve, elapsed time and a 3-D miss in the target frame."""
    points = (
        Point(5, (10, 0, 20), (4, 5, 3)),
        Point(6, (17, 6, 19), (4, 0, 3)),
        Point(7, (20, 1, 26), (3, -4, -4)),
        Point(10, (26, -2, 35), (6, -7, -1)),
        Point(11, (30, 9, 90), (1, 0, 1)),  # Beyond the crossing.
    )
    inputs = FlightMetricInputs(points, (300, -400, 0), (19, 4, 17))
    result = derive_flight_metric_result(inputs, _MANIFEST)

    # Height 1 to -2 places contact one third of the way from t=7 to t=10.
    assert result.vector(Metric.LANDING_POSITION) == pytest.approx((22, 0, 29))
    assert result.vector(Metric.LANDING_VELOCITY) == pytest.approx((4, -5, -3))
    assert result.scalar(Metric.FLIGHT_TIME) == pytest.approx(3)
    assert result.scalar(Metric.APEX_HEIGHT) == pytest.approx(6)
    assert result.scalar(Metric.CARRY_DISTANCE) == pytest.approx(15)
    assert result.scalar(Metric.CARRY_OFFLINE) == pytest.approx(9)
    # Normal (-3,4)/5 dotted with displacement (7,-1) at t=6.
    assert result.scalar(Metric.CURVE) == pytest.approx(-5)
    assert result.scalar(Metric.TARGET_RESIDUAL) == pytest.approx(13)  # (3,-4,12)
    assert result.scalar(Metric.TARGET_DOWNRANGE_RESIDUAL) == pytest.approx(3)
    assert result.scalar(Metric.TARGET_LATERAL_RESIDUAL) == pytest.approx(12)
    assert result.scalar(Metric.TOTAL_SPIN) == pytest.approx(500)
    assert result.scalar(Metric.TERMINAL_SPEED) == pytest.approx(math.sqrt(50))
    assert result.scalar(Metric.LANDING_ANGLE) == pytest.approx(45)
    assert result.scalar(Metric.TERMINAL_DIRECTION) == pytest.approx(
        -math.degrees(math.asin(3 / 5))
    )


@pytest.mark.parametrize(
    ("metric", "unit", "event"),
    [
        (Metric.INITIAL_VELOCITY, "m/s", "launch"),
        (Metric.TOTAL_SPIN, "rpm", "launch"),
        (Metric.CURVE, "m", "airborne"),
        (Metric.FLIGHT_TIME, "s", "landing"),
        (Metric.LANDING_ANGLE, "deg", "landing"),
        (Metric.TERMINAL_SPEED, "m/s", "landing"),
    ],
)
def test_metric_dimensions_and_reference_event(
    metric: Metric, unit: str, event: str
) -> None:
    """Keep angular and spin conventions distinct from SI time and velocity."""
    definition = flight_metric_catalog().definition(metric)
    assert (definition.unit, definition.reference_event) == (unit, event)


def test_vertical_flight_distinguishes_zero_carry_from_missing_heading() -> None:
    """An exact vertical return has a real displacement but no heading."""
    points = (
        Point(0, _ZERO, (0, 4, 0)),
        Point(1, (0, 2, 0), _ZERO),
        Point(2, _ZERO, (0, -4, 0)),
    )
    result = derive_flight_metric_result(FlightMetricInputs(points, _ZERO), _MANIFEST)
    assert result.scalar(Metric.CARRY_DISTANCE) == 0
    assert result.scalar(Metric.VERTICAL_LAUNCH_ANGLE) == pytest.approx(90)
    for metric in (
        Metric.CURVE,
        Metric.LAUNCH_DIRECTION,
        Metric.LANDING_ANGLE,
        Metric.TERMINAL_DIRECTION,
    ):
        value = result.value(metric)
        assert value.status is ValueStatus.UNAVAILABLE
        assert value.numeric is None
        assert value.reason is AvailabilityReason.ZERO_HORIZONTAL_SPEED
    target = result.value(Metric.TARGET_RESIDUAL)
    assert target.reason is AvailabilityReason.TARGET_NOT_CONFIGURED
    assert target.numeric is None


def test_no_samples_and_unfinished_flight_have_distinct_missingness() -> None:
    """A configured target cannot provide a miss until the ball lands."""
    stopped = replace(
        _MANIFEST, integration_status="incomplete", termination_reason="time"
    )
    empty = derive_flight_metric_result(FlightMetricInputs((), _ZERO), stopped)
    assert {item.metric_id for item in empty.values} == set(Metric)
    assert all(item.numeric is None for item in empty.values)
    assert all(
        item.reason is AvailabilityReason.INSUFFICIENT_TRAJECTORY
        for item in empty.values
    )
    points = (Point(0, _ZERO, (3, 4, 0)), Point(1, (3, 2, 0), (3, 0, 0)))
    inputs = FlightMetricInputs(points, _ZERO, target_position_m=(3, 0, 0))
    flying = derive_flight_metric_result(inputs, stopped)
    assert flying.scalar(Metric.BALL_SPEED) == 5
    residual = flying.value(Metric.TARGET_RESIDUAL)
    assert residual.reason is AvailabilityReason.NO_GROUND_CROSSING
    assert residual.numeric is None


_WIND = WindUncertaintySpec(
    trials=1,
    seed=0,
    true_speed_mps=ScalarDistribution("fixed", 7, minimum=0, maximum=5),
    true_from_bearing_deg=ScalarDistribution("fixed", 450),
    provenance="synthetic",
)


def test_bearing_wrap_and_speed_clipping_preserve_distinct_winds() -> None:
    """Wind from the right flows left, while wind from behind flows forward."""
    error = WindEstimateError(speed_bias_mps=-2, bearing_bias_deg=90)
    (trial,) = sample_wind_trials(replace(_WIND, estimate_error=error))
    assert (trial.true_from_bearing_deg, trial.estimated_from_bearing_deg) == (90, -180)
    true_wind = trial.true_scenario("synthetic")
    estimate = trial.estimated_scenario("synthetic")
    assert true_wind.base_velocity_mps == pytest.approx((0, 5, 0))
    assert estimate.base_velocity_mps == pytest.approx((3, 0, 0))
    assert true_wind.provenance != estimate.provenance

    excessive = replace(error, speed_bias_mps=-8)
    (calm,) = sample_wind_trials(replace(_WIND, estimate_error=excessive))
    assert calm.estimated_speed_mps == 0
    assert calm.speed_error_mps == -5


@pytest.mark.parametrize("correlation", [-1.0, 1.0])
def test_perfect_correlation_and_stream_prefix(correlation: float) -> None:
    """At either endpoint, the standardized errors share one signed draw."""
    error = WindEstimateError(
        speed_std_mps=1, bearing_std_deg=1, correlation=correlation
    )
    spec = replace(
        _WIND,
        trials=12,
        seed=2**32 - 1,
        true_speed_mps=ScalarDistribution("fixed", 20, minimum=0),
        estimate_error=error,
    )
    trials = sample_wind_trials(spec)
    assert trials[:5] == sample_wind_trials(replace(spec, trials=5))
    assert trials != sample_wind_trials(replace(spec, seed=0))
    assert len({trial.speed_error_mps for trial in trials}) > 1
    for trial in trials:
        assert trial.bearing_error_deg == pytest.approx(
            correlation * trial.speed_error_mps, abs=1e-9, rel=0
        )


@pytest.mark.parametrize(
    ("parameters", "reason"),
    [
        ((math.nan, 1, 0, 1), "center must be finite"),
        ((0, -1, 0, 1), "spread must be nonnegative"),
        ((0, 1, 2, 1), "minimum must not exceed maximum"),
        ((0, 1, 0, math.inf), "maximum must be finite"),
    ],
)
def test_invalid_distribution_has_no_draw(
    parameters: tuple[float, float, float, float], reason: str
) -> None:
    """Reject nonfinite, reversed or negative distribution parameters."""
    with pytest.raises(ValueError, match=reason):
        ScalarDistribution("uniform", *parameters)


def test_fixed_wind_requires_zero_spread_and_respects_the_floor() -> None:
    """A clamped true wind and an error-free estimate both have zero speed."""
    with pytest.raises(ValueError, match="zero spread"):
        replace(_WIND.true_speed_mps, spread=1)
    calm = ScalarDistribution("fixed", -2, minimum=0)
    (trial,) = sample_wind_trials(replace(_WIND, true_speed_mps=calm))
    assert trial.true_speed_mps == trial.estimated_speed_mps == 0
    assert trial.speed_error_mps == 0


def test_wind_spec_rejects_a_variation_only_distribution() -> None:
    """A triangular spread is defined for variation but has no wind v1 meaning."""
    payload = json.loads('{"kind":"triangular","center":5,"spread":1,"minimum":0}')
    with pytest.raises(ValueError, match="unsupported distribution"):
        ScalarDistribution(**payload)


@pytest.mark.parametrize("minimum", [None, -1.0])
def test_true_speed_needs_a_nonnegative_floor(minimum: float | None) -> None:
    """A positive center does not bound a normal speed distribution."""
    with pytest.raises(ValueError, match="minimum"):
        replace(_WIND, true_speed_mps=ScalarDistribution("normal", 5, 1, minimum))


def test_wind_identity_and_sample_domain_are_checked() -> None:
    """Reject ambiguous provenance, invalid seeds and noncanonical samples."""
    with pytest.raises(ValueError, match="schema"):
        replace(_WIND, schema_version="unknown")
    with pytest.raises(ValueError, match="provenance"):
        replace(_WIND, provenance=" ")
    with pytest.raises(ValueError, match="seed"):
        replace(_WIND, seed=2**32)
    with pytest.raises(ValueError, match="trials"):
        replace(_WIND, trials=0)
    trial = WindTrial(0, 5, 90, 3, -180, -2, 90)
    with pytest.raises(ValueError, match="trial_index"):
        replace(trial, trial_index=-1)
    with pytest.raises(ValueError, match="finite"):
        replace(trial, speed_error_mps=math.nan)
    with pytest.raises(ValueError, match="speeds"):
        replace(trial, estimated_speed_mps=-1)
    with pytest.raises(ValueError, match="bearings"):
        replace(trial, estimated_from_bearing_deg=180)

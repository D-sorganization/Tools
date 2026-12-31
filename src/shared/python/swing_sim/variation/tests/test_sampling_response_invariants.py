"""Independent SI checks for synthetic sampling and response summaries."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from shared.python.contracts import ContractViolationError
from shared.python.swing_sim import variation as var
from shared.python.swing_sim.variation.execution_metadata import make_execution_metadata

_SPEED = f"{var.CATEGORY_DELIVERY}.clubhead_speed_mps"
_TIME = f"{var.CATEGORY_SWING}.impact_time_offset_s"


def _sample_distance(sample: var.MorrisSample) -> var.MorrisEvaluation:
    """Use a constant velocity and a separate two-second synthetic flight."""
    speed = sample.physical_values["speed"]
    distance = speed * sample.physical_values["time"]
    if sample.ordinal == 2:
        return var.MorrisEvaluation("numerical_failure", {"shot": None, "state": None})
    if sample.ordinal == 1:
        return var.MorrisEvaluation(
            "evaluated_no_impact", {"shot": None, "state": distance}
        )
    return var.MorrisEvaluation("evaluated_hit", {"shot": 2 * speed, "state": distance})


@pytest.mark.parametrize("seed", [0, 1729])
@pytest.mark.parametrize("workers", [1, 3])
def test_six_level_morris_steps_in_si_with_partial_outputs(
    seed: int, workers: int
) -> None:
    """Three grid intervals change one physical input on each step."""
    factors = (
        var.MorrisFactor("speed", _SPEED, 10, 20, "m/s"),
        var.MorrisFactor("time", _TIME, -0.02, 0.03, "s"),
    )
    design = var.generate_morris_design(factors, trajectories=5, levels=6, seed=seed)
    prefix = var.generate_morris_design(factors, trajectories=2, levels=6, seed=seed)
    np.testing.assert_array_equal(
        prefix.normalized_points, design.normalized_points[:2]
    )
    grid = np.rint(5 * design.normalized_points)
    np.testing.assert_allclose(grid, 5 * design.normalized_points, atol=1e-14, rtol=0)
    steps = np.diff(grid, axis=1)
    np.testing.assert_array_equal(
        np.sort(np.abs(steps), axis=2), np.tile([0, 3], (5, 2, 1))
    )
    np.testing.assert_array_equal(
        np.argmax(np.abs(steps), axis=2), design.changed_factor_indices
    )
    np.testing.assert_allclose(steps.sum(axis=2) / 5, design.signed_steps)

    outputs = (
        var.MorrisOutput("state", "m"),
        var.MorrisOutput("shot", "m", "shot-outcome"),
    )
    observations = var.evaluate_morris_design(
        design, outputs, _sample_distance, var.MorrisExecutionOptions(n_workers=workers)
    )
    # Six levels imply increments of 2 m/s and 0.01 s respectively.
    speed = 10 + 2 * grid[:, :, 0]
    state = speed * (grid[:, :, 1] - 2) / 100
    shot = speed * 2
    state[0, 2] = np.nan
    shot[0, 1:] = np.nan
    np.testing.assert_allclose(observations.values[:, :, 0], state, atol=1e-14)
    np.testing.assert_allclose(observations.values[:, :, 1], shot)
    assert observations.outcomes[0].tolist() == [
        "evaluated_hit",
        "evaluated_no_impact",
        "numerical_failure",
    ]


def test_pair_separates_zero_response_from_missing_and_nonfinite() -> None:
    """A negative speed change reverses the sign of the finite secant."""
    available = var.AVAILABILITY_AVAILABLE
    missing = var.AVAILABILITY_MISSING
    nonfinite = var.AVAILABILITY_NONFINITE
    baseline = np.array([10, 2, np.nan, 3])
    pair = var.AttributionPair(
        "pair",
        "a",
        "b",
        "evaluated_hit",
        "evaluated_hit",
        40,
        38,
        baseline,
        np.array([13, 2, 5, np.nan]),
        (available, available, missing, available),
        (available, available, available, nonfinite),
    )
    baseline[0] = 99  # A caller's mutable buffer cannot change the saved baseline.
    context = var.AttributionRunContext(
        "model", "synthetic", "target", "a" * 64, "b" * 64, "c" * 64, "d" * 64
    )
    targets = tuple(
        var.AttributionTarget(name, "shot", "m")
        for name in ("carry", "curve", "apex", "miss")
    )
    data = var.PairedAttributionInput(
        var.AttributionSource("speed", _SPEED, "m/s"),
        targets,
        (pair,),
        context,
        context,
        "e" * 64,
    )
    record = var.compute_paired_attribution(data)
    assert record.availability[0].tolist() == [available, available, missing, nonfinite]
    np.testing.assert_equal(record.signed_response[0], [3, 0, np.nan, np.nan])
    np.testing.assert_equal(
        record.local_response_per_source_unit[0], [-1.5, 0, np.nan, np.nan]
    )
    with pytest.raises(ContractViolationError, match="unavailable"):
        replace(pair, perturbed_values=np.array([13, 2, 5, 0]))
    with pytest.raises(ContractViolationError, match="finite"):
        replace(pair, baseline_values=np.array([math.inf, 2, np.nan, 3]))


def _rotated_dispersion() -> var.PositionDispersion:
    # Six points in opposite pairs along three orthogonal axes of lengths 3, 2, 1 m.
    axes = np.array([[1.8, 2.4, 0], [-1.6, 1.2, 0], [0, 0, 1]])
    points = np.concatenate((axes, -axes))
    scales = np.array([1, 1, 2])
    positions = points[:, None, None, :] * scales[None, :, None, None]
    accumulator = var.PositionDispersionAccumulator(sample_count=3, point_count=1)
    accumulator.accept(positions, np.ones((6, 3), dtype=bool))
    return accumulator.freeze(np.array([0, 0.5, 1]), "target", ("ball",))


def test_gaussian_content_and_cubic_volume_under_rescaling() -> None:
    """Use the closed-form radial CDF of a 3-D standard normal at radius two."""
    probability = math.erf(math.sqrt(2)) - 2 * math.sqrt(2 / math.pi) * math.exp(-2)
    data = _rotated_dispersion()
    shape = var.build_confidence_ellipsoids(data, "ball", probability)
    # Unbiased variances are (18, 8, 2)/5. Population RMS divides by six.
    axis_scale = 2 * math.sqrt(2 / 5)
    np.testing.assert_allclose(
        shape.semi_axis_lengths_m[0], axis_scale * np.array([3, 2, 1])
    )
    volume = var.build_dispersion_metric_series(
        data, "ball", var.ELLIPSOID_VOLUME, probability
    )
    assert volume.unit == "m^3"
    np.testing.assert_allclose(
        volume.values, 8 * math.pi * axis_scale**3 * np.array([1, 1, 8])
    )
    rms = var.build_dispersion_metric_series(data, "ball", var.RMS_RADIUS)
    assert rms.unit == "m"
    np.testing.assert_allclose(rms.values, math.sqrt(28 / 6) * np.array([1, 1, 2]))


def test_nonfinite_covariance_splits_otherwise_eligible_interval() -> None:
    """A finite RMS cannot rescue a sample with invalid covariance geometry."""
    data = _rotated_dispersion()
    covariance = data.covariance_m2.copy()
    covariance[1, 0, 0, 0] = math.nan
    broken = replace(data, covariance_m2=covariance)
    rms = var.build_dispersion_metric_series(broken, "ball", var.RMS_RADIUS)
    assert rms.adequacy == ("estimable", "invalid-covariance", "estimable")
    assert math.isnan(rms.values[1])
    criteria = var.LowVariabilityMetricCriteria(
        var.RMS_RADIUS, max_value=5, min_samples=2
    )
    assert len(var.find_ranked_low_variability_intervals(data, criteria)) == 1
    assert var.find_ranked_low_variability_intervals(broken, criteria) == ()


def _trace(
    plan: var.VariationPlan, delta: np.ndarray, valid: np.ndarray
) -> var.TraceResamplingResult:
    dataset = var.VariationDataset(
        plan,
        (_SPEED,),
        (40 + delta)[:, None],
        (),
        np.empty((3, 0)),
        np.ones(3, dtype=bool),
    )
    positions = delta[:, None] * np.array([0.03, -0.04, 0])
    positions[~valid] = np.nan
    times = np.array([0.0])
    traces = var.EnsemblePositionTraces(
        dataset,
        times,
        "target",
        ("ball",),
        positions[:, None, None, :],
        valid[:, None],
        np.full(3, -1),
    )
    return var.resample_position_traces(traces, times)


@pytest.mark.parametrize(
    ("distribution", "variance"),
    [("normal", 16.0), ("uniform", 16 / 3), ("triangular", 16 / 6)],
)
def test_declared_input_variance_is_independent_of_matched_scatter(
    distribution: str, variance: float
) -> None:
    """For symmetric half-width four, uniform and triangular variances differ."""
    spec = var.NoiseSpec(_SPEED, distribution=distribution, scale=4, spec_id="speed")
    plan = var.VariationPlan("delivery", {_SPEED: 40}, (spec,), n_runs=3, seed=17)
    ids = ("a", "b", "c")
    paired = var.ResponseFieldInput(
        "speed",
        "synthetic",
        "layout",
        ids,
        ids,
        ids,
        _trace(plan, np.zeros(3), np.array([True, True, False])),
        _trace(plan, np.array([-2, 2, 4]), np.ones(3, dtype=bool)),
        make_execution_metadata(plan),
        "a" * 64,
    )
    field = var.compute_position_noise_response_field((paired,))
    assert field.input_units == ("m/s",)
    assert field.position_unit == "m"
    sigma = math.sqrt(variance)
    assert paired.normalization_scale == pytest.approx(sigma)
    np.testing.assert_allclose(
        field.signed_response_m_per_declared_scale[0, 0, 0],
        sigma * np.array([0.03, -0.04, 0]),
    )
    assert field.response_magnitude_m_per_declared_scale.item() == pytest.approx(
        0.05 * sigma
    )
    # The matched displacements are ±0.10 m. All three speed offsets have
    # population variance 56/9, and each m/s contributes 0.05 m of displacement.
    assert field.availability_count.item() == 2
    assert field.all_eligible_count.item() == 3
    assert field.matched_absolute_rms_scatter_m.item() == pytest.approx(0.10)
    assert field.all_eligible_absolute_rms_scatter_m.item() == pytest.approx(
        math.sqrt(56) / 60
    )

"""Physical and solver clock contracts for loaded axle-winding trajectories."""

import math
import subprocess
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

from src.astronaut_yoyo import _axle_events
from src.astronaut_yoyo import yoyo_lab_model as model

from ._simulation import simulate
from .test_yoyo_lab_6558_js_parity import _scales


def _loaded_launch(horizon: float) -> model.AxleYoyoParams:
    return model.AxleYoyoParams(
        0.25,
        1.2,
        0.03,
        0.0002,
        80.0,
        0.25,
        25.0,
        0.8,
        max_duration_s=horizon,
        samples_per_segment=9,
    )


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("horizon", [51 / 64, 57 / 64, 51 / 32, 57 / 32])
def test_loaded_clock_stops_on_the_requested_sample(
    engine: str, horizon: float
) -> None:
    """The SI endpoint is supplied exactly, even after a change of wrap."""
    launch = _loaded_launch(horizon)
    run = simulate(launch, engine)
    assert run["termination_reason"] == "horizon"
    assert run["time_s"][-1] == horizon
    assert run["conservation"]["within_tolerances"]
    if horizon < 1:
        assert run["turnaround"] is None
        # The horizon and every eighth of it are dyadic.
        np.testing.assert_array_equal(run["time_s"], np.arange(9) * (horizon / 8))
    else:
        turn = run["turnaround"]["time_s"]
        count = launch.samples_per_segment
        assert 0 < turn < horizon
        assert run["time_s"][count - 1] == run["time_s"][count] == turn


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_positive_loaded_span_cannot_vanish_in_solver_units(engine: str) -> None:
    """The minimum positive second divided by the launch time rounds to zero."""
    launch = _loaded_launch(math.ulp(0.0))
    if engine == "python":
        with pytest.raises(model.YoyoLabError, match="solver span"):
            simulate(launch, engine)
    else:
        with pytest.raises(subprocess.CalledProcessError) as error:
            simulate(launch, engine)
        assert b"RangeError: solver span" in error.value.stderr


@pytest.mark.parametrize(
    "interval",
    [
        (math.nan, 1, 2),
        (1, 0.5, 2),
        (0, math.inf, 2),
        (0, 1, 0),
        (0, 1, math.inf),
        (0, 1, math.ulp(0.0)),
        (0.5, math.nextafter(0.5, 1.0), 2.0**1023),
    ],
)
def test_solver_span_rejects_invalid_clock(
    interval: tuple[float, float, float],
) -> None:
    """The integration requires ordered, finite endpoints and positive scaling."""
    with pytest.raises(model.YoyoLabError, match="solver span"):
        _axle_events.solver_span(*interval)


def test_solver_span_permits_turnaround_at_horizon() -> None:
    """A rewind can have exactly zero time left at the wrap change."""
    assert _axle_events.solver_span(1.5, 1.5, 2.0) == (0.75, 0.75)


def _check_turnaround_cutoff(launch: model.AxleYoyoParams, engine: str) -> None:
    # DOP853 and Dormand-Prince can put the root on opposite sides of the
    # last sample. Bracket it by the specified 1e-11 L/V event accuracy.
    scales = _scales(launch)
    assert scales is not None
    event_accuracy_s = 1e-11 * scales[1]
    cutoff = launch.max_duration_s
    before, after = cutoff - event_accuracy_s, cutoff + event_accuracy_s
    for horizon in (before, cutoff, after):
        run = simulate(replace(launch, max_duration_s=horizon), engine)
        assert run["termination_reason"] == "horizon"
        assert run["time_s"][-1] == horizon
        assert run["conservation"]["within_tolerances"]
        turn = run["turnaround"]
        if turn is None:
            assert horizon != after
            assert run["length_m"][-1] <= launch.max_length_m
        else:
            assert before < turn["time_s"] <= horizon
            assert turn["wrap_sides"][0] == -turn["wrap_sides"][1]


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_turnaround_rounding_past_the_horizon_still_stops_there(engine: str) -> None:
    """Scaling the turnaround back to seconds can round one ulp past the horizon."""
    horizon = 1.5846652025528367
    launch = model.AxleYoyoParams(
        0.27694570669321883,
        1.2,
        0.010114828967524173,
        0.0003518257854334017,
        80.0,
        0.4163201740247372,
        57.55331578615677,
        0.5463831899401614,
        max_duration_s=horizon,
        samples_per_segment=9,
    )
    _check_turnaround_cutoff(launch, engine)


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_turnaround_within_rounding_of_the_horizon_stops_there(engine: str) -> None:
    """A turnaround just short of the horizon can equal it in solver units."""
    horizon = 0.400512849963281
    launch = model.AxleYoyoParams(
        0.22845659881102803,
        1.2,
        0.04971818433275857,
        0.0006667985943774838,
        80.0,
        0.4548307699272842,
        48.87188330613555,
        0.9413115341370653,
        max_duration_s=horizon,
        samples_per_segment=9,
    )
    _check_turnaround_cutoff(launch, engine)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("outward", [False, True])
def test_inward_departure_at_full_extension_reaches_short_horizon(
    engine: str, sign: int, outward: bool
) -> None:
    """A step rounding back to full length cannot initiate another impact."""
    # After any launch impulse, l' = -1/2 m/s and T = 1/2 N. The browser's
    # first step (1/100 of the interval) cannot resolve the length change.
    launch = model.AxleYoyoParams(
        initial_length_m=1.0,
        max_length_m=1.0,
        axle_radius_m=1 / 8,
        axle_inertia_kgm2=1 / 64,
        mass_hand_kg=2.0,
        mass_axle_kg=2.0,
        initial_spin_radps=5.0 * sign,
        initial_angular_rate_radps=float(sign),
        wrap_side=-sign if outward else sign,
        max_duration_s=2.0**-49,
        samples_per_segment=9,
    )
    run = simulate(launch, engine)
    assert run["termination_reason"] == "horizon"
    assert run["time_s"][-1] == launch.max_duration_s
    assert run["length_m"][-1] < launch.max_length_m
    assert run["tension_n"][0] == 0.5
    assert run["conservation"]["within_tolerances"]
    if outward:
        assert run["turnaround"]["time_s"] == 0
        assert tuple(run["turnaround"]["wrap_sides"]) == (-sign, sign)
    else:
        assert run["turnaround"] is None


@pytest.mark.parametrize(
    "span",
    [
        (0, 10**400, 1),
        (10**400, 10**400, 1),
        (0, 1, 10**400),
        (math.ulp(0.0), 1.0, 2.0),
        (np.bool_(False), 1, 1),
        (0, np.bool_(True), 1),
        (0, 1, np.bool_(True)),
    ],
)
def test_unrepresentable_clock_inputs_raise_domain_error(
    span: tuple[float, float, float],
) -> None:
    """Neither a lost start time nor an integer overflow is an SI interval."""
    with pytest.raises(model.YoyoLabError, match="solver span"):
        _axle_events.solver_span(*span)


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_turnaround_at_last_solver_knot_has_no_remaining_step(engine: str) -> None:
    """A one-ULP SI remainder has no distinct absolute solver endpoint."""
    # l² = 1 - 15t/16 + (1 + 4(23/8)²)t²/16 reaches (67/32)² at t=3/2.
    start = 1.5
    horizon = math.nextafter(start, math.inf)
    launch = model.AxleYoyoParams(
        1.0,
        67 / 32,
        0.25,
        3 / 16,
        2.0,
        2.0,
        1.0,
        23 / 8,
        max_duration_s=horizon,
        samples_per_segment=9,
    )
    scales = _scales(launch)
    assert scales is not None
    scale = scales[1]
    assert start / scale == horizon / scale and (horizon - start) / scale > 0
    with pytest.raises(model.YoyoLabError, match="solver span"):
        _axle_events.solver_span(start, horizon, scale)
    # Classify the last knot before requesting a collapsed rewind span.
    run = simulate(launch, engine)
    assert run["turnaround"]["time_s"] == horizon
    count = launch.samples_per_segment
    np.testing.assert_array_equal(run["time_s"][count - 1 :], horizon)
    assert run["termination_reason"] == "horizon"
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_loaded_clock_still_short_of_extension(engine: str) -> None:
    """The old browser knot precedes the true root at 3.93709512782033498… s."""
    horizon = math.nextafter(3.937095127820251, math.inf)
    launch = replace(_loaded_launch(horizon), initial_spin_radps=7.0)
    run = simulate(launch, engine)
    assert run["turnaround"] is None
    assert run["length_m"][-1] == 1.1999999999999789
    assert run["time_s"][-1] == horizon
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("samples", [True, np.bool_(True), 0, 1, 2.5])
def test_branch_requires_at_least_two_integer_samples(samples: int) -> None:
    """A branch must include both ends even if they coincide."""
    with pytest.raises(model.YoyoLabError):
        _axle_events.branch_clock((0.0, 1.0), 1.0, samples, None)


@pytest.mark.parametrize("scale", [False, 0.0, -1.0, math.inf, math.nan, 10**400])
@pytest.mark.parametrize("stop", [None, 1.0])
def test_invalid_sampling_scale_fails_closed(scale: float, stop: float | None) -> None:
    """Both event and horizon grids require a finite, positive time scale."""
    with pytest.raises(model.YoyoLabError):
        _axle_events.branch_clock((0.0, 1.0), scale, 2, stop)


@pytest.mark.parametrize("stop", [0.5, math.nan, math.inf, True])
def test_branch_stop_must_be_finite_and_ordered(stop: float) -> None:
    """A supplied SI stop cannot reverse the observation clock."""
    with pytest.raises(model.YoyoLabError):
        _axle_events.branch_clock((1.0, 2.0), 1.0, 3, stop)


def test_roundtrip_cannot_extrapolate_dense_output() -> None:
    """The SI stop maps one ULP past the final solver knot."""
    end = scale = 0.1
    stop = end * scale
    assert stop / scale == math.nextafter(end, math.inf)
    times, knots = _axle_events.branch_clock((0.0, end), scale, 9, stop)
    assert times[-1] == stop
    assert knots[-1] == end
    assert np.all((knots >= 0) & (knots <= end))


@pytest.mark.parametrize("stop", [-0.0, None])
def test_clock_outputs_use_positive_zero(stop: float | None) -> None:
    """Both units have a unique representation of the launch instant."""
    span = _axle_events.solver_span(-0.0, -0.0, 2.0)
    assert not np.any(np.signbit(span))
    times, knots = _axle_events.branch_clock((-0.0, -0.0), 2.0, 2, stop)
    assert not np.any(np.signbit(times))
    assert not np.any(np.signbit(knots))


def test_scaled_duration_must_resolve_in_relative_units_too() -> None:
    """Absolute endpoints can straddle a rounding boundary even for a lost span."""
    first = 5 * 2.0**-52
    last = math.nextafter(first, math.inf)
    scale = 2.0**1023
    assert 0 < first / scale < last / scale
    assert (last - first) / scale == 0
    with pytest.raises(model.YoyoLabError, match="solver span"):
        _axle_events.solver_span(first, last, scale)


@pytest.mark.parametrize("mode", ["raise", "ignore"])
def test_clamping_cannot_hide_infinite_solver_time(
    mode: Literal["raise", "ignore"],
) -> None:
    """A finite physical time can overflow in solver units before clipping."""
    with np.errstate(over=mode), pytest.raises(model.YoyoLabError):
        _axle_events.branch_clock((0.0, 1.0), math.ulp(0.0), 2, 1.0)


@pytest.mark.parametrize("stop", [None, 5 * math.ulp(0.0)])
@pytest.mark.parametrize("mode", ["raise", "ignore"])
def test_subnormal_grids_stay_within_the_interval(
    stop: float | None, mode: Literal["raise", "ignore"]
) -> None:
    """Five representable spacings over eight steps require repeated samples."""
    end = 5 * math.ulp(0.0)
    with np.errstate(all=mode):
        physical, solver = _axle_events.branch_clock((0.0, end), 1.0, 9, stop)
    expected = [round(i * 5 / 8) * math.ulp(0.0) for i in range(9)]
    np.testing.assert_array_equal(physical, expected)
    np.testing.assert_array_equal(solver, expected)


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_immediate_clearance_precedes_even_a_subnormal_horizon(engine: str) -> None:
    """A launch event needs no solver span and stays at exactly zero seconds."""
    launch = replace(_loaded_launch(math.ulp(0.0)), initial_length_m=0.06, wrap_side=1)
    run = simulate(launch, engine)
    assert run["termination_reason"] == "hand_clearance"
    assert run["hand_clearance_time_s"] == 0.0
    np.testing.assert_array_equal(run["time_s"], 0.0)

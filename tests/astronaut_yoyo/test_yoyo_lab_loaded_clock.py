"""Physical and solver clock contracts for loaded axle-winding trajectories."""

import math
import subprocess
from dataclasses import replace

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

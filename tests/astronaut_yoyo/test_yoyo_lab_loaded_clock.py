"""Physical and solver clock contracts for loaded axle-winding trajectories."""

import math
import subprocess

import numpy as np
import pytest

from src.astronaut_yoyo import _axle_events
from src.astronaut_yoyo import yoyo_lab_model as model

from ._simulation import simulate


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

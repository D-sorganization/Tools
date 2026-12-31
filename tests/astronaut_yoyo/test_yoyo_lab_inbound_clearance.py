"""Loaded hand-clearance roots inside one accepted step (Tools #6558)."""

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from src.astronaut_yoyo._clearance import inbound_clearance
from src.astronaut_yoyo.yoyo_lab_model import AxleYoyoParams, YoyoLabError

from ._simulation import simulate


def _launch(sign: int, rate: float) -> AxleYoyoParams:
    # μ=1, I+μa²=3/4. For l0=1 and |ω|=1, the discriminant of
    # l²(t) - 1/4 (using half the linear coefficient) is (1/4 - 2r)/16.
    return AxleYoyoParams(
        initial_length_m=1.0,
        max_length_m=1.25,
        axle_radius_m=0.25,
        axle_inertia_kgm2=11 / 16,
        mass_hand_kg=2.0,
        mass_axle_kg=2.0,
        initial_spin_radps=float(sign),
        initial_angular_rate_radps=sign * rate,
        wrap_side=sign,
        max_duration_s=5.0,
        samples_per_segment=7,
    )


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("power", [14, 24, 29])
@pytest.mark.parametrize("flip", [False, True])
def test_first_inbound_root(engine: str, sign: int, power: int, flip: bool) -> None:
    """Both crossings can fit between accepted steps, even after a wrap flip."""
    # sqrt(discriminant) = 2^-power exactly. The smallest perturbation
    # is two representable rates below the double root.
    rate = 1 / 8 - 2.0 ** (3 - 2 * power)
    params = _launch(sign, rate)
    if flip:
        params = replace(params, max_length_m=1.0, wrap_side=-sign)
    root = Fraction(3, 1) / (1 - Fraction(rate) + 4 * Fraction(1, 2**power))
    run = simulate(params, engine)
    assert run["termination_reason"] == "hand_clearance"
    assert (run["turnaround"] is not None) == flip
    arrival = run["hand_clearance_time_s"]
    assert math.nextafter(arrival, 0.0) < root <= arrival
    assert run["time_s"][-1] == run["hand_clearance_time_s"]
    assert run["length_m"][-1] == 0.5
    assert np.all(np.asarray(run["length_m"]) >= 0.5)
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("rate", [1 / 8, math.nextafter(1 / 8, 1.0)])
def test_no_inbound_crossing(engine: str, rate: float) -> None:
    """A zero-speed tangency and a strict miss have no descending root."""
    run = simulate(_launch(1, rate), engine)
    assert run["termination_reason"] == "horizon"
    assert run["hand_clearance_time_s"] is None
    assert run["length_m"][-1] > 0.5
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_clearance_at_closed_horizon(engine: str) -> None:
    """With rate 3/32 the two exact roots are 96/37 and 32/7 seconds."""
    params = _launch(1, 3 / 32)
    root = Fraction(96, 37)
    before = math.nextafter(float(root), 0.0)
    after = math.nextafter(float(root), math.inf)
    assert before < root < after
    short = simulate(replace(params, max_duration_s=before), engine)
    assert short["termination_reason"] == "horizon"
    assert short["time_s"][-1] == before
    long = simulate(replace(params, max_duration_s=after), engine)
    assert long["termination_reason"] == "hand_clearance"
    assert long["hand_clearance_time_s"] <= after


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_return_after_loaded_payout(engine: str, sign: int, direction: int) -> None:
    """A full payout cannot change the sign of the launch discriminant."""
    rate = math.nextafter(1 / 8, 1 / 8 + direction)
    params = replace(_launch(sign, rate), wrap_side=-sign, max_duration_s=7.0)
    run = simulate(params, engine)
    assert run["conservation"]["within_tolerances"]
    turn = run["turnaround"]["time_s"]
    assert 1 < turn < 2
    if direction >= 0:
        assert run["termination_reason"] == "horizon"
        assert run["hand_clearance_time_s"] is None
        return
    # The return from L to l0 takes exactly as long as the payout.
    # One representable rate below 1/8 gives D = 2^-59.
    elapsed = 3 / (1 - rate + 4 * math.sqrt(2.0**-59))
    scale = params.max_length_m / math.sqrt((0.75 + rate**2) / 4)
    assert abs(run["hand_clearance_time_s"] - (2 * turn + elapsed)) <= 1e-11 * scale
    assert run["length_m"][-1] == 0.5
    assert sign * (run["spin_radps"][-1] - run["angular_rate_radps"][-1]) > 0


@pytest.mark.parametrize(
    "branch",
    [
        (0, 0, 1),
        (math.inf, 0, 1),
        (1, -1, 1),
        (1, 6, 1),
        (1, 0, 0.5),
        (1, 0, 2),
        (1, 0, math.nan),
        (True, 0, 1),
    ],
)
def test_inbound_clearance_rejects_invalid_branch(
    branch: tuple[float, float, float],
) -> None:
    """Only an unresolved inbound segment above the hand needs a root."""
    with pytest.raises(YoyoLabError, match="inbound branch"):
        inbound_clearance(_launch(1, 0.125), *branch)

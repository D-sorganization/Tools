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


def _constant_speed_return(sign: int, limit: float, horizon: float) -> AxleYoyoParams:
    return replace(
        _launch(sign, -2.0),
        axle_inertia_kgm2=7 / 16,
        wrap_side=-sign,
        max_length_m=limit,
        max_duration_s=horizon,
    )


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_loaded_rewind_clock_from_launch(
    engine: str, sign: int, direction: int
) -> None:
    """Rounding a 2/3 s payout must not delay the exact 2 s hand event."""
    # μ = 1, I + μa² = 1/2, so l² = (1 + 3t/4)² on payout.
    # From L = 3/2 the return to 2a = 1/2 takes exactly 4/3 s.
    horizon = math.nextafter(2.0, 2.0 + direction)
    run = simulate(_constant_speed_return(sign, 1.5, horizon), engine)
    turn = run["turnaround"]["time_s"]
    assert math.nextafter(turn, 0.0) < Fraction(2, 3) <= turn
    assert run["conservation"]["within_tolerances"]
    if direction < 0:
        assert run["termination_reason"] == "horizon"
        assert run["hand_clearance_time_s"] is None
        assert run["time_s"][-1] == horizon
        assert run["length_m"][-1] == float(2 - 3 * Fraction(horizon) / 4)
    else:
        assert run["termination_reason"] == "hand_clearance"
        assert run["hand_clearance_time_s"] == run["time_s"][-1] == 2.0
        assert run["length_m"][-1] == 0.5


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_loaded_rewind_with_two_irrational_travel_times(engine: str, sign: int) -> None:
    """Bound each independent leg with rational intervals from integer roots."""
    # l² = 1 + 3t/2 + 19t²/48. The two times to sum are
    # (2√609 - 36)/19 and (2√609 - 6√17)/19.
    scale = 2**80
    payout = 2 * math.isqrt(609 * scale**2)
    hand = 6 * math.isqrt(17 * scale**2)
    lower = Fraction(2 * payout - 36 * scale - hand - 6, 19 * scale)
    upper = lower + Fraction(10, 19 * scale)
    arrival = float(upper)
    before = math.nextafter(arrival, 0.0)
    assert before < lower < upper <= arrival
    params = replace(
        _launch(sign, -2.0), max_length_m=1.5, wrap_side=-sign, max_duration_s=arrival
    )
    assert (
        simulate(replace(params, max_duration_s=before), engine)["termination_reason"]
        == "horizon"
    )
    run = simulate(params, engine)
    assert run["hand_clearance_time_s"] == arrival
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_immediate_loaded_flip_just_short_of_clearance(engine: str, sign: int) -> None:
    """A rounded length equal to 2a is not proof of arrival."""
    # Returning from L = 1 at launch gives l(t) = 1 - 3t/4. The nearest
    # double to 2/3 lies below it, but the length already rounds to 1/2.
    horizon = float(Fraction(2, 3))
    assert horizon < Fraction(2, 3)
    run = simulate(_constant_speed_return(sign, 1.0, horizon), engine)
    assert run["turnaround"]["time_s"] == 0
    assert run["termination_reason"] == "horizon"
    assert run["hand_clearance_time_s"] is None
    assert run["length_m"][-1] == 0.5

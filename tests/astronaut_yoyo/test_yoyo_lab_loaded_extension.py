"""Loaded full extension at a closed observation horizon (Tools #6558)."""

import math
from fractions import Fraction

import pytest

from src.astronaut_yoyo.yoyo_lab_model import AxleYoyoParams

from ._simulation import simulate


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize(
    "fixture",
    [(0.5, 2.0, 4.0), (1.0, 1.5, 2.0), (2.0, 1.25, 1.0)],
)
def test_loaded_extension_at_last_sample(
    engine: str, sign: int, before: bool, fixture: tuple[float, float, float]
) -> None:
    """Outward, tangent and initially inward launches reach L at exact times."""
    # μ = 1, I + μa² = 1/4. For both mirror images,
    # l²(t) = 1 + (1-r)t/2 + (1+4r²)t²/16. None reaches 2a first.
    rate, limit, arrival = fixture
    horizon = math.nextafter(arrival, 0.0) if before else arrival
    params = AxleYoyoParams(
        1.0,
        limit,
        0.25,
        3 / 16,
        2.0,
        2.0,
        float(sign),
        sign * rate,
        max_duration_s=horizon,
        samples_per_segment=9,
    )
    run = simulate(params, engine)
    assert run["termination_reason"] == "horizon"
    assert run["time_s"][-1] == horizon
    assert run["conservation"]["within_tolerances"]
    turn = run["turnaround"]
    if before:
        assert turn is None
        # Only the first case is more than half an ulp short of L.
        expected = math.nextafter(limit, 0.0) if rate == 0.5 else limit
        assert run["length_m"][-1] == expected
    else:
        assert turn is not None and turn["time_s"] == arrival
        assert tuple(turn["wrap_sides"]) == (-sign, sign)
        assert tuple(run["length_m"][8:10]) == (limit, limit)
        assert tuple(run["time_s"][8:10]) == (arrival, arrival)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("side", [-1, 1])
def test_loaded_irrational_extension(engine: str, side: int) -> None:
    """The arrival is the first binary64 time enclosing the positive root."""
    # l² = 1 - s*t/4 + t²/8, with L = 3/2. Both paths stay above 2a.
    params = AxleYoyoParams(
        1.0,
        1.5,
        0.25,
        3 / 16,
        2.0,
        2.0,
        1.0,
        0.5,
        wrap_side=side,
        max_duration_s=5.0,
        samples_per_segment=5,
    )
    run = simulate(params, engine)
    moment = run["turnaround"]["time_s"]
    lower = Fraction(math.nextafter(moment, 0.0))
    upper = Fraction(moment)
    assert lower**2 - 2 * side * lower < 10 <= upper**2 - 2 * side * upper
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("inward", [False, True])
@pytest.mark.parametrize("phase", ["minimum", "before", "at", "after"])
def test_second_extension_uses_the_launch_clock(
    engine: str, sign: int, inward: bool, phase: str
) -> None:
    """Resolve the outward return even when the last solver step misses it."""
    # l² = 1 ± t/4 + t²/8 until extension. After the flip at t1,
    # l² = 4 - 5u/4 + u²/8, u = t - t1. Its minimum 7/8 is above (2a)².
    first = 6.0 if inward else 4.0
    second = first + 10.0
    horizon = {
        "minimum": first + 5.0,
        "before": math.nextafter(second, 0.0),
        "at": second,
        "after": second + 1.0,
    }[phase]
    params = AxleYoyoParams(
        1.0,
        2.0,
        0.25,
        3 / 16,
        2.0,
        2.0,
        float(sign),
        sign / 2,
        wrap_side=sign if inward else -sign,
        max_duration_s=horizon,
        samples_per_segment=9,
    )
    run = simulate(params, engine)
    assert run["turnaround"]["time_s"] == first
    assert run["termination_reason"] == (
        "horizon" if horizon < second else "turnaround"
    )
    assert run["time_s"][-1] == min(horizon, second)
    assert run["hand_clearance_time_s"] is None
    assert max(run["length_m"]) <= params.max_length_m
    if phase == "minimum":
        assert run["length_m"][-1] == math.sqrt(7 / 8)
    elif phase == "before":
        assert run["length_m"][-1] < params.max_length_m
    else:
        assert run["length_m"][-1] == params.max_length_m
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("arrived", [False, True])
def test_rewind_smaller_than_half_a_length_ulp(
    engine: str, sign: int, arrived: bool
) -> None:
    """All sampled lengths round to L, but only an outward return ends the run."""
    delta = 2.0**-30
    rate = 1.0 - delta
    # After an immediate jump, l² - 1 = -δt/2 + (1 + 4r²)t²/16.
    root = 8 * Fraction(delta) / (1 + 4 * Fraction(rate) ** 2)
    arrival = float(root)
    if arrival < root:
        arrival = math.nextafter(arrival, math.inf)
    horizon = 2 * delta if arrived else delta
    params = AxleYoyoParams(
        1.0,
        1.0,
        0.25,
        3 / 16,
        2.0,
        2.0,
        float(sign),
        sign * rate,
        max_duration_s=horizon,
        samples_per_segment=9,
    )
    run = simulate(params, engine)
    assert run["turnaround"]["time_s"] == 0.0
    assert run["termination_reason"] == ("turnaround" if arrived else "horizon")
    assert run["time_s"][-1] == (arrival if arrived else horizon)
    assert set(run["length_m"]) == {1.0}
    assert run["conservation"]["within_tolerances"]

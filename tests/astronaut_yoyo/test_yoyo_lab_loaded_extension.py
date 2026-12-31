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

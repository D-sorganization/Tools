"""Neutral event times and loaded spins at the observation horizon (#6558)."""

from __future__ import annotations

import math
import subprocess
from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from src.astronaut_yoyo import yoyo_lab_model as model

from ._simulation import simulate

_RADIUS = 1 / 32
_EVENT = 20.0
_BEFORE = math.nextafter(_EVENT, 0.0)
_AFTER = math.nextafter(_EVENT, math.inf)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("horizon", [_BEFORE, _EVENT, _AFTER])
@pytest.mark.parametrize("path", ["payout", "inbound", "round_trip"])
def test_neutral_event_at_closed_horizon(
    engine: str, sign: int, horizon: float, path: str
) -> None:
    """Each path travels exactly 5/8 m at 1/32 m/s to the event of interest."""
    launch, limit = {
        "payout": (3 / 8, 1.0),
        "inbound": (11 / 16, 1.0),
        "round_trip": (5 / 16, 1 / 2),
    }[path]
    params = model.AxleYoyoParams(
        launch,
        limit,
        _RADIUS,
        0.001,
        80.0,
        0.25,
        float(sign),
        wrap_side=sign if path == "inbound" else -sign,
        max_duration_s=horizon,
    )
    run = simulate(params, engine)
    turned = run["turnaround"]
    expected_turn = 6.0 if path == "round_trip" else None
    if path == "payout" and horizon >= _EVENT:
        expected_turn = _EVENT
    assert (turned["time_s"] if turned else None) == expected_turn
    cleared = path != "payout" and horizon >= _EVENT
    assert run["hand_clearance_time_s"] == (_EVENT if cleared else None)
    assert run["termination_reason"] == ("hand_clearance" if cleared else "horizon")
    assert run["time_s"][-1] == (_EVENT if cleared else horizon)
    assert run["wrap_side"][-1] == (
        sign if expected_turn or path == "inbound" else -sign
    )
    assert all(tension == 0.0 for tension in run["tension_n"])
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("opposing_torque", [False, True])
def test_spin_direction_with_tiny_nonzero_launch(
    engine: str, sign: int, opposing_torque: bool
) -> None:
    """Positive tension makes the sign of the spin acceleration exactly −s."""
    radius = 2.0**-5
    spin = sign * 2.0**-550
    params = model.AxleYoyoParams(
        initial_length_m=0.5,
        max_length_m=1.0,
        axle_radius_m=radius,
        axle_inertia_kgm2=1.5 * radius**2,
        mass_hand_kg=1.0,
        mass_axle_kg=1.0,
        initial_spin_radps=spin,
        initial_angular_rate_radps=-4.0 * sign,
        wrap_side=sign if opposing_torque else -sign,
        max_duration_s=2.0**-6,
    )
    run = simulate(params, engine)
    assert run["termination_reason"] == "horizon"
    assert run["turnaround"] is None
    assert run["conservation"]["within_tolerances"]
    assert min(run["tension_n"]) > 0
    spins = run["spin_radps"]
    assert spins[0] == spin
    assert (float(spins[-1]) * sign < 0) is opposing_torque
    assert run["spin_crossed_zero"] is opposing_torque


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("horizon", [4.0, 8.0, 13.0, 26.0])
def test_neutral_samples_obey_no_slip_exactly(
    engine: str, sign: int, horizon: float
) -> None:
    """All times and lengths on this grid are exactly representable in binary64."""
    launch, limit, turn_time = 3 / 8, 5 / 8, 8.0
    params = model.AxleYoyoParams(
        launch,
        limit,
        _RADIUS,
        0.001,
        80.0,
        0.25,
        float(sign),
        initial_angle_rad=sign * 0.75,
        max_duration_s=horizon,
        samples_per_segment=9,
    )
    run = simulate(params, engine)
    assert run["time_s"][-1] == horizon
    assert list(run["length_m"]) == [
        limit - _RADIUS * abs(time - turn_time) for time in run["time_s"]
    ]
    assert set(run["spin_radps"]) == {sign}
    assert set(run["angular_rate_radps"]) == set(run["tension_n"]) == {0}
    if horizon >= turn_time:
        assert tuple(run["turnaround"]["spins_radps"]) == (sign, sign)
        assert run["length_m"][8] == run["length_m"][9] == limit
    if horizon == 26:
        assert run["hand_clearance_time_s"] == horizon
        assert run["length_m"][-1] == 2 * _RADIUS


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_clearance_length_survives_rounded_arrival(engine: str, sign: int) -> None:
    """At unit line speed, 1.5 − 2a rounds to 1.5 s but clearance is still 2a."""
    radius = 2.0**-60
    params = model.AxleYoyoParams(
        0.5,
        1.0,
        radius,
        1.5 * radius**2,
        1.0,
        1.0,
        sign / radius,
        samples_per_segment=9,
        max_duration_s=2.0,
    )
    run = simulate(params, engine)
    assert run["hand_clearance_time_s"] == 1.5
    assert run["length_m"][-1] == 2 * radius
    assert min(run["length_m"]) == 2 * radius
    assert max(run["length_m"]) == 1.0
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize(
    ("spin", "options", "scale"),
    [
        (2.0**-550, {}, "launch energy"),
        (0.0, {"initial_angular_rate_radps": -(2.0**-550)}, "launch energy"),
        (-(2.0**540), {}, "launch energy"),
        (2.0**-530, {"mass_hand_kg": 256.0}, "launch speed"),
        (
            2.0**-530,
            {"mass_hand_kg": 256.0, "initial_length_m": 2 * _RADIUS, "wrap_side": 1},
            "launch speed",
        ),
        (2.0**-490, {"max_length_m": 2.0**600}, "launch time"),
    ],
)
def test_nonzero_motion_needs_representable_scales(
    engine: str, spin: float, options: dict[str, Any], scale: str
) -> None:
    """A rounded zero cannot certify rest or normalize a moving trajectory."""
    base = model.AxleYoyoParams(0.5, 1.0, _RADIUS, 1.5 * _RADIUS**2, 1.0, 1.0, spin)
    params = replace(base, **options)
    if engine == "python":
        with pytest.raises(model.YoyoLabError, match=scale):
            simulate(params, engine)
    else:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            simulate(params, engine)
        assert f"RangeError: {scale}" in caught.value.stderr.decode()


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_resolved_slow_payout_reaches_extension(engine: str) -> None:
    """At spin 2^-490, energy is 2^-990 J and half a metre takes 2^494 s."""
    arrival = 2.0**494
    params = model.AxleYoyoParams(
        0.5,
        1.0,
        _RADIUS,
        1.5 * _RADIUS**2,
        1.0,
        1.0,
        2.0**-490,
        max_duration_s=arrival,
    )
    run = simulate(params, engine)
    assert run["turnaround"]["time_s"] == arrival
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize(
    ("spin", "hand_mass", "length", "scale"),
    [
        (2.0**-550, 1.0, 1.0, "energy"),
        (-(2.0**540), 1.0, 1.0, "energy"),
        (2.0**-530, 256.0, 1.0, "speed"),
        (2.0**-490, 1.0, 2.0**600, "time"),
    ],
)
def test_strict_numpy_launch_preserves_the_domain_error(
    spin: float, hand_mass: float, length: float, scale: str
) -> None:
    """Accepted binary64 scalars must report the same launch failure as floats."""
    params = model.AxleYoyoParams(
        0.5,
        np.float64(length),
        _RADIUS,
        1.5 * _RADIUS**2,
        np.float64(hand_mass),
        1.0,
        np.float64(spin),
    )
    with (
        np.errstate(all="raise"),
        pytest.raises(model.YoyoLabError, match=f"launch {scale}"),
    ):
        model.simulate_axle_yoyo(params)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("loaded", [False, True])
def test_uniform_drift_changes_only_world_coordinates(
    engine: str, sign: int, loaded: bool
) -> None:
    """An inertial boost leaves the impulse and all conservation residuals unchanged."""
    spin = sign / 512
    launch = model.AxleYoyoParams(
        initial_length_m=5 / 8,
        max_length_m=3 / 4,
        axle_radius_m=5 / 16,
        axle_inertia_kgm2=1 / 16,
        mass_hand_kg=3.0,
        mass_axle_kg=1.0,
        initial_spin_radps=spin,
        initial_angular_rate_radps=-spin / 8 if loaded else 0.0,
        max_duration_s=512.0,
    )
    drift = (8192.0, -4096.0)
    rest = simulate(launch, engine)
    boosted = simulate(replace(launch, drift_mps=drift), engine)
    assert rest["termination_reason"] == "hand_clearance"
    assert rest["conservation"]["within_tolerances"]
    assert boosted["conservation"] == rest["conservation"]
    assert boosted["turnaround"] == rest["turnaround"]
    np.testing.assert_array_equal(
        boosted["angular_momentum_com_nms"], rest["angular_momentum_com_nms"]
    )
    if not loaded:
        # At L the radius and tether form a 5:12:13 triangle.
        speed = launch.axle_radius_m * abs(spin)
        event = boosted["turnaround"]
        for side, radial in enumerate((12 * speed / 13, -12 * speed / 13)):
            assert event["radial_vel_mps"][side] == pytest.approx(
                radial, rel=1e-12, abs=0
            )
            assert event["tangential_vel_mps"][side] == pytest.approx(
                sign * 5 * speed / 13, rel=1e-12, abs=0
            )
    offset = np.asarray(rest["time_s"])[:, None] * drift
    for body in ("hand", "axle"):
        for field, delta in (("pos", offset), ("vel", drift)):
            key = f"{field}_{body}"
            np.testing.assert_array_equal(boosted[key], np.asarray(rest[key]) + delta)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("spin", [0.0, 1.0])
def test_unrepresentable_world_position_is_rejected(engine: str, spin: float) -> None:
    """A finite COM-frame trajectory cannot certify infinite world positions."""
    launch = model.AxleYoyoParams(
        0.5,
        1.0,
        _RADIUS,
        0.001,
        80.0,
        0.25,
        spin,
        drift_mps=(2.0**1023, 0.0),
        max_duration_s=4.0,
    )
    if engine == "python":
        with pytest.raises(model.YoyoLabError, match="world"):
            simulate(launch, engine)
    else:
        with pytest.raises(subprocess.CalledProcessError) as error:
            simulate(launch, engine)
        assert b"RangeError: world" in error.value.stderr


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_stationary_drift_has_finite_uniform_world_samples(engine: str) -> None:
    """A one-metre translation stays finite even if horizon times index overflows."""
    duration = 2.0**1023
    launch = model.AxleYoyoParams(
        0.5,
        1.0,
        _RADIUS,
        0.001,
        1.0,
        1.0,
        0.0,
        drift_mps=(1 / duration, 0.0),
        max_duration_s=duration,
        samples_per_segment=5,
    )
    run = simulate(launch, engine)
    assert run["termination_reason"] == "stationary"
    assert run["conservation"]["within_tolerances"]
    fractions = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_array_equal(run["time_s"], duration * fractions)
    for body, sign in (("hand", 1), ("axle", -1)):
        position = np.asarray(run[f"pos_{body}"])
        np.testing.assert_array_equal(position[:, 0], fractions + sign / 4)
        np.testing.assert_array_equal(position[:, 1], -sign * _RADIUS / 2)
        np.testing.assert_array_equal(run[f"vel_{body}"], [launch.drift_mps] * 5)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("at_event", [False, True])
@pytest.mark.parametrize(
    "flight",
    [
        ("payout", 1 / 8, 1 / 2, 5 / 8, math.nextafter(1 / 3, math.inf)),
        ("inbound", 1 / 8, 1 / 2, 5 / 8, math.nextafter(2 / 3, math.inf)),
        ("rewind", 1 / 8, 1 / 2, 5 / 8, math.nextafter(4 / 3, math.inf)),
        ("rewind", 1 / 8, 3 / 8, 1 / 2, 1.0),
        ("rewind", 0.1, 1 / 4, 1.0, 31 / 6),
    ],
)
def test_neutral_arrival_between_clock_ticks(
    engine: str,
    sign: int,
    at_event: bool,
    flight: tuple[str, float, float, float, float],
) -> None:
    """An event belongs to the first binary64 horizon covering the exact path."""
    path, radius, launch, limit, arrival = flight
    # In particular 0.1 * 3 rounds up. An early rounding of either the
    # speed or the payout timestamp moves a clearance across a clock tick.
    horizon = arrival if at_event else math.nextafter(arrival, 0)
    base = model.AxleYoyoParams(launch, limit, radius, 0.001, 80.0, 0.25, sign * 3.0)
    params = replace(
        base,
        wrap_side=sign if path == "inbound" else -sign,
        max_duration_s=horizon,
        samples_per_segment=5,
    )
    run = simulate(params, engine)
    turned = run["turnaround"]
    if path == "payout":
        assert (turned["time_s"] if turned else None) == (arrival if at_event else None)
    else:
        assert (turned is not None) == (path == "rewind")
    cleared = path != "payout" and at_event
    assert run["hand_clearance_time_s"] == (arrival if cleared else None)
    assert run["termination_reason"] == ("hand_clearance" if cleared else "horizon")
    assert run["time_s"][-1] == horizon
    assert run["conservation"]["within_tolerances"]
    assert set(run["tension_n"]) == {0}
    if at_event:
        expected = limit if path == "payout" else 2 * radius
    else:
        distance = Fraction(radius) * 3 * Fraction(horizon)
        endpoint = {
            "payout": Fraction(launch) + distance,
            "inbound": Fraction(launch) - distance,
            "rewind": 2 * Fraction(limit) - Fraction(launch) - distance,
        }
        expected = float(endpoint[path])
    assert run["length_m"][-1] == expected


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_neutral_clearance_at_launch_is_exact_zero(engine: str, sign: int) -> None:
    """An inbound launch on the boundary has no elapsed travel."""
    params = model.AxleYoyoParams(
        2 * _RADIUS, 1.0, _RADIUS, 0.001, 80.0, 0.25, float(sign), wrap_side=sign
    )
    run = simulate(params, engine)
    assert run["hand_clearance_time_s"] == 0.0
    assert set(run["time_s"]) == {0.0}

"""Neutral event times and loaded spins at the observation horizon (#6558)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from src.astronaut_yoyo import yoyo_lab_model as model
from src.astronaut_yoyo._axle_events import impact_components

_RADIUS = 1 / 32
_EVENT = 20.0
_BEFORE = math.nextafter(_EVENT, 0.0)
_AFTER = math.nextafter(_EVENT, math.inf)
_WEB = Path(model.__file__).parent / "web" / "yoyo_lab.js"


def _simulate(params: model.AxleYoyoParams, engine: str) -> dict[str, Any]:
    if engine == "python":
        return asdict(model.simulate_axle_yoyo(params))
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for browser parity")
    script = (
        "const core = require(process.argv[1]);"
        "const run = core.simulateAxle(JSON.parse(process.argv[2]));"
        "console.log(JSON.stringify(run));"
    )
    output = subprocess.check_output(
        [node, "-e", script, str(_WEB), json.dumps(asdict(params))], timeout=30
    )
    run: dict[str, Any] = json.loads(output)
    return run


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
    run = _simulate(params, engine)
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
    run = _simulate(params, engine)
    assert run["termination_reason"] == "horizon"
    assert run["turnaround"] is None
    assert run["conservation"]["within_tolerances"]
    assert min(run["tension_n"]) > 0
    spins = run["spin_radps"]
    assert spins[0] == spin
    assert (float(spins[-1]) * sign < 0) is opposing_torque
    assert run["spin_crossed_zero"] is opposing_torque


def _triangle_event(
    engine: str, rates: tuple[float, float], angle: float, horizon: float
) -> dict[str, Any]:
    spin, rate = rates
    params = model.AxleYoyoParams(
        initial_length_m=12.0,
        max_length_m=12.0,
        axle_radius_m=5.0,
        axle_inertia_kgm2=25.0,
        mass_hand_kg=1.0,
        mass_axle_kg=1.0,
        initial_spin_radps=spin,
        initial_angular_rate_radps=rate,
        initial_angle_rad=angle,
        max_duration_s=horizon,
        samples_per_segment=3,
    )
    event = _simulate(params, engine)["turnaround"]
    assert isinstance(event, dict) and event["time_s"] == 0
    assert tuple(event["spins_radps"]) == (spin, spin)
    return event


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("angle", [0.0, 0.75])
@pytest.mark.parametrize("gap", [1, 13])
def test_radial_impulse_near_tangent(
    engine: str, sign: int, angle: float, gap: int
) -> None:
    """The 5-12-13 triangle gives radial speed 60/13 times the rate gap."""
    difference = gap * math.ulp(1.0)
    spin = sign * (1.0 + difference)
    event = _triangle_event(engine, (spin, float(sign)), angle, 2.0**-60)
    expected = 60 * difference / 13
    assert tuple(event["radial_vel_mps"]) == (expected, -expected)
    before, after = event["tangential_vel_mps"]
    assert before == after


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_pure_radial_turnaround(engine: str, sign: int) -> None:
    """Opposite rates cancel orbital momentum, leaving exactly 780 m/s radial."""
    event = _triangle_event(engine, (sign * 144.0, -sign * 25.0), 0.75, 2.0**-10)
    assert tuple(event["radial_vel_mps"]) == (780, -780)
    assert tuple(event["tangential_vel_mps"]) == (0, 0)


@pytest.mark.parametrize("power", [-600, 600])
def test_impact_components_scale_with_length(power: int) -> None:
    """The projections stay finite when the squared lengths do not resolve."""
    scale = 2.0**power
    lengths = (12 * scale, 5 * scale)
    assert impact_components(lengths, (-25.0, 144.0), -1) == (780 * scale, 0.0)


@pytest.mark.parametrize(
    ("lengths", "side"),
    [((10.0, 5.0), 1), ((12.0, 0.0), 1), ((math.inf, 5.0), 1), ((12.0, 5.0), 0)],
)
def test_invalid_impact_geometry(lengths: tuple[float, float], side: int) -> None:
    """The contact basis requires a valid wrap and a reachable extension."""
    with pytest.raises(ValueError):
        impact_components(lengths, (-25.0, 144.0), side)

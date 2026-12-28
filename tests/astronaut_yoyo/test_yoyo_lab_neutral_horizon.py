"""Neutral event times and loaded spins at the observation horizon (#6558)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.astronaut_yoyo import yoyo_lab_model as model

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
        [node, "-e", script, str(_WEB), json.dumps(asdict(params))],
        timeout=30,
        stderr=subprocess.PIPE,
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
    rest = _simulate(launch, engine)
    boosted = _simulate(replace(launch, drift_mps=drift), engine)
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
            _simulate(launch, engine)
    else:
        with pytest.raises(subprocess.CalledProcessError) as error:
            _simulate(launch, engine)
        assert b"RangeError: world" in error.value.stderr

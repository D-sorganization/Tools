"""Exact neutral event times on either side of the observation horizon (#6558)."""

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

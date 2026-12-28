"""Shared calls to the Python and browser implementations of axle winding."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.astronaut_yoyo import yoyo_lab_model as model

_WEB = Path(model.__file__).parent / "web" / "yoyo_lab.js"


def simulate(params: model.AxleYoyoParams, engine: str) -> dict[str, Any]:
    """Return the full simulation for one of the two parity engines."""
    if engine not in {"python", "javascript"}:
        raise ValueError(f"Unknown engine {engine!r}")
    run = (
        asdict(model.simulate_axle_yoyo(params))
        if engine == "python"
        else _web_run(params)
    )
    # Two samples can share a timestamp on opposite sides of an impulse.
    times = np.asarray(run["time_s"], dtype=float)
    np.testing.assert_equal(times[0], 0.0)
    np.testing.assert_equal(np.isfinite(times).all(), True)
    np.testing.assert_equal((np.diff(times) >= 0.0).all(), True)
    return run


def _web_run(params: model.AxleYoyoParams) -> dict[str, Any]:
    """Invoke the same JavaScript implementation used by the lab."""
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
        stderr=subprocess.PIPE,
        timeout=30,
    )
    run: dict[str, Any] = json.loads(output)
    return run

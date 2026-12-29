"""Clock validation and exact SI endpoint regressions for the loaded yoyo."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.astronaut_yoyo import _axle_events as events
from src.astronaut_yoyo import yoyo_lab_model as model

from ._simulation import simulate
from .test_yoyo_lab_6558_web import CORE, _node
from .test_yoyo_lab_loaded_clock import _loaded_launch

_LIMIT = 100_000


def _browser_probe(script: str) -> Any:
    # Expose closure-local validation to Node without extending the public lab API.
    return _node(
        f"""
const source = require("node:fs").readFileSync({json.dumps(str(CORE))}, "utf8");
const sandbox = {{module: {{exports: {{}}}}}};
require("node:vm").runInNewContext(
  source.replace("simulateAxle: simulateAxle,",
                 "solverSpan, integrateBranch, integer,"),
  sandbox
);
function rejected(call) {{
  try {{ call(); return false; }}
  catch (error) {{ return error.name === "RangeError"; }}
}}
const lab = sandbox.module.exports;
{script}
"""
    )


def test_browser_rejects_invalid_clocks_even_on_immediate_clearance() -> None:
    """Validate SI inputs before any division or inbound short circuit."""
    result = _browser_probe("""
const bad = [[-1, 1, 1], [-2, -1, 1], [2, 1, -1], [1, 0, 1], [0, 0, 0],
             [0, 0, Infinity], [0, 0, -Infinity], [0, 0, -1]];
for (const x of [true, false, null, "1", NaN, Infinity, -Infinity]) {
  bad.push([x, 2, 1], [0, x, 1], [0, 2, x]);
}
const cfg = {rate: 1, handClearance: 2, samples: 2, axleRadius: 1, maxLength: 3};
const failed = bad.filter(([start, horizon, scale]) =>
  !rejected(() => lab.solverSpan(start, horizon, scale)) ||
  [0, 1].some(rate => !rejected(() => lab.integrateBranch(
    {...cfg, rate, spin: 2, duration: horizon}, {time: scale, speed: 1},
    start, [2, 0, rate, 2], 1))));
console.log(JSON.stringify([failed, lab.solverSpan(2, 2, 1), lab.solverSpan(1, 2, 4)]));
""")
    assert result == [[], 0, 0.25]


def test_clearance_on_final_knot_uses_exact_horizon_for_whole_grid() -> None:
    """The browser root converts back to one float below the SI horizon."""
    horizon = 1.6009062862660914
    launch = replace(
        _loaded_launch(horizon),
        initial_spin_radps=4,
        wrap_side=1,
        initial_angular_rate_radps=0.01,
    )
    run = simulate(launch, "javascript")
    assert run["termination_reason"] == "hand_clearance"
    assert run["hand_clearance_time_s"] == horizon
    np.testing.assert_array_equal(run["time_s"], np.arange(9) * (horizon / 8))


@pytest.mark.parametrize("count", [_LIMIT + 1, 10**12, 10**400])
def test_reject_excessive_samples_before_allocation(
    count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected branch must never reach the grid allocator."""
    monkeypatch.setattr(np, "arange", lambda *a, **kw: pytest.fail("allocated grid"))
    with pytest.raises(events.YoyoLabError):
        events.branch_clock((0, 1), 1, count, None)


def test_both_launch_contracts_bound_samples() -> None:
    """Both configuration readers accept the maximum and reject the next count."""
    launch = replace(_loaded_launch(1), samples_per_segment=_LIMIT)
    assert launch.samples_per_segment == _LIMIT
    grid, _ = events.branch_clock((0, 1), 1, _LIMIT, None)
    assert grid.size == _LIMIT and grid[-1] == 1
    with pytest.raises(events.YoyoLabError, match="samples_per_segment"):
        replace(launch, samples_per_segment=_LIMIT + 1)
    assert _browser_probe(f"""
const check = n => lab.integer("samples_per_segment", n);
console.log(JSON.stringify([check({_LIMIT}), rejected(() => check({_LIMIT + 1}))]));
""") == [_LIMIT, True]


@pytest.mark.parametrize(
    "interval", [None, 1, "01", b"01", {}, {0, 1}, range(10**400), (), (1,), (1, 2, 3)]
)
def test_malformed_interval_raises_domain_error(interval: Any) -> None:
    """Unordered and text-like containers are not pairs of clock readings."""
    with pytest.raises(events.YoyoLabError):
        events.branch_clock(interval, 1, 2, None)


def test_negative_zero_is_canonical_before_and_after_sampling() -> None:
    """Even a platform that keeps the negative sign on equal maxima must pass."""
    assert math.copysign(1, events._require_numbers("clock", -0.0)[0]) == 1
    for grid in events.branch_clock((-0.0, -0.0), 1, 2, -0.0):
        assert not np.any(np.signbit(grid))


def _sample_event(
    monkeypatch: pytest.MonkeyPatch, event: int, dense: Any
) -> np.ndarray:
    # Isolate sampling at a known solver knot without approximating a physical root.
    horizon, scale = 0.007, 0.1
    end = horizon / scale
    assert end * scale < horizon and (end * scale) / scale == end
    roots = [np.array([end] if index == event else []) for index in range(3)]
    solution = SimpleNamespace(success=True, t=[0.0, end], t_events=roots, sol=dense)
    monkeypatch.setattr(model, "solve_ivp", lambda *a, **kw: solution)
    initial = np.array([0.25, 0, 0.8, 25])
    times, *_ = model._integrate_branch(
        _loaded_launch(horizon), (0, initial, -1), (12, scale, 1e-10)
    )
    return times


@pytest.mark.parametrize("event", [0, 2])
def test_snap_precedes_sampling(monkeypatch: pytest.MonkeyPatch, event: int) -> None:
    """Both extension and clearance grids use the resolved physical stop."""

    def dense(knots: np.ndarray) -> np.ndarray:
        assert knots[-1] == 0.007 / 0.1
        return np.zeros((4, knots.size))

    grid = _sample_event(monkeypatch, event, dense)
    np.testing.assert_array_equal(grid, np.arange(9) * (0.007 / 8))


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_nonfinite_boundary_sample_cannot_be_overwritten(
    monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    """Validate dense samples before restoring the initial state."""

    def dense(knots: np.ndarray) -> np.ndarray:
        values = np.zeros((4, knots.size))
        values[0, 0] = bad
        return values

    with pytest.raises(events.YoyoLabError, match="dense"):
        _sample_event(monkeypatch, 0, dense)


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_slack_probe_cannot_clip_nonfinite_time(
    monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    """Only finite probe times may be clipped to the solved interval."""

    def probe(interval: Any, state_at: Any, scales: Any) -> float:
        state_at(bad)
        pytest.fail("accepted nonfinite time")

    monkeypatch.setattr(model, "_confirmed_slack", probe)
    with pytest.raises(events.YoyoLabError, match="probe"):
        _sample_event(monkeypatch, 1, lambda _: np.zeros(4))


def test_grid_allocator_has_a_direct_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The allocation boundary also protects direct internal calls."""
    monkeypatch.setattr(np, "arange", lambda *a, **kw: pytest.fail("allocated grid"))
    with pytest.raises(events.YoyoLabError):
        events._time_grid(0, 1, 10**12)


def test_confirmed_slack_is_never_pinned_to_the_horizon() -> None:
    """The first loss of tension precedes the stop that confirmed it."""

    def inspect(knots: np.ndarray) -> np.ndarray:
        np.testing.assert_array_equal(knots, [0.0, 0.125, 0.25])
        return np.zeros((4, knots.size))

    times, _ = events.dense_samples(inspect, (0, 1), (2, 2, 0.5), 3)
    np.testing.assert_array_equal(times, [0, 0.25, 0.5])


def test_finite_slack_probes_stay_on_solved_knots() -> None:
    """Both out-of-bounds neighbours clip to the nearest endpoint."""
    probe = events.bounded_probe(lambda t: np.array([t]), (1.0, 2.0))
    assert probe(math.nextafter(1.0, 0.0))[0] == 1
    assert probe(math.nextafter(2.0, math.inf))[0] == 2

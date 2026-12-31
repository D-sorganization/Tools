"""Adversarial hardening regressions for Astronaut Yoyo (Tools#6654, PR #6652)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.astronaut_yoyo import _axle_events
from src.astronaut_yoyo import yoyo_lab_model as model
from src.astronaut_yoyo.yoyo_lab_model import AxleYoyoParams, YoyoLabError

JS_MODULE = Path(model.__file__).resolve().parent / "web" / "yoyo_lab.js"
_ST0 = np.array([0.25, 0.0, 0.8, 25.0], dtype=float)
_JS_EXPOSE_BRANCH = (
    "const fs = require('fs');"
    "const src = fs.readFileSync(process.argv[1], 'utf8');"
    "const expose = (s) => s.replace("
    "  'return {\\n    simulateAxle: simulateAxle,',"
    "  'return {\\n    _integrateBranch: integrateBranch,'"
    "  + '\\n    simulateAxle: simulateAxle,'"
    ");"
)


def _params(horizon: float = 0.01, samples: int = 5) -> AxleYoyoParams:
    return AxleYoyoParams(
        0.25,
        1.2,
        0.03,
        0.0002,
        80.0,
        0.25,
        25.0,
        0.8,
        max_duration_s=horizon,
        samples_per_segment=samples,
    )


def _fake_ivp(end_nd: float, t_events: list[np.ndarray], sol_fn: Any) -> Any:
    def _runner(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            success=True,
            message="ok",
            t=np.array([0.0, end_nd]),
            t_events=t_events,
            sol=sol_fn,
        )

    return _runner


def _node_eval(script: str, *args: str) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node runtime unavailable")
    completed = subprocess.run(
        [node, "-e", script, str(JS_MODULE), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    payload: dict[str, Any] = json.loads(completed.stdout)
    return payload


@pytest.mark.parametrize(
    "expr",
    [
        "[2.0, 1.0, -1.0]",  # P0-1: double-negative horizon < start & scale < 0
        "[-1.0, 1.0, 1.0]",  # P0-1: negative start
        "[-2.0, -1.0, 1.0]",  # P0-1: negative start and horizon
        "[-1.0, -1.0, 1.0]",  # P0-1: negative zero-length horizon
        "[1.0, 1.0, -1.0]",  # P0-1: negative scale at zero-length horizon
        "[0.0, 0.0, Infinity]",  # P0-1: +Infinity scale at zero-length horizon
        "[0.0, 0.0, -Infinity]",  # P0-1: -Infinity scale at zero-length horizon
        "[false, true, true]",  # P0-1: boolean coercion
        "[null, 1.0, 1.0]",  # P0-1: null coercion
        "['', '1', '1']",  # P0-1: string coercion
        "[NaN, 1.0, 1.0]",  # P0-1: NaN start
        "[1.0, 0.5, 1.0]",  # P0-1: reversed interval
    ],
)
def test_js_solver_span_rejects_invalid_inputs(expr: str) -> None:
    """JS solverSpan rejects negative, reversed, infinite, NaN and coerced inputs."""
    script = (
        "const fs = require('fs');"
        "const src = fs.readFileSync(process.argv[1], 'utf8');"
        "const m = src.match(/function solverSpan[\\s\\S]*?\\n  \\}/);"
        "const finite = (c, v) => {"
        "  if (typeof v !== 'number' || !Number.isFinite(v)) throw new RangeError(c);"
        "  return v;"
        "};"
        "const positive = (c, v) => {"
        "  if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0)"
        "    throw new RangeError(c);"
        "  return v;"
        "};"
        "const solverSpan = new Function("
        "  'finite', 'positive', m[0] + '; return solverSpan;'"
        ")(finite, positive);"
        "const args = new Function('return ' + process.argv[2])();"
        "try { console.log(JSON.stringify({ok: true, val: solverSpan(...args)})); }"
        "catch (e) { console.log(JSON.stringify({ok: false, name: e.name})); }"
    )
    result = _node_eval(script, expr)
    assert result["ok"] is False and result["name"] == "RangeError"


@pytest.mark.parametrize(
    "override",
    [
        "{tStart: -1, duration: 1, time: 1}",
        "{tStart: NaN, duration: 1, time: 1}",
        "{tStart: 2, duration: 1, time: 1}",
        "{tStart: 0, duration: -1, time: 1}",
        "{tStart: 0, duration: Infinity, time: 1}",
        "{tStart: 0, duration: 1, time: -1}",
        "{tStart: 0, duration: 1, time: Infinity}",
        "{tStart: null, duration: 1, time: 1}",
        "{tStart: 0, duration: 1e308, time: 1e-10}",
    ],
)
def test_js_inbound_clearance_validates_span_inputs(override: str) -> None:
    """Inbound clearance in JS integrateBranch cannot bypass span validation."""
    script = (
        _JS_EXPOSE_BRANCH + "const mod = {exports: {}};"
        "new Function('module', 'exports', expose(src))(mod, mod.exports);"
        "const ov = new Function('return (' + process.argv[2] + ')')();"
        "const cfg = {rate: 0.8, handClearance: 0.06, maxLength: 1.2,"
        "  axleRadius: 0.03, duration: ov.duration, samples: 5};"
        "const g = {time: ov.time, speed: 1, aNd: 0.025, sDen: 2,"
        "  epsT: 1e-10, tensionScale: 1};"
        "try {"
        "  mod.exports._integrateBranch(cfg, g, ov.tStart, [0.06, 0, 0.8, 25], 1);"
        "  process.stdout.write(JSON.stringify({ok: true}));"
        "} catch (e) {"
        "  process.stdout.write(JSON.stringify({ok: false, name: e.name}));"
        "}"
    )
    result = _node_eval(script, override)
    assert result["ok"] is False and result["name"] == "RangeError"


def test_js_clearance_snaps_to_horizon_within_rounding() -> None:
    """JS integrateBranch snaps hand_clearance within 1 ULP of horizon like Python."""
    script = (
        _JS_EXPOSE_BRANCH + "const patched = expose(src)"
        "  .replace('hit = firstEvent(attempt, g);',"
        "    'hit = {kind: \"hand_clearance\", tau: 0.5};')"
        "  .replace('landed = landOnEvent(nd, h, side, g, hit.kind);',"
        "    'landed = Object.assign({}, attempt, {h: span});');"
        "const mod = {exports: {}};"
        "new Function('module', 'exports', patched)(mod, mod.exports);"
        "const duration = 1.0, timeScale = 49.0, span = duration / timeScale;"
        "const roundTrip = span * timeScale;"
        "if (!(roundTrip < duration && roundTrip / timeScale >= span))"
        "  throw new Error('fixture');"
        "const cfg = {rate: 0.8, handClearance: 0.06, maxLength: 1.2,"
        "  axleRadius: 0.03, duration, samples: 5};"
        "const g = {time: timeScale, speed: 1, aNd: 0.025, sDen: 2,"
        "  epsT: 1e-10, tensionScale: 1};"
        "const b = mod.exports._integrateBranch(cfg, g, 0, [0.25, 0, 0.8, 25], -1);"
        "console.log(JSON.stringify("
        "  {reason: b.reason, end: b.end, last: b.times.at(-1), duration}));"
    )
    result = _node_eval(script)
    assert result["reason"] == "hand_clearance"
    assert result["end"] == result["duration"] == result["last"]


@pytest.mark.parametrize("event_kind", ["turnaround", "hand_clearance"])
def test_python_near_horizon_snap_rebuilds_interior_grid(
    monkeypatch: pytest.MonkeyPatch, event_kind: str
) -> None:
    """Snapping a near-horizon turnaround/clearance pins the full physical grid."""
    horizon, time_scale = 1.0, 49.0
    end_nd = horizon / time_scale
    assert (
        end_nd * time_scale < horizon and (end_nd * time_scale) / time_scale >= end_nd
    )
    params = _params(horizon=horizon, samples=9)
    u0 = np.array([0.25 / 1.2, 0.0, 0.8 * time_scale, 25.0 * 0.03], dtype=float)
    empty = np.array([])
    inward = event_kind == "hand_clearance"
    t_events = [empty if inward else np.array([end_nd]), empty]
    if inward:
        monkeypatch.setattr(model, "inbound_clearance", lambda *_args: (horizon, None))
    monkeypatch.setattr(
        model,
        "solve_ivp",
        _fake_ivp(
            end_nd, t_events, lambda t: np.repeat(u0[:, None], np.size(t), axis=1)
        ),
    )
    times, _states, reason, slt = model._integrate_branch(
        params, (0.0, _ST0, 1 if inward else -1), (1.0, time_scale, 1e-10)
    )
    assert reason == event_kind and slt is None
    np.testing.assert_array_equal(
        times, _axle_events._time_grid(0.0, horizon, params.samples_per_segment)
    )


@pytest.mark.parametrize("bad_samples", [10**400, 10**12, _axle_events.MAX_SAMPLES + 1])
def test_branch_clock_rejects_huge_samples_with_typed_error(bad_samples: int) -> None:
    """P1-2: huge sample counts fail closed with YoyoLabError, never OOM/Overflow."""
    with pytest.raises(YoyoLabError):
        _axle_events.branch_clock((0.0, 1.0), 1.0, bad_samples, None)
    with pytest.raises(YoyoLabError):
        _params(samples=bad_samples)


@pytest.mark.parametrize(
    "bad_interval", [(0.0,), (0.0, 1.0, 2.0), None, "01", b"01", 42]
)
def test_branch_clock_rejects_malformed_interval_with_typed_error(
    bad_interval: object,
) -> None:
    """P1-2: wrong arity or non-sequence interval must raise YoyoLabError."""
    with pytest.raises(YoyoLabError):
        _axle_events.branch_clock(bad_interval, 1.0, 5, None)  # type: ignore[arg-type]


def test_require_numbers_canonicalizes_negative_zero() -> None:
    """P1-3: _require_numbers must canonicalize -0.0 to +0.0."""
    numbers = _axle_events._require_numbers("clock", -0.0, 1.0)
    assert math.copysign(1.0, numbers[0]) == 1.0


def test_branch_clock_canonicalizes_negative_zero_portably(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-3: branch_clock must emit +0.0 even if np.maximum preserves -0.0."""
    real_maximum = np.maximum

    def preserve_neg_zero(a: Any, b: Any, *args: Any, **kwargs: Any) -> Any:
        out = real_maximum(a, b, *args, **kwargs)
        return np.where(np.asarray(a) == 0.0, -0.0, out)

    monkeypatch.setattr(_axle_events.np, "maximum", preserve_neg_zero)
    phys, nd = _axle_events.branch_clock((-0.0, 0.0), 1.0, 5, -0.0)
    assert all(math.copysign(1.0, float(v)) == 1.0 for v in phys)
    assert all(math.copysign(1.0, float(v)) == 1.0 for v in nd)


@pytest.mark.parametrize("bad_t", [math.nan, math.inf, -math.inf])
def test_slack_probe_rejects_nonfinite_solver_time(
    monkeypatch: pytest.MonkeyPatch, bad_t: float
) -> None:
    """P1-4: slack dense-output probe must reject NaN/Inf instead of clamping."""
    monkeypatch.setattr(_axle_events, "resolve_event", lambda _times: "slack")
    monkeypatch.setattr(
        model,
        "detect_slack_onset",
        lambda _t0, _t1, tension_fn, _eps, _tol: (tension_fn(bad_t), 0.0)[1],
    )
    with pytest.raises(YoyoLabError):
        model._integrate_branch(_params(), (0.0, _ST0, -1), (1.0, 1.0, 1e-10))


def test_horizon_snap_division_ignores_numpy_underflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-4: near-horizon snap check must not raise under np.errstate(under='raise')."""
    big_scale = 1.7
    end_nd = 1e-310 / big_scale
    u0 = np.array([0.25 / 1.2, 0.0, 0.8 * big_scale, 25.0 * 0.03], dtype=float)
    monkeypatch.setattr(
        model,
        "solve_ivp",
        _fake_ivp(
            end_nd,
            [np.array([end_nd]), np.array([])],
            lambda t: np.repeat(u0[:, None], np.size(t), axis=1),
        ),
    )
    with np.errstate(under="raise"):
        times, _states, reason, _slt = model._integrate_branch(
            _params(horizon=1.0), (0.0, _ST0, -1), (1.0, big_scale, 1e-10)
        )
    assert reason == "turnaround" and np.isfinite(times).all()


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_integrate_branch_rejects_nonfinite_dense_output(
    monkeypatch: pytest.MonkeyPatch, bad_val: float
) -> None:
    """P1-4: non-finite dense-output samples from sol.sol(t_nd) raise YoyoLabError."""

    def bad_dense(t: np.ndarray) -> np.ndarray:
        out = np.ones((4, np.size(t)), dtype=float)
        out[0, -1] = bad_val
        return out

    monkeypatch.setattr(
        model,
        "solve_ivp",
        _fake_ivp(0.01, [np.array([]), np.array([])], bad_dense),
    )
    with pytest.raises(YoyoLabError, match="nonfinite"):
        model._integrate_branch(_params(), (0.0, _ST0, -1), (1.0, 1.0, 1e-10))


@pytest.mark.parametrize(
    ("horizon", "v_sc", "t_sc", "row"),
    [
        (1e-305, 1.0, 1e-310, (0.5, 0.0, 1.0, 1.0)),  # ue[:, 2] / t_sc overflows
        (0.01, 1e100, 1.0, (0.5, 0.0, 1.0, 1e210)),  # ue[:, 3] * v_sc / a overflows
        (0.01, 1.0, 1.0, (1.6e308, 0.0, 1.0, 1.0)),  # ue[:, 0] * lm overflows
    ],
)
def test_integrate_branch_rejects_dimensional_scaling_overflow(
    monkeypatch: pytest.MonkeyPatch,
    horizon: float,
    v_sc: float,
    t_sc: float,
    row: tuple[float, float, float, float],
) -> None:
    """P1-1: finite ue overflowing during SI scaling raises YoyoLabError."""
    end_nd = horizon / t_sc
    col = np.array(row, dtype=float)[:, None]
    monkeypatch.setattr(
        model,
        "solve_ivp",
        _fake_ivp(
            end_nd,
            [np.array([]), np.array([])],
            lambda t: np.repeat(col, np.size(t), axis=1),
        ),
    )
    with np.errstate(over="raise"), pytest.raises(YoyoLabError, match="dimensional"):
        model._integrate_branch(
            _params(horizon=horizon), (0.0, _ST0, -1), (v_sc, t_sc, 1e-10)
        )


@pytest.mark.parametrize(
    "case",
    [
        "{maxLength: 1.2, axleRadius: 0.03, time: 1e-310, speed: 1, nd: [0.5,0,1,1]}",
        "{maxLength: 1.2, axleRadius: 0.03, time: 1, speed: 1e308, nd: [0.5,0,1,1]}",
        "{maxLength: 1e308, axleRadius: 0.03, time: 1, speed: 1, nd: [10,0,1,1]}",
    ],
)
def test_js_to_dimensional_rejects_scaling_overflow(case: str) -> None:
    """P1-1: JS toDimensional rejects non-finite coordinates after SI scaling."""
    script = (
        "const fs = require('fs');"
        "const src = fs.readFileSync(process.argv[1], 'utf8').replace("
        "  'return {\\n    simulateAxle: simulateAxle,',"
        "  'return {\\n    _toDim: toDimensional,\\n    simulateAxle: simulateAxle,'"
        ");"
        "const mod = {exports: {}};"
        "new Function('module', 'exports', src)(mod, mod.exports);"
        "const c = new Function('return (' + process.argv[2] + ')')();"
        "try {"
        "  mod.exports._toDim({maxLength: c.maxLength, axleRadius: c.axleRadius},"
        "    {time: c.time, speed: c.speed}, c.nd);"
        "  process.stdout.write(JSON.stringify({ok: true}));"
        "} catch (e) {"
        "  process.stdout.write(JSON.stringify({ok: false, name: e.name}));"
        "}"
    )
    result = _node_eval(script, case)
    assert result["ok"] is False and result["name"] == "RangeError"


def test_branch_stop_unconfirmed_slack_clamps_to_horizon() -> None:
    """P1-2: reason='slack' with slack_s=None must clamp to horizon, never overshoot."""
    horizon_s, t_sc = 1.0, 3.0
    horizon_nd = horizon_s / t_sc
    end_nd = float(np.nextafter(horizon_nd, math.inf))
    stop = model._branch_stop(
        "slack", (0.0, horizon_s), (end_nd, horizon_nd, t_sc), None
    )
    assert stop is not None and stop <= horizon_s
    times, _ = _axle_events.branch_clock((0.0, end_nd), t_sc, 5, stop)
    assert float(times[-1]) <= horizon_s


def test_bounded_dense_state_rejects_inverted_bracket() -> None:
    """DbC: _bounded_dense_state rejects lower > upper."""
    with pytest.raises(YoyoLabError):
        model._bounded_dense_state(lambda t: np.array([t]), 2.0, 1.0)

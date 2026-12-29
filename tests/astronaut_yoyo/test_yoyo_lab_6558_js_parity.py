"""Python/JS parity fixtures for the axle-winding Astronaut Yoyo (Tools#6558).

Allow 1e-7 in units of L/V for time, L for length, V for velocity and V/a for spin.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from src.astronaut_yoyo import yoyo_lab_model as model
from src.astronaut_yoyo.yoyo_lab_model import AxleYoyoParams

Scales = tuple[float, float, float, float, float]
WEB = Path(__file__).resolve().parents[2] / "src" / "astronaut_yoyo" / "web"
NODE = shutil.which("node")
PARITY, CONS_TOL, JUMP_RATIO = 1e-7, 1e-9, 1e-12
_BASE = AxleYoyoParams(
    0.25, 1.20, 0.03, 2.0e-4, 80.0, 0.25, 25.0, 0.8, 0.0, None, (0.05, -0.02), 20.0
)
_MU = 80.0 * 0.25 / (80.0 + 0.25)
_ZH = -(_MU * 0.03**2 + 2.0e-4) * 30.0 / (_MU * 0.25**2)


def _c(w: float = 25.0, td: float = 0.8, **kw: Any) -> AxleYoyoParams:
    return replace(_BASE, initial_spin_radps=w, initial_angular_rate_radps=td, **kw)


CASES: dict[str, AxleYoyoParams] = {
    "base": _BASE,
    "payout_pos": _c(20.0, 0.0, wrap_side=-1),
    "payout_neg": _c(-20.0, 0.0, wrap_side=1),
    "rewind_a": _c(25.0, 0.3, initial_length_m=0.12),
    "rewind_b": _c(-25.0, -0.3, initial_length_m=0.12),
    "lmin_rewind_loaded": _c(25.0, 0.8, initial_length_m=0.06, wrap_side=1),
    "lmin_rewind_zero_td": _c(25.0, 0.0, initial_length_m=0.06, wrap_side=1),
    "horizon_pre": _c(max_duration_s=0.5),
    "horizon_post": _c(max_duration_s=1.55),
    "zero_h": _c(30.0, _ZH),
    "rest": _c(0.0, 0.0, max_duration_s=2.0),
}
for sign in (-1, 1):
    for length, limit, radius, spin, rate in (
        (0.25, 0.4, 0.01, 10.0, -0.5),
        (0.25, 0.4, 0.01, 25.0, -1.0),
        (0.68, 0.76, 0.02, 8.0, -0.06),
    ):
        CASES[f"rewind_dense_{sign}_{spin}"] = _c(
            sign * spin,
            sign * rate,
            initial_length_m=length,
            max_length_m=limit,
            axle_radius_m=radius,
            axle_inertia_kgm2=0.001,
            drift_mps=(0.05, 0.0),
        )
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _scales(p: AxleYoyoParams) -> Scales | None:
    """Return (L, L/V, V, V/a, mu) from initial energy, or None at exact rest."""
    mt = p.mass_hand_kg + p.mass_axle_kg
    mu = p.mass_hand_kg * p.mass_axle_kg / mt
    sp = (p.axle_radius_m * p.initial_spin_radps) ** 2
    ob = (p.initial_length_m * p.initial_angular_rate_radps) ** 2
    e0 = 0.5 * (mu * (sp + ob) + p.axle_inertia_kgm2 * p.initial_spin_radps**2)
    if e0 == 0.0:
        return None
    v = math.sqrt(2.0 * e0 / mt)
    return p.max_length_m, p.max_length_m / v, v, v / p.axle_radius_m, mu


def _run_node(script: str, timeout: int = 300) -> Any:
    if NODE is None:
        pytest.skip("node is not installed")
    args = [NODE, "-e", script]
    run = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.fixture(scope="module")
def js_payload() -> dict[str, Any]:
    pairs = [[name, asdict(p)] for name, p in CASES.items()]
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"console.log(JSON.stringify({{axle:L.TOLERANCES,runs:{json.dumps(pairs)}"
        ".map(x=>[x[0],L.simulateAxle(x[1])])}))"
    )
    payload: dict[str, Any] = _run_node(script)
    return payload


def _assert_states(sc: Scales, py: Any, js: dict) -> None:
    lm, t_sc, v_sc, w_sc, mu = sc
    fin = (
        js["time_s"][-1],
        js["length_m"][-1],
        js["angle_rad"][-1],
        js["angular_rate_radps"][-1],
        js["spin_radps"][-1],
        js["wrap_side"][-1],
        js["tension_n"][-1],
    )
    # Relative parity: scale by the characteristic scale or the Python
    # magnitude, whichever is larger (final rates/tension can far exceed
    # the initial-energy scales, e.g. the zero angular-momentum case).
    checks = [
        (py.time_s[-1], fin[0], t_sc),
        (py.length_m[-1], fin[1], lm),
        (py.angle_rad[-1], fin[2], max(1.0, abs(py.angle_rad[-1]))),
        (
            py.angular_rate_radps[-1],
            fin[3],
            max(v_sc / lm, abs(py.angular_rate_radps[-1])),
        ),
        (py.spin_radps[-1], fin[4], w_sc),
        (py.tension_n[-1], fin[6], max(mu * v_sc**2 / lm, abs(py.tension_n[-1]))),
    ]
    assert all(abs(a - b) <= PARITY * s for a, b, s in checks)
    assert int(py.wrap_side[-1]) == int(fin[5])


def _assert_turnaround(sc: Scales, py: Any, js: Any) -> None:
    lm, t_sc, v_sc, w_sc, _ = sc
    assert (py is None) == (js is None)
    if py is None or js is None:
        return
    pairs = [
        (py.time_s, js["time_s"], t_sc),
        (py.radial_vel_mps[0], js["radial_vel_mps"][0], v_sc),
        (py.radial_vel_mps[1], js["radial_vel_mps"][1], v_sc),
        (py.tangential_vel_mps[0], js["tangential_vel_mps"][0], v_sc),
        (py.tangential_vel_mps[1], js["tangential_vel_mps"][1], v_sc),
        (py.spins_radps[1], js["spins_radps"][1], w_sc),
        (py.angles_rad[0], js["angles_rad"][0], 1.0),
        (py.angles_rad[1], js["angles_rad"][1], 1.0),
    ]
    assert all(abs(a - b) <= PARITY * s for a, b, s in pairs)
    assert py.wrap_sides == tuple(js["wrap_sides"])
    assert max(py.jump_disp_m) <= JUMP_RATIO * lm
    assert max(js["jump_disp_m"]) <= JUMP_RATIO * lm


@pytest.mark.parametrize("name", list(CASES))
def test_js_axle_core_matches_python_reference(name: str, js_payload: dict) -> None:
    """Event times, pre/post-event states, flags and conservation agree."""
    p = CASES[name]
    py = model.simulate_axle_yoyo(p)
    js = dict(js_payload["runs"])[name]
    ax = js_payload["axle"]
    tol_keys = ("rtol", "atol", "linear", "jump")
    assert [ax[k] for k in tol_keys] == [1e-12, 1e-14, CONS_TOL, 1e-12]
    assert js["termination_reason"] == py.termination_reason
    assert js["tether_slack"] is py.tether_slack
    assert js["spin_crossed_zero"] is bool(py.spin_crossed_zero)
    hc, sl = py.hand_clearance_time_s, py.slack_time_s
    assert (hc is None) == (js["hand_clearance_time_s"] is None)
    assert (sl is None) == (js["slack_time_s"] is None)
    sc = _scales(p)
    if sc is None:
        assert hc is None and js["turnaround"] is None
        assert py.length_m[-1] == pytest.approx(js["length_m"][-1])
        return
    if hc is not None:
        assert abs(hc - js["hand_clearance_time_s"]) <= PARITY * sc[1]
    if sl is not None:
        assert abs(sl - js["slack_time_s"]) <= PARITY * sc[1]
    _assert_turnaround(sc, py.turnaround, js["turnaround"])
    _assert_states(sc, py, js)
    for k in ("linear_momentum_error", "angular_momentum_error", "energy_error"):
        assert getattr(py.conservation, k) <= CONS_TOL
        assert js["conservation"][k] <= CONS_TOL
    assert py.conservation.within_tolerances and js["conservation"]["within_tolerances"]
    if name.startswith("payout"):
        t_exp = (p.max_length_m - p.initial_length_m) / (
            p.axle_radius_m * abs(p.initial_spin_radps)
        )
        s0 = -1 if p.initial_spin_radps >= 0 else 1
        assert js["termination_reason"] == "hand_clearance"
        assert js["turnaround"]["time_s"] == pytest.approx(t_exp, rel=PARITY)
        assert js["turnaround"]["wrap_sides"] == [s0, -s0]
    if name.startswith("rewind"):
        assert js["termination_reason"] == "hand_clearance"
        assert not js["spin_crossed_zero"] and not js["tether_slack"]
        assert js["length_m"][-1] == pytest.approx(2.0 * p.axle_radius_m, rel=PARITY)
    if name.startswith("lmin_rewind"):
        assert js["termination_reason"] == "hand_clearance"
        assert js["hand_clearance_time_s"] == pytest.approx(0.0, abs=PARITY * sc[1])
    if name.startswith("horizon"):
        assert js["termination_reason"] == "horizon"
        assert js["time_s"][-1] == pytest.approx(p.max_duration_s, rel=PARITY)
    if name == "zero_h":
        assert abs(py.angular_momentum_com_nms[0]) <= 1e-14


def test_js_axle_core_fails_closed_preconditions() -> None:
    """Bad types/NaN/inf/range/wrap/drift/samples raise, never silently run."""
    keys = (
        "initial_length_m axle_radius_m max_length_m initial_length_m mass_hand_kg "
        "initial_spin_radps wrap_side drift_mps samples_per_segment max_duration_s"
    ).split()
    vals: tuple[Any, ...] = (math.nan, 0.0, 0.05, 0.05, -80.0, True, 2, [0.0], 1)
    bad = [{k: v} for k, v in zip(keys, (*vals, math.inf), strict=True)]
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"const base={json.dumps(asdict(_BASE))},bad={json.dumps(bad)};"
        "console.log(JSON.stringify(bad.map(c=>{try{"
        "L.simulateAxle(Object.assign({},base,c));return false;"
        "}catch(e){return e instanceof RangeError;}})));"
    )
    assert _run_node(script, timeout=120) == [True] * len(bad)


# Exactly representable units: V = 1 m/s and L/V = 1 s. With zero angular
# rate the tension is zero, so the initial length changes at exactly ±1 m/s.
_RADIUS = 2.0**-5
_GAP = 2.0**-41


def _unit_launch(sign: int) -> AxleYoyoParams:
    return AxleYoyoParams(
        initial_length_m=1.0,
        max_length_m=1.0,
        axle_radius_m=_RADIUS,
        axle_inertia_kgm2=1.5 * _RADIUS**2,
        mass_hand_kg=1.0,
        mass_axle_kg=1.0,
        initial_spin_radps=sign / _RADIUS,
    )


def _browser_run(params: AxleYoyoParams) -> dict[str, Any]:
    script = (
        f"const lab=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"const run=lab.simulateAxle({json.dumps(asdict(params))});"
        "console.log(JSON.stringify(run))"
    )
    js: dict[str, Any] = _run_node(script)
    assert js["conservation"]["within_tolerances"]
    return js


def _boundary_event(params: AxleYoyoParams, engine: str) -> float | None:
    """Return the first event time, or None if the horizon wins."""
    if engine == "DOP853":
        run = model.simulate_axle_yoyo(params)
        assert run.conservation.within_tolerances
        return run.turnaround.time_s if run.turnaround else run.hand_clearance_time_s
    js = _browser_run(params)
    if js["turnaround"]:
        return float(js["turnaround"]["time_s"])
    clearance = js["hand_clearance_time_s"]
    return None if clearance is None else float(clearance)


@pytest.mark.parametrize("engine", ["DOP853", "javascript"])
@pytest.mark.parametrize("spin_sign", [-1, 1])
@pytest.mark.parametrize("outbound", [True, False])
@pytest.mark.parametrize("duration", [_GAP / 2, 0.03125])
def test_finite_travel_inside_event_boundaries(
    engine: str, spin_sign: int, outbound: bool, duration: float
) -> None:
    """A small positive gap is neither an initial event nor a zero-time jump."""
    params = replace(
        _unit_launch(spin_sign),
        initial_length_m=1.0 - _GAP if outbound else 2 * _RADIUS + _GAP,
        wrap_side=-spin_sign if outbound else spin_sign,
        max_duration_s=duration,
    )
    event = _boundary_event(params, engine)
    if duration < _GAP:
        assert event is None
    else:
        assert event is not None
        speed = _RADIUS * abs(params.initial_spin_radps)
        assert abs(event * speed - _GAP) <= 4 * math.ulp(params.max_length_m)


@pytest.mark.parametrize("engine", ["DOP853", "javascript"])
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("rate", [0.0, 2.0**-60, -(2.0**-60)])
def test_central_jump_keeps_the_tangent_rate(
    engine: str, sign: int, rate: float
) -> None:
    """A central impulse preserves L² theta' + a² omega and copies axle spin."""
    # L = V = 1 makes the rate conversion exact. Exercise both an integrated
    # neutral payout and a loaded start at the attachment, with no snap to zero.
    params = replace(
        _unit_launch(sign),
        initial_length_m=0.5 if rate == 0 else 1.0,
        initial_angular_rate_radps=sign * rate,
        initial_angle_rad=sign * 0.75,
    )
    if engine == "DOP853":
        run = model.simulate_axle_yoyo(params)
        assert run.conservation.within_tolerances
        assert run.termination_reason == "hand_clearance"
        rates, tensions = run.angular_rate_radps.tolist(), run.tension_n.tolist()
    else:
        js = _browser_run(params)
        assert js["termination_reason"] == "hand_clearance"
        rates, tensions = js["angular_rate_radps"], js["tension_n"]
    if rate == 0:
        assert all(value == 0 for value in rates)
        assert all(value == 0 for value in tensions)
    else:
        assert rates[0] == rates[1] == sign * rate
        assert tensions[0] == tensions[1] > 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_loaded_slider_launch_cannot_reach_clearance(sign: int) -> None:
    """A central attachment cannot remove angular momentum to force a return."""
    params = _c(
        sign * 1.0,
        sign * 0.5,
        initial_length_m=0.5,
        drift_mps=(0.05, 0.0),
    )
    # With A = I + mu*a², Cauchy-Schwarz requires H² <= 2 E (A + mu*l²).
    # The initial angular momentum exceeds the bound at hand clearance.
    radius = params.axle_radius_m
    inertia = params.axle_inertia_kgm2 + _MU * radius**2
    orbital = _MU * params.initial_length_m**2
    spin = params.initial_spin_radps
    rate = params.initial_angular_rate_radps
    momentum = inertia * spin + orbital * rate
    twice_energy = inertia * spin**2 + orbital * rate**2
    assert momentum**2 > twice_energy * (inertia + _MU * (2 * radius) ** 2)

    py = model.simulate_axle_yoyo(params)
    js = _browser_run(params)
    assert py.conservation.within_tolerances
    assert py.turnaround is not None and js["turnaround"] is not None
    assert py.hand_clearance_time_s is None and js["hand_clearance_time_s"] is None
    assert py.termination_reason == js["termination_reason"] != "hand_clearance"


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(
    "rate", [math.nextafter(1.0, 0.0), 1.0, math.nextafter(1.0, 2.0)]
)
@pytest.mark.parametrize("duration", [2.0**-40, 20.0])
def test_launch_direction_at_clearance(
    sign: int, side: int, rate: float, duration: float
) -> None:
    """Compare the supplied SI rates before independent scale conversions."""
    params = _c(
        sign * 1.0,
        sign * rate,
        initial_length_m=0.1,
        axle_radius_m=0.05,
        axle_inertia_kgm2=0.001,
        wrap_side=side,
        drift_mps=(0.05, 0.0),
        max_duration_s=duration,
    )
    # At equal nonzero rates l' vanishes but l'' = a²(T/I + rate²/l) > 0.
    inbound = side * sign * (1.0 - rate) > 0.0
    reason = "hand_clearance" if inbound else "horizon"
    clearance = 0.0 if inbound else None
    py = model.simulate_axle_yoyo(params)
    js = _browser_run(params)
    assert py.termination_reason == js["termination_reason"] == reason
    assert py.hand_clearance_time_s == js["hand_clearance_time_s"] == clearance
    assert py.conservation.within_tolerances
    scales = _scales(params)
    assert scales is not None
    _assert_states(scales, py, js)
    _assert_turnaround(scales, py.turnaround, js["turnaround"])
    if not inbound and duration == 20.0:
        assert py.turnaround is not None
        assert py.length_m[-1] > params.initial_length_m
        assert js["length_m"][-1] > params.initial_length_m


@pytest.mark.parametrize("sign", [-1, 1])
def test_clearance_is_active_again_after_turnaround(sign: int) -> None:
    """A neutral launch at 2a travels twice the payout distance at unit speed."""
    params = replace(
        _unit_launch(sign), initial_length_m=2 * _RADIUS, max_duration_s=3.0
    )
    py = model.simulate_axle_yoyo(params)
    js = _browser_run(params)
    expected = 2 * (params.max_length_m - params.initial_length_m)
    assert py.termination_reason == js["termination_reason"] == "hand_clearance"
    assert py.conservation.within_tolerances
    for time in (py.hand_clearance_time_s, js["hand_clearance_time_s"]):
        assert time is not None
        assert abs(time - expected) <= 1e-12

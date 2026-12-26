"""Python/JS parity fixtures for the axle-winding Astronaut Yoyo (Tools#6558).

Panel th_2db7a57432f0 requires the offline browser core in
``src/astronaut_yoyo/web/yoyo_lab.js`` to mirror the Python reference: adaptive
Dormand-Prince 5(4) with cubic Hermite dense output, the same directional
event rules, and event times and pre-/post-event states agreeing within 1e-7
after scaling time, length, velocity and spin by ``L/V``, ``L``, ``V``, ``V/a``.
Fixtures below: both spin signs, exact ``T == 0`` payout to the closed-form
turnaround time, loaded ``T > 0`` rewind to ``l_min = 2a``.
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

WEB = Path(__file__).resolve().parents[2] / "src" / "astronaut_yoyo" / "web"
NODE = shutil.which("node")
PARITY = 1e-7  # spec 4: scaled event-time / event-state agreement bound
CONS_TOL = 1e-9  # spec 4: conservation residuals
JUMP_RATIO = 1e-12  # spec 4: turnaround jump displacement over L

_BASE = AxleYoyoParams(
    0.25, 1.20, 0.03, 2.0e-4, 80.0, 0.25, 25.0, 0.8, 0.0, None, (0.05, -0.02), 20.0
)
CASES: dict[str, AxleYoyoParams] = {
    "base": _BASE,
    "payout_pos": replace(
        _BASE, initial_spin_radps=20.0, initial_angular_rate_radps=0.0, wrap_side=-1
    ),
    "payout_neg": replace(
        _BASE, initial_spin_radps=-20.0, initial_angular_rate_radps=0.0, wrap_side=1
    ),
    "rewind_a": replace(
        _BASE,
        initial_spin_radps=25.0,
        initial_angular_rate_radps=0.3,
        initial_length_m=0.12,
    ),
    "rewind_b": replace(
        _BASE,
        initial_spin_radps=-25.0,
        initial_angular_rate_radps=-0.3,
        initial_length_m=0.12,
    ),
    "rest": replace(
        _BASE,
        initial_spin_radps=0.0,
        initial_angular_rate_radps=0.0,
        max_duration_s=2.0,
    ),
}
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _scales(p: AxleYoyoParams) -> tuple[float, float, float, float] | None:
    """(L, L/V, V, V/a) scales from the initial energy; None at exact rest."""
    mt = p.mass_hand_kg + p.mass_axle_kg
    mu = p.mass_hand_kg * p.mass_axle_kg / mt
    spin = (p.axle_radius_m * p.initial_spin_radps) ** 2
    orbit = (p.initial_length_m * p.initial_angular_rate_radps) ** 2
    e0 = 0.5 * (mu * (spin + orbit) + p.axle_inertia_kgm2 * p.initial_spin_radps**2)
    if e0 == 0.0:
        return None
    v = math.sqrt(2.0 * e0 / mt)
    return p.max_length_m, p.max_length_m / v, v, v / p.axle_radius_m


def _run_node(script: str, timeout: int = 300) -> Any:
    node = NODE
    if node is None:
        pytest.skip("node is not installed")
    run = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, timeout=timeout
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.fixture(scope="module")
def js_payload() -> dict[str, Any]:
    pairs = [[name, asdict(p)] for name, p in CASES.items()]
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"console.log(JSON.stringify({{axle:L.AXLE,runs:{json.dumps(pairs)}"
        ".map(x=>[x[0],L.simulateAxleYoyo(x[1])])}))"
    )
    payload: dict[str, Any] = _run_node(script)
    return payload


def _assert_states(sc: tuple[float, float, float, float], py: Any, js: dict) -> None:
    lm, _t_sc, v_sc, w_sc = sc
    fin = js["path"][-1]  # [t, l, th, td, w, wrap, T]
    assert abs(py.length_m[-1] - fin[1]) <= PARITY * lm
    assert abs(py.angle_rad[-1] - fin[2]) <= PARITY
    assert abs(py.angular_rate_radps[-1] - fin[3]) <= PARITY * v_sc / lm
    assert abs(py.spin_radps[-1] - fin[4]) <= PARITY * w_sc
    assert int(py.wrap_side[-1]) == int(fin[5])
    assert abs(py.tension_n[-1] - fin[6]) <= PARITY * v_sc**2 / lm


def _assert_turnaround(sc: tuple[float, float, float, float], py: Any, js: Any) -> None:
    lm, t_sc, v_sc, w_sc = sc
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
    ]
    assert all(abs(a - b) <= PARITY * s for a, b, s in pairs)
    assert py.wrap_sides == tuple(js["wrap_sides"])
    assert abs(py.angles_rad[0] - js["angles_rad"][0]) <= PARITY
    assert abs(py.angles_rad[1] - js["angles_rad"][1]) <= PARITY
    assert max(py.jump_disp_m) <= JUMP_RATIO * lm
    assert max(js["jump_disp_m"]) <= JUMP_RATIO * lm


@pytest.mark.parametrize("name", list(CASES))
def test_js_axle_core_matches_python_reference(name: str, js_payload: dict) -> None:
    """Event times, pre/post-event states, flags and conservation agree."""
    p = CASES[name]
    py = model.simulate_axle_yoyo(p)
    js = dict(js_payload["runs"])[name]
    ax = js_payload["axle"]
    assert (ax["RTOL"], ax["ATOL"], ax["CONS_TOL"], ax["CLEAR_RADII"]) == (
        1e-10,
        1e-12,
        CONS_TOL,
        2,
    )  # pinned panel tolerances, both engines
    assert js["termination_reason"] == py.termination_reason
    assert js["tether_slack"] is py.tether_slack
    assert js["spin_crossed_zero"] is bool(py.spin_crossed_zero)
    hc, sl = py.hand_clearance_time_s, py.slack_time_s
    assert (hc is None) == (js["hand_clearance_time_s"] is None)
    assert (sl is None) == (js["slack_time_s"] is None)
    sc = _scales(p)
    if sc is None:
        assert hc is None and js["turnaround"] is None
        assert py.length_m[-1] == pytest.approx(js["path"][-1][1])
        return
    if hc is not None:
        assert abs(hc - js["hand_clearance_time_s"]) <= PARITY * sc[1]
    if sl is not None:
        assert abs(sl - js["slack_time_s"]) <= PARITY * sc[1]
    _assert_turnaround(sc, py.turnaround, js["turnaround"])
    _assert_states(sc, py, js)
    for err, key in (
        (py.conservation.linear_momentum_error, "linear_momentum_error"),
        (py.conservation.angular_momentum_error, "angular_momentum_error"),
        (py.conservation.energy_error, "energy_error"),
    ):
        assert err <= CONS_TOL and js["conservation"][key] <= CONS_TOL
    assert py.conservation.within_tolerances
    assert js["conservation"]["within_tolerances"]
    if name.startswith("payout"):
        # Exact T==0 payout reaches L_max at (L-l0)/(a|w0|), then rewinds.
        t_exp = (p.max_length_m - p.initial_length_m) / (
            p.axle_radius_m * abs(p.initial_spin_radps)
        )
        assert js["termination_reason"] == "hand_clearance"
        assert js["turnaround"]["time_s"] == pytest.approx(t_exp, rel=PARITY)
        s0 = -1 if p.initial_spin_radps >= 0 else 1
        assert js["turnaround"]["wrap_sides"] == [s0, -s0]
    if name.startswith("rewind"):
        # Loaded T>0 launches rewind to l_min = 2a before spin crosses zero.
        assert js["termination_reason"] == "hand_clearance"
        assert not js["spin_crossed_zero"] and not js["tether_slack"]
        assert js["path"][-1][1] == pytest.approx(2.0 * p.axle_radius_m, rel=PARITY)


def test_js_axle_core_fails_closed_preconditions() -> None:
    """Bad types/NaN/inf/range/wrap/drift/samples raise, never silently run."""
    bad = [
        {"initial_length_m": float("nan")},
        {"axle_radius_m": 0.0},
        {"max_length_m": 0.05},
        {"initial_length_m": 0.05},
        {"mass_hand_kg": -80.0},
        {"initial_spin_radps": True},
        {"wrap_side": 2},
        {"drift_mps": [0.0]},
        {"samples_per_segment": 1},
        {"max_duration_s": float("inf")},
    ]
    script = (
        "const L=require(" + json.dumps(str(WEB / "yoyo_lab.js")) + ");"
        "const base=" + json.dumps(asdict(_BASE)) + ";"
        "const bad=" + json.dumps(bad) + ";"
        "console.log(JSON.stringify(bad.map((c) => {"
        "try { L.simulateAxleYoyo(Object.assign({}, base, c)); return false; }"
        "catch (e) { return e instanceof RangeError; }"
        "})));"
    )
    assert _run_node(script, timeout=120) == [True] * len(bad)

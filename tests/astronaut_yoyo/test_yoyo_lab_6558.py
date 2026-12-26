"""Tests for the Astronaut Yoyo Lab axle-winding model (Tools#6558).

An astronaut (``m = q M``) and a station (``M``) drift in zero g, joined by a
string wound on an axle of radius ``a`` and inertia ``I``. ``l`` is the free
string length, ``s`` the wrap side, ``omega`` the signed axle spin and
``theta`` the tangent-frame angle, with ``r = l n + s a J n``. The exact
rotating-frame no-slip law is ``dl/dt = -s a (omega - dtheta/dt)`` and the taut
branch obeys ``T = l theta'^2 / (1/mu + a^2/I)``. At ``l = L_max`` the
attachment turns the string around elastically: the wrap side flips, the axle
spin is copied and the radial relative velocity reverses. SI units, planar
x-y frame (z up, right-handed). Source explainer: the Muse zero-g
"astronaut yoyo" page cited in Tools#6406; the panel spec is th_2db7a57432f0.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from src.astronaut_yoyo.yoyo_lab_model import (
    ADVERTISED_LAUNCH_RANGE,
    STATION_MASS_KG,
    TOLERANCES,
    TurnaroundEvent,
    YoyoLabError,
    YoyoRun,
    YoyoSetup,
    simulate,
)

WEB = Path(__file__).resolve().parents[2] / "src" / "astronaut_yoyo" / "web"
BASE: dict[str, Any] = {
    "initial_length_m": 3.0,
    "max_length_m": 5.0,
    "axle_radius_m": 0.25,
    "axle_inertia_kgm2": 25.0,
    "mass_ratio": 0.1,
    "initial_spin_radps": -3.0,
    "initial_orbital_rate_radps": 0.002,
    "wrap_side": 1,
    "duration_s": 20.0,
    "samples": 401,
}
# Mirrored pure-payout fixtures with T == 0: theta' stays 0 and omega stays
# constant, so free length reaches L_max at (L_max - l0) / (a |omega|).
GRAZING: dict[str, Any] = BASE | {
    "initial_length_m": 1.0,
    "max_length_m": 5.0,
    "axle_radius_m": 0.1,
    "axle_inertia_kgm2": 2.0,
    "initial_spin_radps": -2.0,
    "initial_orbital_rate_radps": 0.0,
    "wrap_side": 1,
    "duration_s": 30.0,
    "samples": 301,
}
GRAZING_MIRROR: dict[str, Any] = GRAZING | {
    "initial_spin_radps": 2.0,
    "wrap_side": -1,
}
REWIND: dict[str, Any] = BASE | {
    "initial_length_m": 4.0,
    "max_length_m": 6.0,
    "axle_inertia_kgm2": 50.0,
    "initial_spin_radps": 4.0,
    "initial_orbital_rate_radps": 0.01,
    "wrap_side": 1,
    "duration_s": 10.0,
}
# Outside the advertised range: large orbital rate stalls the axle before 2a.
OUT_OF_RANGE_STALL: dict[str, Any] = BASE | {
    "initial_length_m": 4.0,
    "max_length_m": 6.0,
    "axle_inertia_kgm2": 2.0,
    "initial_spin_radps": 3.0,
    "initial_orbital_rate_radps": 0.5,
    "wrap_side": 1,
    "duration_s": 8.0,
}


def _run(**overrides: Any) -> YoyoRun:
    return simulate(YoyoSetup(**(BASE | overrides)))


def _reduced_mass(run: YoyoRun) -> float:
    m_a, m_s = run.mass_astronaut_kg, run.mass_station_kg
    return m_a * m_s / (m_a + m_s)


def test_matches_an_independent_integration_of_the_spec_equations() -> None:
    setup = YoyoSetup(
        **(
            BASE
            | {
                "initial_spin_radps": 3.0,
                "axle_inertia_kgm2": 50.0,
                "initial_orbital_rate_radps": 0.005,
                "duration_s": 2.0,
            }
        )
    )
    run = simulate(setup)
    assert not run.turnarounds and run.hand_contact_s is None
    assert run.spin_stall_s is None
    mu = _reduced_mass(run)
    a, inertia = setup.axle_radius_m, setup.axle_inertia_kgm2
    side = setup.wrap_side

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        _, rate, length, spin = y
        tension = length * rate**2 / (1.0 / mu + a * a / inertia)
        return [
            rate,
            side * a * (2.0 * spin - rate) * rate / length,
            -side * a * (spin - rate),
            -side * a * tension / inertia,
        ]

    y0 = [
        0.0,
        setup.initial_orbital_rate_radps,
        setup.initial_length_m,
        setup.initial_spin_radps,
    ]
    oracle = solve_ivp(
        rhs,
        (0.0, run.time_s[-1]),
        y0,
        "DOP853",
        t_eval=run.time_s,
        rtol=1e-12,
        atol=1e-14,
    ).y.T
    expected = np.stack(
        [run.theta_rad, run.orbital_rate_radps, run.length_m, run.spin_radps], axis=1
    )
    assert np.allclose(expected, oracle, rtol=1e-8, atol=1e-10)


def test_relative_geometry_satisfies_the_tangency_constraint() -> None:
    run = _run()
    relative = run.pos_astronaut - run.pos_station
    radius = run.setup.axle_radius_m
    assert np.allclose(
        np.sum(relative * relative, axis=1),
        run.length_m**2 + radius**2,
        rtol=1e-12,
        atol=0.0,
    )


def test_tension_matches_the_minimal_coordinate_closed_form() -> None:
    run = _run()
    mu = _reduced_mass(run)
    a, inertia = run.setup.axle_radius_m, run.setup.axle_inertia_kgm2
    expected = run.length_m * run.orbital_rate_radps**2 / (1.0 / mu + a * a / inertia)
    assert np.allclose(run.tension_n, expected, rtol=1e-12, atol=0.0)


def test_linear_momentum_is_conserved_and_centre_drifts_uniformly() -> None:
    run = _run()
    m_a, m_s = run.mass_astronaut_kg, run.mass_station_kg
    total = m_a + m_s
    momentum = m_a * run.vel_astronaut + m_s * run.vel_station
    speed = float(
        np.max(np.linalg.norm(np.vstack([run.vel_astronaut, run.vel_station]), axis=1))
    )
    assert (
        np.max(np.abs(momentum - momentum[0])) <= TOLERANCES["linear"] * total * speed
    )
    assert momentum[0] / total == pytest.approx(np.asarray(run.drift_mps), rel=1e-12)


def test_angular_momentum_includes_axle_spin_and_is_conserved() -> None:
    run = _run()
    h = run.angular_momentum_nms
    scale = (run.mass_astronaut_kg + run.mass_station_kg) * run.setup.max_length_m
    scale *= float(
        np.sqrt(
            2.0
            * run.kinetic_energy_j[0]
            / (run.mass_astronaut_kg + run.mass_station_kg)
        )
    )
    assert np.max(np.abs(h - h[0])) <= TOLERANCES["angular"] * scale


def test_orbital_spin_cancellation_keeps_zero_angular_momentum() -> None:
    run0 = _run()
    mu = _reduced_mass(run0)
    a, inertia = BASE["axle_radius_m"], BASE["axle_inertia_kgm2"]
    spin = BASE["initial_spin_radps"]
    rate = -(mu * a * a + inertia) * spin / (mu * BASE["initial_length_m"] ** 2)
    run = _run(initial_orbital_rate_radps=rate)
    h = run.angular_momentum_nms
    scale = (run.mass_astronaut_kg + run.mass_station_kg) * run.setup.max_length_m
    scale *= float(
        np.sqrt(
            2.0
            * run.kinetic_energy_j[0]
            / (run.mass_astronaut_kg + run.mass_station_kg)
        )
    )
    assert abs(h[0]) <= 1e-12 * scale
    assert np.max(np.abs(h - h[0])) <= TOLERANCES["angular"] * scale


@pytest.mark.parametrize("fixture", [GRAZING, GRAZING_MIRROR])
def test_energy_is_conserved_across_the_turnaround(fixture: dict) -> None:
    run = simulate(YoyoSetup(**fixture))
    assert run.turnarounds, "each grazing payout fixture must reach L_max"
    energy = run.kinetic_energy_j
    mu = _reduced_mass(run)
    a, inertia = fixture["axle_radius_m"], fixture["axle_inertia_kgm2"]
    spin = fixture["initial_spin_radps"]
    expected0 = 0.5 * mu * (a * spin) ** 2 + 0.5 * inertia * spin**2
    assert energy[0] == pytest.approx(expected0, rel=1e-12)
    assert np.max(np.abs(energy - energy[0])) <= TOLERANCES["energy"] * energy[0]


@pytest.mark.parametrize(
    ("fixture", "before_side", "after_side"),
    [(GRAZING, 1, -1), (GRAZING_MIRROR, -1, 1)],
)
def test_mirrored_grazing_payouts_turn_around_and_mirror_each_other(
    fixture: dict, before_side: int, after_side: int
) -> None:
    run = simulate(YoyoSetup(**fixture))
    (event,) = run.turnarounds
    assert isinstance(event, TurnaroundEvent)
    expected_time = (fixture["max_length_m"] - fixture["initial_length_m"]) / (
        fixture["axle_radius_m"] * abs(fixture["initial_spin_radps"])
    )
    assert event.time_s == pytest.approx(expected_time, abs=1e-8 * expected_time)
    assert event.wrap_side_before == before_side
    assert event.wrap_side_after == after_side
    assert event.spin_radps == pytest.approx(fixture["initial_spin_radps"], rel=1e-12)
    assert event.radial_velocity_before_mps > 0.0
    assert event.radial_velocity_after_mps == pytest.approx(
        -event.radial_velocity_before_mps, rel=1e-9, abs=1e-12
    )
    assert event.relative_speed_after_mps == pytest.approx(
        event.relative_speed_before_mps, rel=1e-9
    )
    assert event.max_body_jump_m <= 1e-12 * fixture["max_length_m"]
    assert not run.tether_slack  # a grazing T == 0 zero is not slack
    assert run.spin_stall_s is None


def test_grazing_payout_pair_is_exact_mirror_symmetry() -> None:
    pos_wrap = simulate(YoyoSetup(**GRAZING))
    neg_wrap = simulate(YoyoSetup(**GRAZING_MIRROR))
    assert np.allclose(pos_wrap.length_m, neg_wrap.length_m, rtol=1e-10, atol=1e-12)
    assert np.allclose(
        pos_wrap.spin_radps, -neg_wrap.spin_radps, rtol=1e-10, atol=1e-12
    )
    assert np.array_equal(pos_wrap.wrap_side, -neg_wrap.wrap_side)
    assert pos_wrap.turnarounds[0].time_s == pytest.approx(
        neg_wrap.turnarounds[0].time_s, rel=1e-11
    )


def test_both_spin_signs_are_accepted_and_mirror_each_other() -> None:
    positive = _run(initial_spin_radps=2.0, initial_orbital_rate_radps=0.0, wrap_side=1)
    negative = _run(
        initial_spin_radps=-2.0, initial_orbital_rate_radps=0.0, wrap_side=-1
    )
    assert np.allclose(positive.length_m, negative.length_m, rtol=1e-10, atol=1e-12)
    assert np.allclose(
        positive.spin_radps, -negative.spin_radps, rtol=1e-10, atol=1e-12
    )


def test_loaded_rewind_reaches_hand_clearance_before_the_spin_crosses_zero() -> None:
    run = simulate(YoyoSetup(**REWIND))
    assert run.tension_n[0] > 0.0  # loaded, not a grazing branch
    assert run.hand_contact_s is not None
    assert run.spin_stall_s is None
    assert run.length_m[-1] == pytest.approx(2 * REWIND["axle_radius_m"], rel=1e-6)
    assert np.all(run.spin_radps > 0.0)
    assert not run.tether_slack


def test_advertised_launch_range_reaches_hand_clearance_without_spin_reversal() -> None:
    rng = ADVERTISED_LAUNCH_RANGE
    l0_vals = [rng["initial_length_m"][0], 2.5, rng["initial_length_m"][1]]
    lmax_vals = [rng["max_length_m"][0], 4.5, rng["max_length_m"][1]]
    a_vals = [rng["axle_radius_m"][0], 0.35, rng["axle_radius_m"][1]]
    i_vals = [rng["axle_inertia_kgm2"][0], 50.0, rng["axle_inertia_kgm2"][1]]
    q_vals = [rng["mass_ratio"][0], 0.1, rng["mass_ratio"][1]]
    w_vals = [-5.0, -0.5, 0.5, 5.0]
    rate0 = rng["initial_orbital_rate_radps"]
    checked = 0
    for l0, lmax, a, inertia, q, w0 in itertools.product(
        l0_vals, lmax_vals, a_vals, i_vals, q_vals, w_vals
    ):
        if lmax <= l0 or l0 <= 2.0 * a:
            continue
        checked += 1
        run = simulate(
            YoyoSetup(
                initial_length_m=l0,
                max_length_m=lmax,
                axle_radius_m=a,
                axle_inertia_kgm2=inertia,
                mass_ratio=q,
                initial_spin_radps=w0,
                initial_orbital_rate_radps=rate0,
                wrap_side=1,
                duration_s=120.0,
                samples=51,
            )
        )
        assert run.tension_n[0] > 0.0
        assert run.spin_stall_s is None
        assert np.all(run.spin_radps * w0 > 0.0)
        assert run.hand_contact_s is not None
        assert run.length_m[-1] == pytest.approx(2.0 * a, rel=1e-5)
        if w0 < 0.0:
            assert len(run.turnarounds) == 1
    assert checked >= 270


def test_out_of_range_orbital_load_stops_at_spin_stall_without_reversal() -> None:
    run = simulate(YoyoSetup(**OUT_OF_RANGE_STALL))
    assert run.spin_stall_s is not None
    assert run.hand_contact_s is None
    assert run.time_s[-1] == pytest.approx(run.spin_stall_s)
    assert run.spin_radps[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.all(run.spin_radps >= -1e-9)
    assert run.momentum_residual <= TOLERANCES["linear"]
    assert run.angular_residual <= TOLERANCES["angular"]
    assert run.energy_residual <= TOLERANCES["energy"]


def test_hand_clearance_ends_the_run_and_truncates_the_samples() -> None:
    run = simulate(YoyoSetup(**REWIND))
    assert run.hand_contact_s is not None
    assert run.time_s[-1] == pytest.approx(run.hand_contact_s)
    assert run.time_s.size == run.setup.samples


def test_stationary_branch_reports_no_motion_and_no_slack() -> None:
    run = _run(initial_spin_radps=0.0, initial_orbital_rate_radps=0.0)
    assert np.all(run.length_m == BASE["initial_length_m"])
    assert np.all(run.tension_n == 0.0)
    assert run.momentum_residual == 0.0
    assert run.angular_residual == 0.0
    assert run.energy_residual == 0.0
    assert not run.tether_slack
    assert run.spin_stall_s is None
    assert run.final_spin_radps == 0.0


def test_residuals_are_within_the_declared_tolerances() -> None:
    run = _run()
    assert run.momentum_residual <= TOLERANCES["linear"]
    assert run.angular_residual <= TOLERANCES["angular"]
    assert run.energy_residual <= TOLERANCES["energy"]
    assert run.time_s.shape == run.pos_astronaut.shape[:1]
    assert run.wrap_side.shape == run.time_s.shape


@pytest.mark.parametrize(
    "bad",
    [
        {"wrap_side": 0},
        {"wrap_side": True},
        {"wrap_side": "1"},
        {"axle_radius_m": 0.0},
        {"axle_radius_m": True},
        {"axle_inertia_kgm2": -1.0},
        {"axle_inertia_kgm2": float("nan")},
        {"max_length_m": 1.0},
        {"mass_ratio": 0.0},
        {"mass_ratio": 1.5},
        {"mass_ratio": None},
        {"initial_spin_radps": float("nan")},
        {"initial_spin_radps": True},
        {"initial_orbital_rate_radps": float("inf")},
        {"initial_orbital_rate_radps": float("-inf")},
        {"initial_orbital_rate_radps": "0.1"},
        {"samples": 1},
        {"samples": True},
        {"samples": 2.5},
        {"duration_s": 0.0},
        {"initial_length_m": 0.4},  # below the 2 a hand clearance
    ],
)
def test_fail_closed_preconditions(bad: dict) -> None:
    with pytest.raises(YoyoLabError):
        YoyoSetup(**(BASE | bad))


# --- Browser core parity & wrap-side switch rendering --------------------------

PARITY_CASES = [
    BASE,
    GRAZING,
    GRAZING_MIRROR,
    REWIND,
    BASE | {"initial_spin_radps": 3.0, "wrap_side": -1},
    OUT_OF_RANGE_STALL,
]


def _node(script: str) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    run = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr
    return run.stdout


def _js(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"console.log(JSON.stringify({json.dumps(cases)}.map(c=>L.simulate(c))))"
    )
    result: list[dict[str, Any]] = json.loads(_node(script))
    return result


@pytest.mark.parametrize("case", PARITY_CASES)
def test_browser_core_matches_python_events_and_states(case: dict) -> None:
    setup = YoyoSetup(**case)
    py = simulate(setup)
    (js,) = _js([case])
    mass_total = STATION_MASS_KG * (1.0 + setup.mass_ratio)
    energy = py.kinetic_energy_j[0]
    speed = math.sqrt(2.0 * energy / mass_total) if energy > 0 else 1.0
    length = setup.max_length_m
    time_scale = length / speed
    if py.hand_contact_s is None:
        assert js["hand_contact_s"] == -1
    else:
        assert js["hand_contact_s"] / time_scale == pytest.approx(
            py.hand_contact_s / time_scale, abs=1e-7
        )
    if py.spin_stall_s is None:
        assert js["spin_stall_s"] == -1
    else:
        assert js["spin_stall_s"] / time_scale == pytest.approx(
            py.spin_stall_s / time_scale, abs=1e-7
        )
    assert len(js["events"]) == len(py.turnarounds)
    for js_event, py_event in zip(js["events"], py.turnarounds, strict=True):
        assert js_event["time_s"] / time_scale == pytest.approx(
            py_event.time_s / time_scale, abs=1e-7
        )
        assert js_event["wrap_side_before"] == py_event.wrap_side_before
        assert js_event["wrap_side_after"] == py_event.wrap_side_after
        assert js_event["length_m"] / length == pytest.approx(
            py_event.length_m / length, abs=1e-7
        )
        assert js_event["spin_radps"] / (speed / setup.axle_radius_m) == pytest.approx(
            py_event.spin_radps / (speed / setup.axle_radius_m), abs=1e-7
        )
        assert js_event["radial_velocity_before_mps"] / speed == pytest.approx(
            py_event.radial_velocity_before_mps / speed, abs=1e-7
        )
        assert js_event["radial_velocity_after_mps"] / speed == pytest.approx(
            py_event.radial_velocity_after_mps / speed, abs=1e-7
        )
    assert js["summary"]["final_spin_radps"] / (
        speed / setup.axle_radius_m
    ) == pytest.approx(py.final_spin_radps / (speed / setup.axle_radius_m), abs=1e-7)
    assert js["summary"]["final_length_m"] / length == pytest.approx(
        py.length_m[-1] / length, abs=1e-7
    )
    assert js["summary"]["final_wrap_side"] == int(py.wrap_side[-1])
    for key in ("linear", "angular", "energy"):
        assert js["summary"]["residuals"][key] <= TOLERANCES[key]


def test_browser_core_renders_axle_string_and_wrap_side_switch() -> None:
    script = f"""
const L = require({json.dumps(str(WEB / "yoyo_lab.js"))});
const params = {json.dumps(BASE)};
const res = L.simulate(params);
const calls = [];
const ctx = {{
  canvas: {{ width: 600, height: 360 }},
  clearRect: (...a) => calls.push(["clearRect", a]),
  beginPath: () => calls.push(["beginPath"]),
  moveTo: (...a) => calls.push(["moveTo", a]),
  lineTo: (...a) => calls.push(["lineTo", a]),
  arc: (...a) => calls.push(["arc", a]),
  stroke: () => calls.push(["stroke", ctx.strokeStyle, ctx.lineDash || []]),
  fill: () => calls.push(["fill", ctx.fillStyle]),
  setLineDash: (d) => {{ ctx.lineDash = d; calls.push(["setLineDash", d]); }},
  strokeStyle: "",
  fillStyle: "",
  lineWidth: 1,
  lineDash: []
}};
const info = L.render(ctx, res, params);
console.log(JSON.stringify({{ info, calls, events: res.events }}));
"""
    payload = json.loads(_node(script))
    switches = payload["info"]["wrap_switches"]
    assert len(switches) == 1
    sw = switches[0]
    assert sw["side_before"] == 1 and sw["side_after"] == -1
    a = BASE["axle_radius_m"]
    for state in (sw["before"], sw["after"]):
        axle = np.asarray(state["axle"])
        tangent = np.asarray(state["tangent"])
        hand = np.asarray(state["hand"])
        assert np.linalg.norm(tangent - axle) == pytest.approx(a, rel=1e-12)
        assert float((hand - tangent) @ (tangent - axle)) == pytest.approx(
            0.0, abs=1e-11
        )
    # Tangent point switches to the opposite side of the axle-to-hand line
    axle = np.asarray(sw["before"]["axle"])
    hand = np.asarray(sw["before"]["hand"])
    r_vec = hand - axle
    t_before = np.asarray(sw["before"]["tangent"]) - axle
    t_after = np.asarray(sw["after"]["tangent"]) - axle
    cross_before = float(r_vec[0] * t_before[1] - r_vec[1] * t_before[0])
    cross_after = float(r_vec[0] * t_after[1] - r_vec[1] * t_after[0])
    assert cross_before * cross_after < 0.0
    assert np.allclose(sw["before"]["axle"], sw["after"]["axle"], atol=1e-12)
    assert np.allclose(sw["before"]["hand"], sw["after"]["hand"], atol=1e-12)
    # Canvas actually drew circles (axle + tangent markers) and strokes
    ops = [c[0] for c in payload["calls"]]
    assert ops.count("arc") >= 4
    assert ops.count("stroke") >= 4


def test_browser_tolerances_and_launch_range_match_python() -> None:
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        "console.log(JSON.stringify({t:L.TOLERANCES,r:L.ADVERTISED_LAUNCH_RANGE}))"
    )
    data = json.loads(_node(script))
    assert data["t"] == TOLERANCES
    for key, expected in ADVERTISED_LAUNCH_RANGE.items():
        actual = data["r"][key]
        if isinstance(expected, tuple):
            assert tuple(actual) == expected
        else:
            assert actual == expected


def test_browser_core_rejects_invalid_inputs() -> None:
    bad_cases = [
        {"wrap_side": 0},
        {"wrap_side": True},
        {"axle_radius_m": 0},
        {"initial_spin_radps": True},
        {"initial_orbital_rate_radps": False},
        {"initial_orbital_rate_radps": "0.1"},
        {"mass_ratio": None},
        {"max_length_m": 1.0},
    ]
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"const base={json.dumps(BASE)};"
        f"const bad={json.dumps(bad_cases)};"
        "bad.push({initial_spin_radps:NaN},{initial_orbital_rate_radps:Infinity});"
        "const ok=bad.map(b=>{try{L.simulate(Object.assign({},base,b));return false}"
        "catch(e){return e instanceof RangeError}});"
        "console.log(JSON.stringify(ok));"
    )
    assert all(json.loads(_node(script)))


def test_page_is_offline_with_required_controls_and_cites_source() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    slider_map = {
        "initial-length": "initial_length_m",
        "max-length": "max_length_m",
        "axle-radius": "axle_radius_m",
        "axle-inertia": "axle_inertia_kgm2",
        "mass-ratio": "mass_ratio",
        "initial-spin": "initial_spin_radps",
    }
    for ident, key in slider_map.items():
        match = re.search(rf'<input\s+id="{ident}"[^>]+>', html)
        assert match is not None, f"missing slider {ident}"
        tag = match.group(0)
        lo_m = re.search(r'min="([^"]+)"', tag)
        hi_m = re.search(r'max="([^"]+)"', tag)
        assert lo_m is not None and hi_m is not None
        assert (float(lo_m.group(1)), float(hi_m.group(1))) == ADVERTISED_LAUNCH_RANGE[
            key
        ]
    assert "http://" not in html and "https://" not in html
    assert 'src="yoyo_lab.js"' in html
    assert "YoyoLab.render(" in html
    assert "Reel less far" not in html
    assert "Muse" in html and "#6406" in html and "#6558" in html
    assert "turnaround" in html.lower()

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

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from src.astronaut_yoyo.yoyo_lab_model import (
    STATION_MASS_KG,
    TOLERANCES,
    TurnaroundEvent,
    YoyoLabError,
    YoyoRun,
    YoyoSetup,
    simulate,
)

WEB = Path(__file__).resolve().parents[2] / "src" / "astronaut_yoyo" / "web"
BASE = {
    "initial_length_m": 4.0,
    "max_length_m": 6.0,
    "axle_radius_m": 0.25,
    "axle_inertia_kgm2": 2.0,
    "mass_ratio": 0.1,
    "initial_spin_radps": 3.0,
    "initial_orbital_rate_radps": 1.0,
    "wrap_side": 1,
    "duration_s": 8.0,
    "samples": 401,
}
# Pure payout with T == 0: theta' stays 0 and omega stays constant, so the free
# length grows at exactly a |omega| and reaches L_max at (L_max - l0) / (a |omega|).
GRAZING = BASE | {
    "initial_length_m": 1.0,
    "max_length_m": 5.0,
    "axle_radius_m": 0.1,
    "initial_spin_radps": -2.0,
    "initial_orbital_rate_radps": 0.0,
    "duration_s": 30.0,
    "samples": 301,
}


def _run(**overrides: float) -> YoyoRun:
    return simulate(YoyoSetup(**(BASE | overrides)))


def _reduced_mass(run: YoyoRun) -> float:
    m_a, m_s = run.mass_astronaut_kg, run.mass_station_kg
    return m_a * m_s / (m_a + m_s)


def test_matches_an_independent_integration_of_the_spec_equations() -> None:
    # A gentle fixture: the stiff default spins up too fast for a sample-by-sample
    # trajectory comparison to stay below tolerance over 8 s.
    setup = YoyoSetup(
        **(BASE | {"axle_inertia_kgm2": 50.0, "initial_orbital_rate_radps": 0.05})
    )
    run = simulate(setup)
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


def test_energy_is_conserved_across_the_turnaround() -> None:
    run = simulate(YoyoSetup(**(GRAZING)))
    assert run.turnarounds, "the grazing fixture must reach L_max"
    energy = run.kinetic_energy_j
    mu = _reduced_mass(run)
    a, inertia = GRAZING["axle_radius_m"], GRAZING["axle_inertia_kgm2"]
    spin = GRAZING["initial_spin_radps"]
    expected0 = 0.5 * mu * (a * spin) ** 2 + 0.5 * inertia * spin**2
    assert energy[0] == pytest.approx(expected0, rel=1e-12)
    assert np.max(np.abs(energy - energy[0])) <= TOLERANCES["energy"] * energy[0]


def test_turnaround_flips_side_reverses_radial_velocity_and_keeps_positions() -> None:
    run = simulate(YoyoSetup(**(GRAZING)))
    (event,) = run.turnarounds
    assert isinstance(event, TurnaroundEvent)
    expected_time = (GRAZING["max_length_m"] - GRAZING["initial_length_m"]) / (
        GRAZING["axle_radius_m"] * abs(GRAZING["initial_spin_radps"])
    )
    assert event.time_s == pytest.approx(expected_time, abs=1e-8 * expected_time)
    assert event.wrap_side_before == 1 and event.wrap_side_after == -1
    assert event.spin_radps == pytest.approx(GRAZING["initial_spin_radps"], rel=1e-12)
    assert event.radial_velocity_before_mps > 0.0
    assert event.radial_velocity_after_mps == pytest.approx(
        -event.radial_velocity_before_mps, rel=1e-9, abs=1e-12
    )
    assert event.relative_speed_after_mps == pytest.approx(
        event.relative_speed_before_mps, rel=1e-9
    )
    assert event.max_body_jump_m <= 1e-12 * GRAZING["max_length_m"]
    assert not run.tether_slack  # a grazing T == 0 zero is not slack


def test_both_spin_signs_are_accepted_and_mirror_each_other() -> None:
    positive = _run(initial_spin_radps=2.0, initial_orbital_rate_radps=0.0, wrap_side=1)
    negative = _run(
        initial_spin_radps=-2.0, initial_orbital_rate_radps=0.0, wrap_side=-1
    )
    assert np.allclose(positive.length_m, negative.length_m, rtol=1e-10, atol=1e-12)
    assert np.allclose(
        positive.spin_radps, -negative.spin_radps, rtol=1e-10, atol=1e-12
    )


REWIND = BASE | {
    "initial_length_m": 6.0,
    "max_length_m": 8.0,
    "axle_inertia_kgm2": 50.0,
    "initial_spin_radps": 4.0,
    "initial_orbital_rate_radps": 0.01,
    "duration_s": 10.0,
}


def test_loaded_rewind_reaches_hand_clearance_before_the_spin_crosses_zero() -> None:
    run = simulate(YoyoSetup(**(REWIND)))
    assert run.tension_n[0] > 0.0  # loaded, not a grazing branch
    assert run.hand_contact_s is not None
    assert run.length_m[-1] == pytest.approx(2 * REWIND["axle_radius_m"], rel=1e-6)
    before = run.spin_radps[run.time_s < run.hand_contact_s]
    assert np.all(before > 0.0)
    assert not run.tether_slack


def test_hand_clearance_ends_the_run_and_truncates_the_samples() -> None:
    run = simulate(YoyoSetup(**(REWIND)))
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
        {"axle_radius_m": 0.0},
        {"axle_inertia_kgm2": -1.0},
        {"max_length_m": 1.0},
        {"mass_ratio": 0.0},
        {"mass_ratio": 1.5},
        {"initial_spin_radps": float("nan")},
        {"initial_orbital_rate_radps": float("inf")},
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


# --- Browser core parity -------------------------------------------------------

PARITY_CASES = [
    BASE,
    GRAZING,
    BASE
    | {"initial_spin_radps": -2.0, "wrap_side": -1, "initial_orbital_rate_radps": 0.5},
]


def _js(cases: list[dict]) -> list[dict]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"console.log(JSON.stringify({json.dumps(cases)}.map(c=>L.simulate(c))))"
    )
    run = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("case", PARITY_CASES)
def test_browser_core_matches_python_events_and_states(case: dict) -> None:
    setup = YoyoSetup(**case)
    py = simulate(setup)
    (js,) = _js([case])
    mass_total = STATION_MASS_KG * (1.0 + setup.mass_ratio)
    energy = py.kinetic_energy_j[0]
    speed = math.sqrt(2.0 * energy / mass_total) if energy > 0 else 1.0
    length = setup.max_length_m
    assert js["hand_contact_s"] == pytest.approx(
        -1.0 if py.hand_contact_s is None else py.hand_contact_s / (length / speed),
        abs=1e-7,
    )
    assert len(js["events"]) == len(py.turnarounds)
    for js_event, py_event in zip(js["events"], py.turnarounds, strict=True):
        assert js_event["time_s"] / (length / speed) == pytest.approx(
            py_event.time_s / (length / speed), abs=1e-7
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
    for key in ("linear", "angular", "energy"):
        assert js["summary"]["residuals"][key] <= TOLERANCES[key]


def test_browser_tolerances_match_the_python_declarations() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        "console.log(JSON.stringify(L.TOLERANCES))"
    )
    run = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == TOLERANCES


def test_page_is_offline_with_required_controls_and_cites_source() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for ident in (
        "initial-length",
        "max-length",
        "axle-radius",
        "axle-inertia",
        "mass-ratio",
        "initial-spin",
    ):
        assert f'id="{ident}"' in html
    assert "http://" not in html and "https://" not in html
    assert 'src="yoyo_lab.js"' in html
    assert "Muse" in html and "#6406" in html and "#6558" in html
    assert "turnaround" in html.lower()

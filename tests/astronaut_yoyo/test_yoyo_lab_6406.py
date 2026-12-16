"""Failing-first tests for the Astronaut Yoyo Lab (Tools#6406).

An astronaut (``m = q M``) and a station (``M``) drift in zero g, joined by a
taut tether whose length a reel winds in or pays out. The tether force is a
central, equal-and-opposite pair, so linear and angular momentum are conserved;
reeling in does positive work and paying out dissipates the released energy in
the reel brake, so ``dKE = W_reel_in - W_brake``. SI units, planar x-y frame
(z up, right-handed). Source explainer: the Muse zero-g "astronaut yoyo" page
cited in #6406.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.astronaut_yoyo.yoyo_lab_model import YoyoLabError, simulate

WEB = Path(__file__).resolve().parents[2] / "src" / "astronaut_yoyo" / "web"
BASE = {
    "initial_length_m": 4.0,
    "final_length_m": 12.0,
    "mass_ratio": 0.1,
    "initial_spin_radps": 1.5,
}
SLIDERS = {
    "initial_length_m": "initial-length",
    "final_length_m": "final-length",
    "mass_ratio": "mass-ratio",
    "initial_spin_radps": "initial-spin",
}
# Explicit tolerances (relative to the named scale).
TOL_LINEAR = 1e-10  # |P(t) - P(0)| / (M_total * max body speed)
TOL_ANGULAR = 1e-8  # |H(t) - H(0)| / |H(0)|
TOL_ENERGY = 1e-7  # |dKE - (W_in - W_brake)| / KE(0)
TOL_SPIN = 1e-6  # final spin vs omega0 (L0/L1)^2
TOL_LENGTH_M = 1e-7  # tether length constraint drift


def _run(**kw: float) -> object:
    return simulate(**(BASE | kw))


def test_linear_momentum_is_conserved_and_centre_drifts_uniformly() -> None:
    r = _run()
    p = r.mass_astronaut_kg * r.vel_astronaut + r.mass_station_kg * r.vel_station
    m_total = r.mass_astronaut_kg + r.mass_station_kg
    speed = np.max(np.linalg.norm(np.vstack([r.vel_astronaut, r.vel_station]), axis=1))
    assert np.max(np.abs(p - p[0])) <= TOL_LINEAR * m_total * speed
    assert p[0] / m_total == pytest.approx(np.asarray(r.drift_mps), rel=1e-12)


def test_angular_momentum_is_conserved() -> None:
    r = _run()
    h = r.angular_momentum_nms
    assert np.max(np.abs(h - h[0])) <= TOL_ANGULAR * abs(h[0])


@pytest.mark.parametrize(("final", "sign"), [(2.0, 1.0), (12.0, -1.0)])
def test_energy_ledger_states_reel_work_and_brake_dissipation(
    final: float, sign: float
) -> None:
    r = _run(final_length_m=final)
    d_ke = r.kinetic_energy_j - r.kinetic_energy_j[0]
    ledger = r.reel_work_in_j - r.brake_dissipation_j
    assert np.max(np.abs(d_ke - ledger)) <= TOL_ENERGY * r.kinetic_energy_j[0]
    assert math.copysign(1.0, d_ke[-1]) == sign  # winding in spins up
    if sign > 0:
        assert r.brake_dissipation_j[-1] <= TOL_ENERGY * r.kinetic_energy_j[0]
    else:
        assert r.brake_dissipation_j[-1] > 0.0


@pytest.mark.parametrize("final", [2.0, 4.0, 12.0])
def test_spin_follows_angular_momentum_closed_form(final: float) -> None:
    r = _run(final_length_m=final)
    assert r.final_spin_radps == pytest.approx(1.5 * (4.0 / final) ** 2, rel=TOL_SPIN)
    assert np.max(np.abs(r.separation_m - r.target_length_m)) <= TOL_LENGTH_M
    mu = r.mass_astronaut_kg * r.mass_station_kg
    mu /= r.mass_astronaut_kg + r.mass_station_kg
    steady = mu * final * r.final_spin_radps**2  # T = mu L omega^2 once reel stops
    assert r.tension_n[-1] == pytest.approx(steady, rel=TOL_SPIN)
    assert not r.tether_slack


def test_fast_payout_with_slow_spin_flags_a_slack_tether() -> None:
    r = _run(final_length_m=40.0, initial_spin_radps=0.01)
    assert r.tether_slack
    assert np.min(r.tension_n) < 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"mass_ratio": 0.0},
        {"mass_ratio": 1.5},
        {"initial_length_m": -1.0},
        {"final_length_m": float("nan")},
        {"initial_spin_radps": 0.0},
        {"mass_ratio": True},
    ],
)
def test_fail_closed_preconditions(bad: dict) -> None:
    with pytest.raises(YoyoLabError):
        _run(**bad)


def test_browser_core_matches_python_reference() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    cases = [BASE, BASE | {"final_length_m": 2.0, "mass_ratio": 0.5}]
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"console.log(JSON.stringify({json.dumps(cases)}.map(c=>L.simulate(c).summary)))"
    )
    run = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    for case, js in zip(cases, json.loads(run.stdout), strict=True):
        py = simulate(**case)
        assert js["final_spin_radps"] == pytest.approx(py.final_spin_radps, rel=1e-6)
        assert js["tension_final_n"] == pytest.approx(py.tension_n[-1], rel=1e-5)
        assert js["delta_ke_j"] == pytest.approx(
            py.kinetic_energy_j[-1] - py.kinetic_energy_j[0], rel=1e-5
        )
        assert js["tether_slack"] is py.tether_slack
        for key in ("linear", "angular", "energy"):
            assert (
                js["residuals"][key]
                <= {
                    "linear": TOL_LINEAR,
                    "angular": TOL_ANGULAR,
                    "energy": TOL_ENERGY,
                }[key]
            )


def test_page_is_offline_with_required_controls_and_cites_source() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for ident in ("initial-length", "final-length", "mass-ratio", "initial-spin"):
        assert f'id="{ident}"' in html
    assert "http://" not in html and "https://" not in html  # offline, no CDN
    assert 'src="yoyo_lab.js"' in html
    assert "Muse" in html and "#6406" in html
    assert "dissipat" in html.lower()  # energy check states the brake loss


# --- Review 6365210364: the browser core must resolve the slider range --------


def _js_summaries(cases: list[dict]) -> list[dict]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        f"console.log(JSON.stringify({json.dumps(cases)}.map(c=>L.simulate(c).summary)))"
    )
    run = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _slider_range(ident: str) -> tuple[float, float]:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    tag = re.search(rf'<input id="{ident}"[^>]*>', html)
    assert tag is not None, ident
    lo = re.search(r'min="([0-9.]+)"', tag.group(0))
    hi = re.search(r'max="([0-9.]+)"', tag.group(0))
    assert lo is not None and hi is not None, ident
    return float(lo.group(1)), float(hi.group(1))


def _within_tolerance(summary: dict) -> bool:
    res = summary["residuals"]
    return bool(
        res["linear"] <= TOL_LINEAR
        and res["angular"] <= TOL_ANGULAR
        and res["energy"] <= TOL_ENERGY
    )


# The three cases the review measured, plus the largest spin-up the sliders now allow.
RESOLVED_CASES = [
    {
        "initial_length_m": 10.0,
        "final_length_m": 1.0,
        "mass_ratio": 0.1,
        "initial_spin_radps": 3.0,
    },
    {
        "initial_length_m": 20.0,
        "final_length_m": 2.0,
        "mass_ratio": 0.1,
        "initial_spin_radps": 3.0,
    },
    {
        "initial_length_m": 10.0,
        "final_length_m": 1.0,
        "mass_ratio": 0.5,
        "initial_spin_radps": 1.0,
    },
]


@pytest.mark.parametrize("case", RESOLVED_CASES)
def test_browser_core_resolves_large_spin_up_within_declared_tolerances(
    case: dict,
) -> None:
    (js,) = _js_summaries([case])
    expected = (
        case["initial_spin_radps"]
        * (case["initial_length_m"] / case["final_length_m"]) ** 2
    )
    assert (
        js["tether_slack"] is False
    )  # the unresolved step used to report a false slack
    assert js["final_spin_radps"] == pytest.approx(expected, rel=TOL_SPIN)
    assert _within_tolerance(js), js["residuals"]
    assert js["reliable"] is True


def test_every_slider_corner_is_resolved_never_silently_wrong() -> None:
    lo = {k: _slider_range(i) for k, i in SLIDERS.items()}
    corners = [
        dict(zip(SLIDERS, combo, strict=True))
        for combo in itertools.product(*(lo[k] for k in SLIDERS))
    ]
    for case, js in zip(corners, _js_summaries(corners), strict=True):
        assert js["reliable"] is True, (case, js["residuals"])
        assert _within_tolerance(js), (case, js["residuals"])


def test_unresolvable_run_is_flagged_unreliable_instead_of_reporting_physics() -> None:
    extreme = {
        "initial_length_m": 100.0,
        "final_length_m": 1.0,
        "mass_ratio": 0.1,
        "initial_spin_radps": 10.0,
    }
    (js,) = _js_summaries([extreme])
    assert js["reliable"] is False
    assert not _within_tolerance(js)


def test_browser_tolerances_match_the_python_tests_and_page_gates_on_them() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = (
        f"const L=require({json.dumps(str(WEB / 'yoyo_lab.js'))});"
        "console.log(JSON.stringify(L.TOLERANCES))"
    )
    run = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == {
        "linear": TOL_LINEAR,
        "angular": TOL_ANGULAR,
        "energy": TOL_ENERGY,
    }
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert "s.reliable" in html  # the verdict is gated on the residual check
    assert "not reliable" in html.lower()


@pytest.mark.parametrize("samples", [0, 1, -5, True, 2.5])
def test_simulate_rejects_invalid_sample_counts_with_the_domain_error(
    samples: object,
) -> None:
    with pytest.raises(YoyoLabError):
        simulate(**BASE, samples=samples)  # type: ignore[arg-type]

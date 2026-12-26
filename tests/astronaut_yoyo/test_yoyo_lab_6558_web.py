"""Browser-core parity and rendering tests for Tools#6558.

The web core (``src/astronaut_yoyo/web/yoyo_lab.js``) must mirror the Python
axle-winding reference (``simulate_axle_yoyo``) within the panel tolerances of
spec ``th_2db7a57432f0``: adaptive Dormand-Prince 5(4) with cubic Hermite dense
output instead of SciPy ``DOP853``, tangent-point wrap-side switch rendering,
and Python/JS agreement of event times and pre-/post-event states within 1e-7
after scaling time, position, velocity and spin by ``L/V``, ``L``, ``V`` and
``V/a``.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.astronaut_yoyo import yoyo_lab_model as model
from src.astronaut_yoyo.yoyo_lab_model import AxleYoyoParams, YoyoLabError

WEB = Path(__file__).resolve().parents[2] / "src" / "astronaut_yoyo" / "web"
PAGE = WEB / "index.html"
CORE = WEB / "yoyo_lab.js"
VIEW = WEB / "yoyo_lab_view.js"
PARITY_TOL = 1e-7
AXLE_RADIUS_M = 0.03
BASE: dict[str, Any] = {
    "initial_length_m": 0.25,
    "max_length_m": 1.20,
    "axle_radius_m": AXLE_RADIUS_M,
    "axle_inertia_kgm2": 2.0e-4,
    "mass_hand_kg": 80.0,
    "mass_axle_kg": 0.25,
    "initial_spin_radps": 25.0,
    "initial_angular_rate_radps": 0.8,
    "initial_angle_rad": 0.0,
    "wrap_side": None,
    "drift_mps": [0.05, -0.02],
    "max_duration_s": 20.0,
    "samples_per_segment": 121,
}
HAND, AXLE, INERTIA = 80.0, 0.25, 2.0e-4


def _params(**overrides: Any) -> dict[str, Any]:
    return BASE | {"drift_mps": list(BASE["drift_mps"])} | overrides


def _py(params: dict[str, Any]) -> model.AxleYoyoRun:
    return model.simulate_axle_yoyo(AxleYoyoParams(**params))


def _node(script: str) -> Any:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    run = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _js(params: dict[str, Any]) -> dict[str, Any]:
    script = (
        f"const L=require({json.dumps(str(CORE))});"
        f"console.log(JSON.stringify(L.simulateAxle({json.dumps(params)})));"
    )
    result: dict[str, Any] = _node(script)
    return result


def _scales(params: dict[str, Any]) -> tuple[float, float]:
    """Return (V, L): the speed and length used to nondimensionalise parity."""
    mu = HAND * AXLE / (HAND + AXLE)
    a, inertia = params["axle_radius_m"], params["axle_inertia_kgm2"]
    spin, rate = params["initial_spin_radps"], params["initial_angular_rate_radps"]
    energy = 0.5 * (
        mu * ((a * spin) ** 2 + (params["initial_length_m"] * rate) ** 2)
        + inertia * spin**2
    )
    return math.sqrt(2.0 * energy / (HAND + AXLE)), float(params["max_length_m"])


def _cancellation() -> dict[str, Any]:
    mu = HAND * AXLE / (HAND + AXLE)
    a, inertia, l0, spin = AXLE_RADIUS_M, INERTIA, BASE["initial_length_m"], 30.0
    rate = -(mu * a * a + inertia) * spin / (mu * l0 * l0)
    return _params(initial_spin_radps=spin, initial_angular_rate_radps=rate)


FIXTURES: dict[str, dict[str, Any]] = {
    "high_orbital_rate_turnaround": _params(),
    "loaded_rewind": _params(
        initial_length_m=0.12, initial_spin_radps=25.0, initial_angular_rate_radps=0.3
    ),
    "loaded_rewind_negative_spin": _params(
        initial_length_m=0.12, initial_spin_radps=-25.0, initial_angular_rate_radps=-0.3
    ),
    "payout_positive_spin": _params(
        initial_spin_radps=20.0, initial_angular_rate_radps=0.0, wrap_side=-1
    ),
    "payout_negative_spin": _params(
        initial_spin_radps=-20.0, initial_angular_rate_radps=0.0, wrap_side=1
    ),
    "orbital_spin_cancellation": _cancellation(),
}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_browser_core_matches_python_events_and_states(name: str) -> None:
    """Event times and pre-/post-event states agree within 1e-7 when scaled."""
    params = FIXTURES[name]
    py, js = _py(params), _js(params)
    speed, length = _scales(params)
    time_scale, spin_scale = length / speed, speed / params["axle_radius_m"]
    assert py.turnaround is not None, "fixture must exercise the turnaround"
    assert js["termination_reason"] == py.termination_reason
    event = js["turnaround"]
    assert event["wrap_sides"] == [int(x) for x in py.turnaround.wrap_sides]
    assert event["time_s"] / time_scale == pytest.approx(
        py.turnaround.time_s / time_scale, abs=PARITY_TOL
    )
    for index in (0, 1):
        assert event["spins_radps"][index] / spin_scale == pytest.approx(
            py.turnaround.spins_radps[index] / spin_scale, abs=PARITY_TOL
        )
        assert event["radial_vel_mps"][index] / speed == pytest.approx(
            py.turnaround.radial_vel_mps[index] / speed, abs=PARITY_TOL
        )
        assert event["tangential_vel_mps"][index] / speed == pytest.approx(
            py.turnaround.tangential_vel_mps[index] / speed, abs=PARITY_TOL
        )
        assert event["jump_disp_m"][index] / length <= 1e-12
    if py.hand_clearance_time_s is None:
        assert js["hand_clearance_time_s"] is None
    else:
        assert js["hand_clearance_time_s"] / time_scale == pytest.approx(
            py.hand_clearance_time_s / time_scale, abs=PARITY_TOL
        )
    assert js["length_m"][-1] / length == pytest.approx(
        py.length_m[-1] / length, abs=PARITY_TOL
    )
    assert js["spin_radps"][-1] / spin_scale == pytest.approx(
        py.spin_radps[-1] / spin_scale, abs=PARITY_TOL
    )
    assert int(js["wrap_side"][-1]) == int(py.wrap_side[-1])
    assert js["conservation"]["within_tolerances"] is True
    assert js["conservation"]["energy_error"] <= 1e-9
    assert js["conservation"]["angular_momentum_error"] <= 1e-9
    assert js["conservation"]["linear_momentum_error"] <= 1e-9
    assert js["tether_slack"] is py.tether_slack


@pytest.mark.parametrize("name", ["payout_positive_spin", "payout_negative_spin"])
def test_browser_core_payout_mirrors_python_timings(name: str) -> None:
    """Mirrored exact T == 0 payouts turnaround at (L_max - l0) / (a |omega0|)."""
    params = FIXTURES[name]
    js = _js(params)
    a, l0, lmax = AXLE_RADIUS_M, params["initial_length_m"], params["max_length_m"]
    spin = params["initial_spin_radps"]
    assert js["turnaround"]["time_s"] == pytest.approx(
        (lmax - l0) / (a * abs(spin)), abs=1e-9
    )
    assert js["hand_clearance_time_s"] == pytest.approx(
        (2.0 * lmax - l0 - 2.0 * a) / (a * abs(spin)), abs=1e-9
    )
    assert js["termination_reason"] == "hand_clearance"


def test_browser_core_renders_axle_string_and_wrap_side_switch() -> None:
    """The rendered tangent point sits on the axle radius and switches sides."""
    params = FIXTURES["payout_positive_spin"]
    script = f"""
const L = require({json.dumps(str(CORE))});
const V = require({json.dumps(str(VIEW))});
const params = {json.dumps(params)};
const res = L.simulateAxle(params);
const calls = [];
const ctx = {{
  canvas: {{ width: 600, height: 360 }},
  clearRect: () => calls.push(["clearRect"]),
  beginPath: () => calls.push(["beginPath"]),
  moveTo: () => calls.push(["moveTo"]),
  lineTo: () => calls.push(["lineTo"]),
  arc: () => calls.push(["arc"]),
  stroke: () => calls.push(["stroke", ctx.strokeStyle]),
  fill: () => calls.push(["fill", ctx.fillStyle]),
  setLineDash: (dash) => calls.push(["setLineDash", dash]),
  strokeStyle: "", fillStyle: "", lineWidth: 1
}};
const info = V.renderAxle(ctx, res, params);
console.log(JSON.stringify({{info: info, strokes: calls.length}}));
"""
    payload = _node(script)
    switches = payload["info"]["wrap_switches"]
    assert len(switches) == 1, "the single turnaround must draw one switch"
    switch = switches[0]
    assert switch["side_before"] == -1 and switch["side_after"] == 1
    for state in (switch["before"], switch["after"]):
        axle = state["axle"]
        tangent = state["tangent"]
        hand = state["hand"]
        assert math.hypot(tangent[0] - axle[0], tangent[1] - axle[1]) == pytest.approx(
            AXLE_RADIUS_M, rel=1e-12
        )
        radial = [tangent[0] - axle[0], tangent[1] - axle[1]]
        along = [hand[0] - tangent[0], hand[1] - tangent[1]]
        assert radial[0] * along[0] + radial[1] * along[1] == pytest.approx(
            0.0, abs=1e-9
        )
    assert payload["strokes"] > 10


@pytest.mark.parametrize("name", ["loaded_rewind", "loaded_rewind_negative_spin"])
def test_browser_core_loaded_rewind_reaches_hand_clearance_before_spin_zero(
    name: str,
) -> None:
    """Loaded T > 0 rewind fixtures reach l_min = 2a before spin crosses zero."""
    params = FIXTURES[name]
    js, py = _js(params), _py(params)
    assert js["turnaround"] is not None and py.turnaround is not None
    assert js["tether_slack"] is False and py.tether_slack is False
    assert js["termination_reason"] == "hand_clearance" == py.termination_reason
    assert js["spin_crossed_zero"] is False and py.spin_crossed_zero is False
    assert min(js["tension_n"]) > 0.0
    assert js["length_m"][-1] == pytest.approx(2.0 * AXLE_RADIUS_M, rel=1e-6)


def test_browser_core_rejects_invalid_inputs() -> None:
    """Fail closed on bools, NaN/inf, out-of-range values, and wrong types."""
    bad = [
        _params(axle_radius_m=0.0),
        _params(axle_radius_m=False),
        _params(initial_length_m=0.01),
        _params(initial_length_m=1.5),
        _params(max_length_m=0.04),
        _params(max_length_m=float("inf")),
        _params(wrap_side=0),
        _params(wrap_side=True),
        _params(initial_spin_radps=float("nan")),
        _params(initial_spin_radps=True),
        _params(initial_spin_radps="25"),
        _params(initial_angular_rate_radps=float("inf")),
        _params(samples_per_segment=1),
        _params(samples_per_segment=True),
        _params(mass_hand_kg=-1.0),
        _params(max_duration_s=0.0),
        _params(axle_inertia_kgm2=None),
        _params(drift_mps="bad"),
        _params(drift_mps=[0.0, float("-inf")]),
    ]
    script = f"""
const L = require({json.dumps(str(CORE))});
const cases = {json.dumps(bad)};
function verdict(c) {{
  try {{ L.simulateAxle(c); return false; }}
  catch (e) {{ return e instanceof RangeError; }}
}}
console.log(JSON.stringify(cases.map(verdict)));
"""
    assert _node(script) == [True] * len(bad)


def test_page_defaults_rewind_cleanly_and_clears_canvas_on_error() -> None:
    """Default page inputs reach hand clearance without spin zero; errors clear view."""
    html = PAGE.read_text(encoding="utf-8")
    defaults = {
        m.group(1): float(m.group(2))
        for m in re.finditer(r'<input id="([\w-]+)"[^>]*value="([^"]+)"', html)
    }
    page_params = _params(
        initial_length_m=defaults["initial-length"],
        max_length_m=defaults["max-length"],
        axle_radius_m=defaults["axle-radius"],
        axle_inertia_kgm2=defaults["axle-inertia"],
        initial_spin_radps=defaults["initial-spin"],
        initial_angular_rate_radps=defaults["orbital-rate"],
        drift_mps=[0.05, 0.0],
    )
    js = _js(page_params)
    assert js["turnaround"] is not None
    assert js["termination_reason"] == "hand_clearance"
    assert js["spin_crossed_zero"] is False
    assert js["tether_slack"] is False
    catch_block = re.search(r"catch\s*\([^)]*\)\s*\{([^}]*)\}", html)
    assert catch_block is not None and "clearRect(" in catch_block.group(1)


def test_page_is_offline_and_drives_the_axle_core() -> None:
    """index.html is offline, cites the source, and exposes axle-winding inputs."""
    html = PAGE.read_text(encoding="utf-8")
    assert 'src="yoyo_lab.js"' in html and 'src="yoyo_lab_view.js"' in html
    assert "http://" not in html and "https://" not in html
    assert "Tools#6558" in html
    for control in ("initial-length", "max-length", "axle-radius", "axle-inertia"):
        assert f'id="{control}"' in html, control
    for retired in ("final-length", "Reel to length", "W<sub>reel</sub>"):
        assert retired not in html, retired
    assert "simulateAxle(" in html and "YoyoView.renderAxle(" in html
    used = set(re.findall(r'\$\("([\w-]+)"\)', html))
    declared = set(re.findall(r'id="([\w-]+)"', html))
    assert used, "the page script must read its controls by id"
    missing = sorted(used - declared)
    assert not missing, f"controls read but not declared: {missing}"


def test_legacy_reel_profile_is_retired_from_both_cores() -> None:
    """The superseded #6406 smoothstep reel model is gone from Python and JS."""
    assert not hasattr(model, "_reel_length")
    assert not hasattr(model, "simulate") and not hasattr(model, "YoyoRun")
    script = f"""
const L = require({json.dumps(str(CORE))});
console.log(JSON.stringify(typeof L.simulate));
"""
    assert _node(script) == "undefined"
    assert not (Path(__file__).with_name("test_yoyo_lab_6406.py")).exists()


def test_stationary_branch_parity() -> None:
    """The exact-rest branch reports no motion in both cores."""
    params = _params(initial_spin_radps=0.0, initial_angular_rate_radps=0.0)
    js, py = _js(params), _py(params)
    assert js["termination_reason"] == "stationary" == py.termination_reason
    assert js["turnaround"] is None and py.turnaround is None
    assert max(abs(x) for x in js["spin_radps"]) == 0.0
    assert js["length_m"][0] == pytest.approx(py.length_m[0], rel=1e-12)
    assert js["conservation"]["within_tolerances"] is True


def test_python_model_still_enforces_its_contract() -> None:
    """Guard against loosening the reference while adding the web core."""
    with pytest.raises(YoyoLabError):
        AxleYoyoParams(**(BASE | {"wrap_side": 2}))
    with pytest.raises(YoyoLabError):
        model.simulate_axle_yoyo("not params")  # type: ignore[arg-type]

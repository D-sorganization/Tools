"""Failing-first tests for the Asteroid Jump Lab (Tools#6405, Refs #6405).

Closed forms are checked against the existing ``asteroid_jumper.physics``
impulse helper (no duplicate engine) and against the UpstreamDrift Run 1
free-body control conventions (UpstreamDrift#16736: SI, z_up_rh, self-similar
mass scaling ``|dv| ~ eta^-1``, ``|omega| ~ eta^(-5/3)``, ``I = m (a^2 + c^2) / 5``).
Reference: the Muse "Asteroid Jump / launcher physics" explainer (#6405).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from src.asteroid_jumper.jump_lab_model import (
    G_SI,
    JumpLabError,
    free_body_control,
    solve_jump,
)
from src.asteroid_jumper.physics import Vec2, compute_jump_impulse

WEB = Path(__file__).resolve().parents[2] / "src" / "asteroid_jumper" / "web"
AST = {"radius_m": 10.0, "density_kg_m3": 2000.0}
M_AST = 4.0 / 3.0 * math.pi * 10.0**3 * 2000.0
RTOL_CLOSED = 1e-12  # closed-form identities: round-off only
RTOL_RUN1 = 1e-4  # UpstreamDrift#16736 TV-02 angular-impulse tolerance


def _jump(**kw: float) -> object:
    base = {"mass_ratio": 1e-5, "impulse_ns": 0.5, "force_line_offset_m": 0.0, **AST}
    return solve_jump(**(base | kw))


def test_momentum_conservation_and_recoil() -> None:
    r = _jump(mass_ratio=2e-5, impulse_ns=0.8)
    assert r.jumper_mass_kg == pytest.approx(2e-5 * M_AST, rel=RTOL_CLOSED)
    p_total = (
        r.jumper_mass_kg * r.jumper_speed_mps
        - r.asteroid_mass_kg * r.asteroid_recoil_mps
    )
    assert abs(p_total) <= 1e-12 * 0.8
    assert r.jumper_speed_mps == pytest.approx(0.8 / r.jumper_mass_kg, rel=RTOL_CLOSED)


def test_escape_speed_closed_form() -> None:
    r = _jump()
    expected = math.sqrt(2.0 * G_SI * (M_AST + r.jumper_mass_kg) / 10.0)
    assert r.escape_relative_speed_mps == pytest.approx(expected, rel=RTOL_CLOSED)


def test_escape_threshold_bracket_and_relanding_apex() -> None:
    v_esc = _jump().escape_relative_speed_mps
    mu = 1e-5
    m = mu * M_AST
    j_edge = v_esc / (1.0 / m + 1.0 / M_AST)
    assert _jump(impulse_ns=j_edge * 0.99).outcome == "re-lands"
    assert _jump(impulse_ns=j_edge * 1.01).outcome == "escapes"
    sub = _jump(impulse_ns=j_edge * 0.5)
    assert sub.apex_radius_m == pytest.approx(10.0 / (1.0 - 0.25), rel=1e-9)
    assert math.isinf(_jump(impulse_ns=j_edge * 1.01).apex_radius_m)


def test_force_line_offset_matches_physics_helper_torque() -> None:
    d = 3.0
    r = _jump(force_line_offset_m=d)
    _, ast_ang, _ = compute_jump_impulse(
        0.5, math.pi / 2, Vec2(d, 0.0), Vec2(), Vec2(0.0, 10.0)
    )
    assert abs(ast_ang) == pytest.approx(
        r.asteroid_angular_impulse_nms, rel=RTOL_CLOSED
    )
    inertia = 0.4 * M_AST * 10.0**2
    assert r.asteroid_spin_radps == pytest.approx(0.5 * d / inertia, rel=RTOL_CLOSED)
    assert _jump(force_line_offset_m=0.0).asteroid_spin_radps == 0.0


def test_run1_control_agreement() -> None:
    """Lab control uses the Run 1 reference body, thrust F t_burn, lever r_off."""
    f, t, r_off = 150.0, 0.05, 0.25
    ref = {"ref_mass_kg": 1200.0, "ref_radii_m": (1.2, 0.9, 0.7)}
    c = free_body_control(1.0, f * t, r_off, **ref)
    assert c.delta_v_mps == pytest.approx(f * t / 1200.0, rel=RTOL_CLOSED)
    d_l = r_off * f * t  # r x J, UpstreamDrift#16736 TV-02 (rtol 1e-4)
    assert c.angular_impulse_nms == pytest.approx(d_l, rel=RTOL_RUN1)
    inertia = 1200.0 * (1.2**2 + 0.7**2) / 5.0  # torque axis y -> radii a_x, a_z
    assert c.omega_radps == pytest.approx(d_l / inertia, rel=RTOL_RUN1)
    c2 = free_body_control(2.0, f * t, r_off, **ref)
    assert c2.delta_v_mps / c.delta_v_mps == pytest.approx(2.0**-1.0, rel=1e-11)
    assert c2.omega_radps / c.omega_radps == pytest.approx(
        2.0 ** (-5.0 / 3.0), rel=1e-11
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"mass_ratio": 0.0},
        {"mass_ratio": float("nan")},
        {"impulse_ns": -1.0},
        {"force_line_offset_m": 11.0},
        {"radius_m": 0.0},
        {"impulse_ns": True},
    ],
)
def test_fail_closed_preconditions(bad: dict) -> None:
    with pytest.raises(JumpLabError):
        _jump(**bad)


def test_browser_core_matches_python_reference() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    cases = [
        {"mass_ratio": 1e-5, "impulse_ns": 0.5, "force_line_offset_m": 3.0, **AST},
        {"mass_ratio": 3e-4, "impulse_ns": 40.0, "force_line_offset_m": 0.0, **AST},
    ]
    script = (
        f"const L=require({json.dumps(str(WEB / 'jump_lab.js'))});"
        f"console.log(JSON.stringify({json.dumps(cases)}.map(c=>L.solveJump(c))))"
    )
    out = json.loads(
        subprocess.run(
            [node, "-e", script], capture_output=True, text=True, check=True
        ).stdout
    )
    for case, js in zip(cases, out, strict=True):
        py = solve_jump(**case)
        for key in (
            "jumper_speed_mps",
            "asteroid_recoil_mps",
            "escape_relative_speed_mps",
            "asteroid_spin_radps",
        ):
            assert js[key] == pytest.approx(getattr(py, key), rel=1e-12, abs=1e-300)
        assert js["outcome"] == py.outcome


def test_page_is_offline_with_three_sliders() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert html.count('<input id="') == 3 and html.count('" type="range"') == 3
    for ident in ("mass-ratio", "impulse", "offset"):
        assert f'id="{ident}"' in html
    assert "http://" not in html and "https://" not in html  # offline, no CDN
    assert 'src="jump_lab.js"' in html


def _apoapsis(v_rel: float, d: float, m_jmp: float) -> float:
    """Bound apoapsis from energy and angular momentum ``h = v_rel d`` (#6408)."""
    mu = G_SI * (M_AST + m_jmp)
    eps = 0.5 * v_rel**2 - mu / 10.0
    h = v_rel * d
    return (mu + math.sqrt(mu**2 + 2.0 * eps * h**2)) / (-2.0 * eps)


@pytest.mark.parametrize("d", [0.0, 5.0, 10.0])
def test_offset_force_line_apex_uses_angular_momentum(d: float) -> None:
    """A force line offset ``d`` launches at ``asin(d/R)`` from radial."""
    base = _jump()
    m = 1e-5 * M_AST  # v_rel = J (1/m + 1/M), so pick J for v_rel = 0.9 v_esc
    j = 0.9 * base.escape_relative_speed_mps / (1.0 / m + 1.0 / M_AST)
    r = _jump(impulse_ns=j, force_line_offset_m=d)
    assert r.relative_speed_mps == pytest.approx(0.9 * r.escape_relative_speed_mps)
    expected = _apoapsis(r.relative_speed_mps, d, r.jumper_mass_kg)
    assert r.apex_radius_m == pytest.approx(expected, rel=1e-9)
    if d == 10.0:  # tangential launch: 32.632 m above the surface, not 42.632 m
        assert r.apex_radius_m - 10.0 == pytest.approx(32.632, abs=1e-3)


def test_sub_circular_tangential_jump_never_rises() -> None:
    v_circ = _jump().escape_relative_speed_mps / math.sqrt(2.0)
    j = 0.5 * v_circ / (1.0 / (1e-5 * M_AST) + 1.0 / M_AST)
    r = _jump(impulse_ns=j, force_line_offset_m=10.0)
    assert r.outcome == "re-lands"
    assert r.apex_radius_m == pytest.approx(10.0, rel=1e-12)


def _node_eval(expr: str) -> object:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = (
        f"const L=require({json.dumps(str(WEB / 'jump_lab.js'))});"
        f"console.log(JSON.stringify({expr}))"
    )
    run = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


@pytest.mark.parametrize(
    ("ratio", "impulse", "d"),
    [
        (1e-5, 0.5, 0.0),
        (1e-5, 0.5, 5.0),  # off-centre force line: non-radial arc
        (1e-5, 0.88, 0.0),  # near-escape slider tick that overshot/undershot
        (10**-4.3, 4.44, 3.0),  # slider tick that dived through the centre
    ],
)
def test_browser_trajectory_peak_matches_apex(
    ratio: float, impulse: float, d: float
) -> None:
    case = {"mass_ratio": ratio, "impulse_ns": impulse, "force_line_offset_m": d, **AST}
    js = _node_eval(
        f"(()=>{{const c={json.dumps(case)};const s=L.solveJump(c);"
        "const p=L.trajectory(c);"
        "return {apex:s.apex_radius_m,peak:Math.max(...p.map(q=>q.r)),"
        "low:Math.min(...p.map(q=>q.r)),n:p.length};})()"
    )
    py = solve_jump(**case)
    assert py.outcome == "re-lands"
    assert js["apex"] == pytest.approx(py.apex_radius_m, rel=1e-12)
    assert js["peak"] == pytest.approx(py.apex_radius_m, rel=1e-3)
    assert js["low"] >= 10.0 * (1.0 - 1e-3)  # never tunnels into the asteroid


# --- Review 6365748975 regressions (#6408): each written failing first. ---

_SWEEP = [10 ** (-6.0 + k * 5.0 / 198.0) for k in range(199)]


def _circular_impulse(ratio: float) -> float:
    """Impulse that gives ``v_rel = v_circ = sqrt(G (M + m) / R)``."""
    m = ratio * M_AST
    v_circ = math.sqrt(G_SI * (M_AST + m) / 10.0)
    return v_circ / (1.0 / m + 1.0 / M_AST)


@pytest.mark.parametrize(("ratio", "impulse"), [(1e-5, 0.80), (10**-4.5, 2.1)])
def test_browser_super_circular_tangential_orbit_terminates(
    ratio: float, impulse: float
) -> None:
    """``d = R`` with ``v_circ < v_rel < v_esc``: launch radius is periapsis."""
    case = {"mass_ratio": ratio, "impulse_ns": impulse, "force_line_offset_m": 10.0}
    case |= AST
    py = solve_jump(**case)
    assert py.outcome == "re-lands" and py.apex_radius_m > 10.0
    js = _node_eval(
        f"(()=>{{const p=L.trajectory({json.dumps(case)});let hi=-Infinity,lo=Infinity;"
        "for(const q of p){hi=Math.max(hi,q.r);lo=Math.min(lo,q.r);}"
        "return {n:p.length,peak:hi,low:lo};})()"
    )
    assert js["n"] < 50_000  # one orbit, not the 200 000-step cap
    assert js["peak"] == pytest.approx(py.apex_radius_m, rel=1e-3)
    assert js["low"] >= 10.0 * (1.0 - 1e-3)


def test_page_draw_does_not_spread_the_path_into_math_max() -> None:
    """``Math.max.apply`` over a long path overflows the V8 call stack."""
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert "Math.max.apply" not in html and "Math.max(..." not in html


def test_circular_tangential_launch_apex_is_finite_in_python() -> None:
    for ratio in _SWEEP:
        r = solve_jump(ratio, _circular_impulse(ratio), 10.0, **AST)
        assert r.outcome == "re-lands"
        assert r.apex_radius_m == pytest.approx(10.0, rel=1e-6)


def test_circular_tangential_launch_apex_is_finite_in_browser() -> None:
    cases = [
        {"mass_ratio": q, "impulse_ns": _circular_impulse(q), "force_line_offset_m": 10}
        | AST
        for q in _SWEEP
    ]
    apexes = _node_eval(f"{json.dumps(cases)}.map(c=>L.solveJump(c).apex_radius_m)")
    assert isinstance(apexes, list) and len(apexes) == len(cases)
    for apex in apexes:
        assert apex is not None  # JSON.stringify(NaN) is null
        assert apex == pytest.approx(10.0, rel=1e-6)
    path = _node_eval(f"L.trajectory({json.dumps(cases[100])}).length")
    assert isinstance(path, int) and path < 50_000


@pytest.mark.parametrize(
    "bad",
    [
        {"mass_ratio": 1.5},
        {"mass_ratio": float("inf")},
        {"impulse_ns": float("inf")},
        {"impulse_ns": float("-inf")},
        {"density_kg_m3": 0.0},
        {"density_kg_m3": -2000.0},
        {"force_line_offset_m": -0.1},
        {"radius_m": float("inf")},
        {"force_line_offset_m": "3"},
    ],
)
def test_fail_closed_preconditions_extended(bad: dict) -> None:
    with pytest.raises(JumpLabError):
        _jump(**bad)


@pytest.mark.parametrize(
    "radii", [(1.0, 2.0), (1.0, 2.0, 3.0, 4.0), None, 5, "abc", (1.0, 0.0, 2.0)]
)
def test_free_body_control_rejects_bad_ref_radii(radii: object) -> None:
    with pytest.raises(JumpLabError):
        free_body_control(1.0, 1.0, 0.1, 80.0, radii)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        {"mass_ratio": 0.0},
        {"mass_ratio": 1e-5, "impulse_ns": -1.0},
        {"mass_ratio": 1e-5, "impulse_ns": 0.5, "force_line_offset_m": -1.0},
        {"mass_ratio": 2.0},
        {"mass_ratio": 1e-5, "impulse_ns": 0.5, "force_line_offset_m": 11.0},
        {"mass_ratio": 1e-5, "impulse_ns": "0.5"},
    ],
)
def test_free_body_control_and_browser_fail_closed(bad: dict) -> None:
    with pytest.raises(JumpLabError):
        free_body_control(-1.0, 1.0, 0.1, 80.0, (0.1, 0.2, 0.3))
    case = {"mass_ratio": 1e-5, "impulse_ns": 0.5, "force_line_offset_m": 0.0}
    case |= AST | bad
    err = _node_eval(
        f"(()=>{{try{{L.solveJump({json.dumps(case)});return 'ok';}}"
        "catch(e){return e.constructor.name;}})()"
    )
    assert err == "RangeError"


def test_browser_rejects_non_object_params_and_bad_max_steps() -> None:
    errs = _node_eval(
        "[null,undefined,5,'x'].map(p=>{try{L.solveJump(p);return 'ok';}"
        "catch(e){return e.constructor.name;}}).concat([0,-1,1.5,'9'].map(n=>{"
        "try{L.trajectory({mass_ratio:1e-5,impulse_ns:0.5,force_line_offset_m:0,"
        "radius_m:10,density_kg_m3:2000},n);return 'ok';}"
        "catch(e){return e.constructor.name;}}))"
    )
    assert errs == ["RangeError"] * 8


def test_browser_core_full_parity_including_tangential_and_escape() -> None:
    v_circ_j = _circular_impulse(1e-5)
    cases = [
        {"mass_ratio": 1e-5, "impulse_ns": 0.5, "force_line_offset_m": 3.0},
        {"mass_ratio": 1e-5, "impulse_ns": 0.80, "force_line_offset_m": 10.0},
        {"mass_ratio": 1e-5, "impulse_ns": 0.5 * v_circ_j, "force_line_offset_m": 10.0},
        {"mass_ratio": 3e-4, "impulse_ns": 40.0, "force_line_offset_m": 10.0},
    ]
    cases = [c | AST for c in cases]
    out = _node_eval(
        f"{json.dumps(cases)}.map(c=>{{const s=L.solveJump(c);"
        "if(s.apex_radius_m===Infinity)s.apex_radius_m='Infinity';return s;})"
    )
    assert isinstance(out, list)
    for case, js in zip(cases, out, strict=True):
        py = solve_jump(**case)
        assert js["outcome"] == py.outcome
        for key in (
            "jumper_mass_kg",
            "asteroid_mass_kg",
            "jumper_speed_mps",
            "asteroid_recoil_mps",
            "relative_speed_mps",
            "escape_relative_speed_mps",
            "asteroid_angular_impulse_nms",
            "asteroid_spin_radps",
        ):
            assert js[key] == pytest.approx(getattr(py, key), rel=1e-12, abs=1e-300)
        if math.isinf(py.apex_radius_m):
            assert js["apex_radius_m"] == "Infinity"
        else:
            assert js["apex_radius_m"] == pytest.approx(py.apex_radius_m, rel=1e-12)
    assert [solve_jump(**c).outcome for c in cases] == [
        "re-lands", "re-lands", "re-lands", "escapes",
    ]  # fmt: skip

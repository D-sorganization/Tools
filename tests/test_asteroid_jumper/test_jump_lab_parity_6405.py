"""Post-merge hardening for the Asteroid Jump Lab (Refs Tools#6405, AC-1 and AC-2).

AC-1: the browser solver ``jumpKinematics`` in ``web/jump_lab.js`` matches
``jump_kinematics`` in ``jump_lab_model.py`` on a fixed 12-point grid, every
scalar within ``abs_tol = rel_tol = 1e-12`` and the escape flag exactly.

AC-2: the force-line offset is signed. ``|d| > R`` fails closed (no clamp);
``d = +/-0.0`` gives ``omega = +0.0`` and no rotational energy; ``-d`` mirrors
``+d``; and linear momentum balances to ``1e-12 J``.
"""

from __future__ import annotations

import itertools
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from src.asteroid_jumper.jump_lab_model import JumpKinematics, jump_kinematics

JS_CORE = Path(__file__).resolve().parents[2] / "src/asteroid_jumper/web/jump_lab.js"
RADIUS_M = 10.0
DENSITY_KG_M3 = 2000.0
TOL = 1e-12
SCALARS = (
    "v_jumper",
    "v_asteroid",
    "v_rel",
    "omega_asteroid",
    "ke_translational",
    "ke_rotational",
    "v_escape",
)
MASS_RATIOS = (1e-5, 1e-3, 0.5)
IMPULSES_NS = (0.5, 40.0)
OFFSETS_M = (-7.5, RADIUS_M)
GRID = [
    {
        "mass_ratio": ratio,
        "impulse_ns": impulse,
        "force_line_offset_m": offset,
        "radius_m": RADIUS_M,
        "density_kg_m3": DENSITY_KG_M3,
    }
    for ratio, impulse, offset in itertools.product(MASS_RATIOS, IMPULSES_NS, OFFSETS_M)
]


def _solve(
    offset: float, *, impulse: float = 0.5, ratio: float = 1e-5
) -> JumpKinematics:
    return jump_kinematics(ratio, impulse, offset, RADIUS_M, DENSITY_KG_M3)


def _node_eval(expr: str) -> object:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = (
        f"const L = require({json.dumps(str(JS_CORE))});"
        f"process.stdout.write(JSON.stringify({expr}));"
    )
    run = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    )
    return json.loads(run.stdout)


def test_grid_is_twelve_points_and_covers_both_outcomes() -> None:
    flags = {jump_kinematics(**case).escaped for case in GRID}
    assert len(GRID) == 12, f"AC-1 grid must have 12 points, has {len(GRID)}"
    assert flags == {True, False}, f"grid must cover escape and re-landing, got {flags}"


def test_browser_kinematics_match_python_on_the_grid() -> None:
    out = _node_eval(f"{json.dumps(GRID)}.map(c=>L.jumpKinematics(c))")
    assert isinstance(out, list), f"node returned {type(out).__name__}, not a list"
    assert len(out) == len(GRID), f"node returned {len(out)} results for {len(GRID)}"
    for case, js in zip(GRID, out, strict=True):
        py = jump_kinematics(**case)
        assert js["escaped"] is py.escaped, f"escaped flag differs at {case}"
        for key in SCALARS:
            want = getattr(py, key)
            assert math.isclose(js[key], want, rel_tol=TOL, abs_tol=TOL), (
                f"{key} at {case}: js={js[key]!r} py={want!r}"
            )


@pytest.mark.parametrize("offset", [RADIUS_M + 1e-9, -RADIUS_M - 1e-9, 25.0, -25.0])
def test_offset_beyond_radius_raises_in_python(offset: float) -> None:
    with pytest.raises(ValueError, match="force_line_offset_m"):
        _solve(offset)


@pytest.mark.parametrize("offset", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_offset_raises_in_python(offset: float) -> None:
    with pytest.raises(ValueError, match="force_line_offset_m"):
        _solve(offset)


def test_offset_beyond_radius_raises_in_browser() -> None:
    cases = [
        {"mass_ratio": 1e-5, "impulse_ns": 0.5, "force_line_offset_m": d}
        | {"radius_m": RADIUS_M, "density_kg_m3": DENSITY_KG_M3}
        for d in (RADIUS_M + 1e-9, -RADIUS_M - 1e-9, 25.0, -25.0)
    ]
    errors = _node_eval(
        f"{json.dumps(cases)}.map(c=>{{try{{L.jumpKinematics(c);return 'ok';}}"
        "catch(e){return e instanceof Error ? e.constructor.name : 'not-error';}})"
    )
    assert isinstance(errors, list), f"node returned {errors!r}"
    for case, name in zip(cases, errors, strict=True):
        assert name in {"RangeError", "Error"}, f"{case} gave {name!r}, not an Error"


def test_offset_at_radius_is_not_clamped() -> None:
    edge = _solve(RADIUS_M)
    mirrored = _solve(-RADIUS_M)
    assert edge.omega_asteroid > 0.0, f"d = R spin {edge.omega_asteroid!r} not positive"
    assert mirrored.omega_asteroid == -edge.omega_asteroid, "d = -R spin not mirrored"


@pytest.mark.parametrize("offset", [0.0, -0.0])
def test_zero_offset_has_positive_zero_spin_in_python(offset: float) -> None:
    result = _solve(offset)
    assert result.omega_asteroid == 0.0, f"omega {result.omega_asteroid!r} not zero"
    assert math.copysign(1.0, result.omega_asteroid) == 1.0, "omega is negative zero"
    assert result.ke_rotational == 0.0, f"ke_rotational {result.ke_rotational!r}"


def test_zero_offset_has_positive_zero_spin_in_browser() -> None:
    signs = _node_eval(
        "[0, -0].map(d=>{const s=L.jumpKinematics({mass_ratio:1e-5,impulse_ns:0.5,"
        f"force_line_offset_m:d,radius_m:{RADIUS_M},density_kg_m3:{DENSITY_KG_M3}}});"
        "return [Object.is(s.omega_asteroid, 0), s.ke_rotational];})"
    )
    assert signs == [[True, 0], [True, 0]], f"browser zero-offset spin: {signs!r}"


@pytest.mark.parametrize("offset", [1e-6, 2.5, 7.5, RADIUS_M])
@pytest.mark.parametrize(("ratio", "impulse"), [(1e-5, 0.5), (1e-3, 40.0)])
def test_negative_offset_mirrors_spin_and_energy(
    offset: float, ratio: float, impulse: float
) -> None:
    plus = _solve(offset, impulse=impulse, ratio=ratio)
    minus = _solve(-offset, impulse=impulse, ratio=ratio)
    assert minus.omega_asteroid == -plus.omega_asteroid, (
        f"omega(-d)={minus.omega_asteroid!r} vs -omega(+d)={-plus.omega_asteroid!r}"
    )
    assert math.isclose(
        minus.ke_rotational, plus.ke_rotational, rel_tol=1e-15, abs_tol=1e-15
    ), f"ke_rotational {minus.ke_rotational!r} vs {plus.ke_rotational!r}"


@pytest.mark.parametrize("case", GRID)
def test_linear_momentum_residual_is_within_tolerance(case: dict) -> None:
    result = jump_kinematics(**case)
    residual = (
        result.jumper_mass_kg * result.v_jumper
        - result.asteroid_mass_kg * result.v_asteroid
    )
    bound = TOL * case["impulse_ns"]
    assert abs(residual) <= bound, f"momentum residual {residual!r} > {bound!r}"

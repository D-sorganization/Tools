"""Failing-first TDD suite for Tools#6383 tilt double-pendulum kernel."""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from shared.python.plane_tilts.tilt_double_pendulum_impact_kernel import (
    KernelDomainError,
    KernelStructureError,
    KernelTypeError,
    TiltPendulumParams,
    apply_impact_map,
    evaluate_energy,
    evaluate_rhs,
    step_kernel,
)

SRC_PATH = Path(__file__).resolve().parents[4] / (
    "src/shared/python/plane_tilts/tilt_double_pendulum_impact_kernel.py"
)


def _base_params(gamma_deg: float = 0.0) -> TiltPendulumParams:
    raw = {"m1_kg": 2.0, "m2_kg": 1.0, "l1_m": 1.0, "l2_m": 1.0, "gamma_deg": gamma_deg}
    return TiltPendulumParams.from_spec_boundary(raw)


def test_zero_tilt_reduces_to_standard_double_pendulum() -> None:
    prm = _base_params(0.0)
    state = (0.4, -0.3, 0.7, -1.1)
    d1, d2, a1, a2 = evaluate_rhs(prm, state)
    e0 = evaluate_energy(prm, state)
    delta = 0.7
    det_m = 3.0 - math.cos(delta) ** 2
    r1 = -math.sin(delta) * (-1.1) ** 2 - 9.80665 * 3.0 * math.sin(0.4)
    r2 = math.sin(delta) * (0.7) ** 2 - 9.80665 * 1.0 * math.sin(-0.3)
    assert (d1, d2) == (0.7, -1.1)
    assert math.isclose(a1, (r1 - math.cos(delta) * r2) / det_m, abs_tol=1e-12)
    assert math.isclose(a2, (3.0 * r2 - math.cos(delta) * r1) / det_m, abs_tol=1e-12)
    assert e0.g_lat_m_s2 == 0.0 and e0.out_of_plane_moment_nm == 0.0


@pytest.mark.parametrize("method,tol", [("rk4", 1e-9), ("symplectic_midpoint", 5e-6)])
def test_energy_drift_bound_and_extreme_90deg_noether_limit(
    method: str, tol: float
) -> None:
    prm = _base_params(30.0)
    s = (0.6, -0.4, 0.2, -0.3)
    e_init = evaluate_energy(prm, s).total_j
    max_rel_drift = 0.0
    for _ in range(500):
        s = step_kernel(prm, s, 1e-3, method=method)
        drift = abs(evaluate_energy(prm, s).total_j - e_init) / e_init
        max_rel_drift = max(max_rel_drift, drift)
    assert max_rel_drift <= tol
    horiz = _base_params(90.0)
    sh = (0.5, -0.8, 1.2, -0.9)
    eh0 = evaluate_energy(horiz, sh)
    assert eh0.g_eff_m_s2 == 0.0 and eh0.potential_j == 0.0
    for _ in range(200):
        sh = step_kernel(horiz, sh, 1e-3, method="rk4")
    eh1 = evaluate_energy(horiz, sh)
    assert math.isclose(
        eh1.pivot_ang_momentum_nms, eh0.pivot_ang_momentum_nms, abs_tol=1e-11
    )


def test_impact_map_elastic_vs_inelastic_and_momentum_conservation() -> None:
    prm = _base_params(30.0)
    state = (0.0, 0.0, 1.0, 5.0)
    el = apply_impact_map(prm, state, restitution=1.0, mode="internal_latch")
    assert math.isclose(el.post_state[2], 11.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(el.post_state[3], -1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(
        el.post_pivot_momentum_nms, el.pre_pivot_momentum_nms, abs_tol=1e-12
    )
    assert el.delta_energy_j == 0.0 and math.copysign(1.0, el.delta_energy_j) > 0.0
    inel = apply_impact_map(prm, state, restitution=0.0, mode="internal_latch")
    assert math.isclose(inel.post_state[2], 7.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(inel.post_state[3], 7.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(inel.post_pivot_momentum_nms, 14.0, abs_tol=1e-12)
    assert math.isclose(inel.delta_energy_j, -8.0 / 3.0, abs_tol=1e-12)
    ext = apply_impact_map(prm, state, restitution=1.0, mode="distal_stop")
    assert math.isclose(ext.normal_impulse, 12.0, abs_tol=1e-12)
    assert math.isclose(ext.out_of_plane_impulse, 6.0, abs_tol=1e-12)
    assert math.isclose(
        ext.post_pivot_momentum_nms - ext.pre_pivot_momentum_nms, -24.0, abs_tol=1e-12
    )
    # Verdict recomputes from states; a forged delta disagrees with it.
    res = apply_impact_map(prm, (0.3, -0.2, 1.0, 5.0), restitution=0.5)
    recomputed = (
        evaluate_energy(prm, res.post_state).total_j
        - evaluate_energy(prm, res.pre_state).total_j
    )
    assert math.isclose(res.delta_energy_j, recomputed, abs_tol=1e-9)
    forged = replace(res, delta_energy_j=res.delta_energy_j + 1.0)
    assert not math.isclose(forged.delta_energy_j, recomputed, abs_tol=1e-9)


def test_dbc_invalid_inputs_cyclic_params_and_python_o_safety() -> None:
    with pytest.raises(KernelTypeError):
        TiltPendulumParams(True, 1.0, 1.0, 1.0)
    for bad in (float("nan"), float("inf"), float("-inf"), 10**400, 1e160):
        with pytest.raises(KernelDomainError):
            TiltPendulumParams(1.0, bad, 1.0, 1.0)
    for bad_dim in (0.0, -0.5):
        with pytest.raises(KernelDomainError):
            TiltPendulumParams(bad_dim, 1.0, 1.0, 1.0)
    with pytest.raises(KernelDomainError):
        _base_params(90.001)
    with pytest.raises(KernelDomainError):
        apply_impact_map(_base_params(0.0), (0.0, 0.0, 1.0, 5.0), restitution=1.05)
    with pytest.raises(KernelDomainError):
        apply_impact_map(_base_params(0.0), (0.0, 0.0, 5.0, 1.0), restitution=0.8)
    with pytest.raises(KernelDomainError):
        step_kernel(_base_params(0.0), (0.0, 0.0, 0.0, 0.0), 0.0)
    with pytest.raises(KernelTypeError):
        evaluate_rhs(_base_params(0.0), (True, 0.0, 0.0, 0.0))
    cyclic: dict[str, object] = {"m1_kg": 1.0, "m2_kg": 1.0, "l1_m": 1.0, "l2_m": 1.0}
    cyclic["nested"] = cyclic
    with pytest.raises(KernelStructureError):
        TiltPendulumParams.from_spec_boundary(cyclic)
    tree = ast.parse(SRC_PATH.read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    probe = (
        "from shared.python.plane_tilts.tilt_double_pendulum_impact_kernel "
        "import KernelTypeError, TiltPendulumParams\n"
        "try:\n    TiltPendulumParams(False, 1.0, 1.0, 1.0)\n"
        "except KernelTypeError:\n    raise SystemExit(0)\nraise SystemExit(1)\n"
    )
    out = subprocess.run(
        [sys.executable, "-O", "-c", probe], cwd=str(SRC_PATH.parents[3]), check=False
    )
    assert out.returncode == 0

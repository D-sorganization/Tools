"""Failing-first TDD suite for Tools#6383 tilt double-pendulum kernel."""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from shared.python.plane_tilts.tilt_double_pendulum_impact_kernel import (
    ImpactMode,
    KernelDomainError,
    KernelStructureError,
    KernelTypeError,
    StepperKind,
    TiltPendulumParams,
    apply_impact_map,
    evaluate_energy,
    evaluate_rhs,
    step_kernel,
)

SRC_PATH = Path(__file__).resolve().parents[4] / (
    "src/shared/python/plane_tilts/tilt_double_pendulum_impact_kernel.py"
)

# Relative tolerance for closed-form physics identities (float64 round-off only).
_PHYS = 1e-12


def _base_params(gamma_deg: float = 0.0) -> TiltPendulumParams:
    raw = {"m1_kg": 2.0, "m2_kg": 1.0, "l1_m": 1.0, "l2_m": 1.0, "gamma_deg": gamma_deg}
    return TiltPendulumParams.from_spec_boundary(raw)


def _tilted_params(gamma_rad: float) -> TiltPendulumParams:
    return TiltPendulumParams(2.0, 1.0, 1.0, 1.0, gamma_rad)


def _unvalidated_params(**overrides: float) -> TiltPendulumParams:
    """Build a real ``TiltPendulumParams`` that skipped ``__post_init__``."""
    forged = TiltPendulumParams.__new__(TiltPendulumParams)
    defaults = {
        "m1_kg": 2.0,
        "m2_kg": 1.0,
        "l1_m": 1.0,
        "l2_m": 1.0,
        "gamma_rad": 0.0,
        "g_m_s2": 9.80665,
    }
    for name, value in {**defaults, **overrides}.items():
        object.__setattr__(forged, name, value)
    return forged


class _LookAlikeParams:
    """Duck-typed stand-in exposing the same attributes with no validation."""

    def __init__(self, **overrides: float) -> None:
        values = {
            "m1_kg": 2.0,
            "m2_kg": 1.0,
            "l1_m": 1.0,
            "l2_m": 1.0,
            "gamma_rad": 0.0,
            "g_m_s2": 9.80665,
        }
        for name, value in {**values, **overrides}.items():
            setattr(self, name, value)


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
    method: StepperKind, tol: float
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
    # The in-plane generalized impulse is what Δp = -Jᵀ·imp applies; the world
    # stop normal carries it scaled by 1/cos(γ), reacting sin(γ)/cos(γ) out of plane.
    in_plane = 12.0
    cos_g = math.cos(math.radians(30.0))
    assert math.isclose(ext.in_plane_impulse, in_plane, rel_tol=_PHYS)
    assert math.isclose(ext.normal_impulse, in_plane / cos_g, rel_tol=_PHYS)
    assert math.isclose(
        ext.out_of_plane_impulse, in_plane * math.tan(math.radians(30.0)), rel_tol=_PHYS
    )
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


def _canonical_momenta(
    p: TiltPendulumParams, s: tuple[float, float, float, float]
) -> tuple[float, float]:
    m11 = (p.m1_kg + p.m2_kg) * p.l1_m**2
    m12 = p.m2_kg * p.l1_m * p.l2_m * math.cos(s[0] - s[1])
    m22 = p.m2_kg * p.l2_m**2
    return (m11 * s[2] + m12 * s[3], m12 * s[2] + m22 * s[3])


def _impact_jacobian(
    mode: ImpactMode, p: TiltPendulumParams, s: tuple[float, float, float, float]
) -> tuple[float, float]:
    if mode == "internal_latch":
        return (-1.0, 1.0)
    return (p.l1_m * math.cos(s[0] - s[1]), p.l2_m)


@pytest.mark.parametrize(
    "args",
    [
        (1e110, 1e110, 1e110, 1e110),
        (1e60, 1e60, 1e60, 1e60),
        (1e-80, 1e-80, 1e-80, 1e-80),
        (1e-16, 10.0, 1.0, 1.0),
    ],
)
def test_p0_1_float64_extremes_are_outside_the_admitted_param_band(
    args: tuple[float, float, float, float],
) -> None:
    """Overflow-prone SI values must fail ingress, never reach the kernel."""
    with pytest.raises(KernelDomainError):
        TiltPendulumParams(*args)


def test_p0_1_state_rate_bound_applies_at_every_public_ingress() -> None:
    prm = _base_params(0.0)
    for fast in (1e5, -1e5, 1e150):
        with pytest.raises(KernelDomainError):
            evaluate_rhs(prm, (0.1, -0.2, fast, 1.0))
        with pytest.raises(KernelDomainError):
            evaluate_energy(prm, (0.1, -0.2, 1.0, fast))
        with pytest.raises(KernelDomainError):
            step_kernel(prm, (0.1, -0.2, fast, 1.0), 1e-3)
        with pytest.raises(KernelDomainError):
            apply_impact_map(prm, (0.0, 0.0, 1.0, fast), 0.5, mode="distal_stop")


def test_p0_1_collinear_extreme_mass_ratio_keeps_the_mass_matrix_invertible() -> None:
    """det M = m2 L1² L2² (m1 + m2 sin²Δ) > 0 when collinear: no ZeroDivisionError."""
    stiff = TiltPendulumParams(1e-6, 1e4, 1.0, 1.0)
    soft = TiltPendulumParams(1e-6, 1e-6, 1e-4, 1e-4)
    for prm, pose in ((stiff, (0.5, 0.5, 0.1, 0.2)), (soft, (0.0, 0.0, 1.0, 2.0))):
        assert all(math.isfinite(v) for v in evaluate_rhs(prm, pose))
        res = apply_impact_map(prm, pose, 0.5, mode="distal_stop")
        assert all(
            math.isfinite(v)
            for v in (res.normal_impulse, res.in_plane_impulse, res.delta_energy_j)
        )
    # m1/m2 = 1e-10 collapses m1 + m2 to m2, so a naive m11*m22 - m12**2 loses
    # its leading digits at delta = 0; every admitted collinear pose must still
    # return finite accelerations and a finite latch impulse.
    for delta in (0.0, math.pi, 1e-8):
        pose = (0.5 + delta, 0.5, -0.4, 0.3)
        assert all(math.isfinite(v) for v in evaluate_rhs(stiff, pose))
        latched = apply_impact_map(stiff, pose, 0.9, mode="internal_latch")
        assert math.isfinite(latched.normal_impulse) and latched.normal_impulse > 0.0


def test_p0_1_distal_stop_effective_mass_is_exact_at_the_cancellation_corner() -> None:
    """W = J M^-1 J^T = 1/m2 for the distal stop, even at m1/m2 = 1e-10 collinear."""
    prm = TiltPendulumParams(1e-6, 1e4, 1.0, 1.0)
    pre, e = (0.5, 0.5, 1.0, 2.0), 0.5
    res = apply_impact_map(prm, pre, e, mode="distal_stop")
    vn = math.cos(0.0) * pre[2] + prm.l2_m * pre[3]
    assert math.isclose(res.in_plane_impulse, (1 + e) * vn * prm.m2_kg, rel_tol=_PHYS)
    assert math.isclose(
        res.post_state[3],
        pre[3] - res.in_plane_impulse / (prm.m2_kg * prm.l2_m),
        rel_tol=_PHYS,
    )
    assert math.isclose(
        res.delta_energy_j, -(1 - e**2) / 2 * vn**2 * prm.m2_kg, rel_tol=_PHYS
    )


def test_p0_1_kernel_never_emits_non_finite_results() -> None:
    """Even a params object that escaped __post_init__ cannot leak inf/NaN egress."""
    forged = _unvalidated_params(m1_kg=1e110, m2_kg=1e110, l1_m=1e110, l2_m=1e110)
    with pytest.raises(KernelDomainError):
        evaluate_rhs(forged, (0.3, -0.2, 1.0, 2.0))
    with pytest.raises(KernelDomainError):
        evaluate_energy(forged, (0.3, -0.2, 1.0, 2.0))
    with pytest.raises(KernelDomainError):
        apply_impact_map(forged, (0.3, -0.2, 1.0, 5.0), 0.5, mode="internal_latch")


def test_p0_1_public_ingress_requires_the_validated_params_type() -> None:
    lookalike: Any = _LookAlikeParams(m1_kg=-3.0, l2_m=float("nan"))
    for call in (
        lambda: evaluate_rhs(lookalike, (0.3, -0.2, 1.0, 2.0)),
        lambda: evaluate_energy(lookalike, (0.3, -0.2, 1.0, 2.0)),
        lambda: step_kernel(lookalike, (0.3, -0.2, 1.0, 2.0), 1e-3),
        lambda: apply_impact_map(lookalike, (0.3, -0.2, 1.0, 5.0), 0.5),
    ):
        with pytest.raises(KernelTypeError):
            call()


@pytest.mark.parametrize("mode", ["internal_latch", "distal_stop"])
@pytest.mark.parametrize("gamma_deg", [0.0, 20.0, 60.0, 89.0])
def test_p0_2_reported_in_plane_impulse_is_the_impulse_applied(
    mode: ImpactMode, gamma_deg: float
) -> None:
    """Δp = -Jᵀ·imp and ΔE must both follow the reported in-plane impulse."""
    prm = _base_params(gamma_deg)
    pre = (0.3, -0.2, 1.0, 5.0)
    e = 0.5
    res = apply_impact_map(prm, pre, e, mode=mode)
    jac = _impact_jacobian(mode, prm, pre)
    p_pre = _canonical_momenta(prm, res.pre_state)
    p_post = _canonical_momenta(prm, res.post_state)
    assert math.isclose(
        p_post[0] - p_pre[0],
        -jac[0] * res.in_plane_impulse,
        rel_tol=_PHYS,
        abs_tol=_PHYS,
    )
    assert math.isclose(
        p_post[1] - p_pre[1],
        -jac[1] * res.in_plane_impulse,
        rel_tol=_PHYS,
        abs_tol=_PHYS,
    )
    energy_gap = (
        evaluate_energy(prm, res.post_state).total_j
        - evaluate_energy(prm, res.pre_state).total_j
    )
    assert math.isclose(res.delta_energy_j, energy_gap, rel_tol=_PHYS, abs_tol=1e-12)


@pytest.mark.parametrize("gamma_deg", [0.0, 30.0, 80.0])
def test_p0_2_internal_latch_is_an_in_plane_angular_impulse(gamma_deg: float) -> None:
    """A latch is internal: full impulse in plane, zero out-of-plane reaction."""
    prm = _base_params(gamma_deg)
    res = apply_impact_map(prm, (0.3, -0.2, 1.0, 5.0), 0.75, mode="internal_latch")
    assert math.isclose(res.in_plane_impulse, res.normal_impulse, rel_tol=_PHYS)
    assert res.out_of_plane_impulse == 0.0
    assert math.isclose(
        res.post_pivot_momentum_nms, res.pre_pivot_momentum_nms, abs_tol=1e-12
    )


@pytest.mark.parametrize("gamma_deg", [0.0, 25.0, 70.0])
def test_p0_2_distal_stop_world_normal_decomposition(gamma_deg: float) -> None:
    """The world stop normal carries the in-plane impulse scaled by 1/cos γ."""
    prm = _base_params(gamma_deg)
    res = apply_impact_map(prm, (0.3, -0.2, 1.0, 5.0), 1.0, mode="distal_stop")
    gamma = math.radians(gamma_deg)
    assert math.isclose(
        res.normal_impulse * math.cos(gamma), res.in_plane_impulse, rel_tol=_PHYS
    )
    assert math.isclose(
        res.normal_impulse * math.sin(gamma),
        res.out_of_plane_impulse,
        rel_tol=_PHYS,
        abs_tol=1e-12,
    )
    assert math.isclose(
        res.normal_impulse**2,
        res.in_plane_impulse**2 + res.out_of_plane_impulse**2,
        rel_tol=_PHYS,
    )
    assert res.normal_impulse > 0.0 and res.in_plane_impulse > 0.0


@pytest.mark.parametrize("gamma_rad", [math.pi / 2, -math.pi / 2, math.pi / 2 + 1e-15])
def test_p0_2_distal_stop_rejects_the_degenerate_horizon(gamma_rad: float) -> None:
    """At |γ| = π/2 the stop normal leaves the plane, so the map must reject."""
    with pytest.raises(KernelDomainError):
        apply_impact_map(
            _tilted_params(gamma_rad), (0.0, 0.0, 1.0, 5.0), 1.0, mode="distal_stop"
        )


def test_p0_2_cos_snap_is_exact_at_and_beyond_the_horizon() -> None:
    """cos(π/2) snaps to zero: no 6.12e-17·imp leak, no negative in-plane impulse."""
    for gamma in (math.pi / 2, math.pi / 2 + 1e-15, -(math.pi / 2) - 1e-15):
        res = apply_impact_map(
            _tilted_params(gamma), (0.0, 0.0, 1.0, 5.0), 1.0, mode="internal_latch"
        )
        assert res.out_of_plane_impulse == 0.0
        assert res.in_plane_impulse == res.normal_impulse > 0.0
        assert res.pre_pivot_momentum_nms == res.post_pivot_momentum_nms

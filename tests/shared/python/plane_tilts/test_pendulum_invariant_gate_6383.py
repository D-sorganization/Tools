"""Adversarial invariant gate for the tilt-coupled double pendulum (#6383)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from shared.python.plane_tilts.pendulum_invariant_gate import (
    PendulumGateParams,
    PendulumInvariantError,
    PendulumState,
    audit_energy_conservation,
    canonicalize_scalar,
    diagnose_mass_matrix,
    hamiltonian_energy_j,
    rk4_step_tilt_pendulum,
)

pytestmark = pytest.mark.unit


def _nominal_params(**overrides: object) -> PendulumGateParams:
    cfg: dict[str, object] = {
        "l1_m": 0.55,
        "l2_m": 0.65,
        "lc1_m": 0.275,
        "lc2_m": 0.325,
        "m1_kg": 1.20,
        "m2_kg": 0.20,
        "ic1_kg_m2": 0.030,
        "ic2_kg_m2": 0.007,
        "gravity_m_s2": 9.80665,
    }
    cfg.update(overrides)
    return PendulumGateParams(**cfg)  # type: ignore[arg-type]


def test_rejects_bool_nan_inf_and_nonreal_pre_coercion() -> None:
    with pytest.raises(PendulumInvariantError, match="BOOL_NOT_ALLOWED"):
        _nominal_params(m1_kg=True)
    with pytest.raises(PendulumInvariantError, match="BOOL_NOT_ALLOWED"):
        _nominal_params(l1_m=np.bool_(False))
    with pytest.raises(PendulumInvariantError, match="NON_FINITE_SCALAR"):
        _nominal_params(gravity_m_s2=float("nan"))
    with pytest.raises(PendulumInvariantError, match="NON_FINITE_SCALAR"):
        PendulumState(float("inf"), 0.0, 0.0, 0.0)
    with pytest.raises(PendulumInvariantError, match="NON_FINITE_SCALAR"):
        PendulumState(0.0, float("-inf"), 0.0, 0.0)
    with pytest.raises(PendulumInvariantError, match="TYPE_NOT_REAL"):
        PendulumState("0.1", 0.0, 0.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(PendulumInvariantError, match="PARAM_OUT_OF_DOMAIN"):
        _nominal_params(lc1_m=0.6)


@pytest.mark.parametrize(
    ("tilt_rad", "state", "rel_tol"),
    [
        (0.0, PendulumState(0.4, -0.3, 0.0, 0.0), 1e-8),
        (0.15, PendulumState(0.4, -0.3, 0.5, -0.4), 1e-8),
        (1.25, PendulumState(2.2, -1.8, 1.0, -1.5), 1e-7),
        (math.pi / 2.0, PendulumState(0.5, -0.7, 2.0, -1.5), 1e-9),
        (-math.pi / 2.0, PendulumState(-0.5, 0.7, -2.0, 1.5), 1e-9),
    ],
)
def test_rk4_energy_conservation_across_tilt_regimes(
    tilt_rad: float, state: PendulumState, rel_tol: float
) -> None:
    report = audit_energy_conservation(
        _nominal_params(),
        initial_state=state,
        tilt_rad=tilt_rad,
        dt_s=1e-4,
        n_steps=20_000,
        max_rel_drift_tol=rel_tol,
    )
    assert report.passed is True
    assert report.steps_evaluated == 20_000
    assert report.max_rel_drift <= rel_tol
    assert math.isfinite(report.final_energy_j)
    assert report.min_mass_det > 1e-12
    assert 1.0 <= report.max_cond_number <= 1e8


def test_horizontal_plane_has_zero_potential() -> None:
    params = _nominal_params()
    state = PendulumState(1.0, -0.5, 0.0, 0.0)
    energy = hamiltonian_energy_j(params, state, tilt_rad=math.pi / 2.0)
    assert energy == 0.0 and math.copysign(1.0, energy) > 0.0
    assert hamiltonian_energy_j(params, state, tilt_rad=0.0) > 0.0


def test_negative_zero_canonicalized_across_state_and_energy() -> None:
    zero = canonicalize_scalar(-0.0)
    assert zero == 0.0 and math.copysign(1.0, zero) > 0.0

    state = PendulumState(-0.0, -0.0, -0.0, -0.0)
    for field in (
        state.theta1_rad,
        state.theta2_rad,
        state.omega1_rad_s,
        state.omega2_rad_s,
    ):
        assert field == 0.0 and math.copysign(1.0, field) > 0.0

    h0 = hamiltonian_energy_j(_nominal_params(), state, tilt_rad=math.pi / 2.0)
    assert h0 == 0.0 and math.copysign(1.0, h0) > 0.0


def test_mass_matrix_diagnostics_are_spd_and_canonical() -> None:
    diag = diagnose_mass_matrix(_nominal_params(), delta_theta_rad=0.7)
    assert diag.det_kg2_m4 > 1e-12
    assert 0.0 < diag.lambda_min <= diag.lambda_max
    assert diag.cond_number == pytest.approx(diag.lambda_max / diag.lambda_min)


def test_extreme_angles_cfl_and_mass_matrix_singularity_fail_closed() -> None:
    params = _nominal_params()
    with pytest.raises(PendulumInvariantError, match="TILT_OUT_OF_DOMAIN"):
        hamiltonian_energy_j(
            params,
            PendulumState(0.1, 0.1, 0.0, 0.0),
            tilt_rad=math.pi / 2.0 + 1e-6,
        )
    with pytest.raises(PendulumInvariantError, match="ANGLE_OUT_OF_DOMAIN"):
        PendulumState(2.0 * math.pi + 1e-3, 0.0, 0.0, 0.0)
    with pytest.raises(PendulumInvariantError, match="RATE_OUT_OF_DOMAIN"):
        PendulumState(0.0, 0.0, 200.1, 0.0)
    with pytest.raises(PendulumInvariantError, match="CFL_STEP_EXCEEDED"):
        rk4_step_tilt_pendulum(
            params, PendulumState(0.1, 0.1, 50.0, 0.0), tilt_rad=0.0, dt_s=0.01
        )
    with pytest.raises(PendulumInvariantError, match="STEP_OUT_OF_DOMAIN"):
        rk4_step_tilt_pendulum(
            params, PendulumState(0.1, 0.1, 0.0, 0.0), tilt_rad=0.0, dt_s=0.0
        )

    near_singular = _nominal_params(
        m1_kg=1e-11, m2_kg=1e-11, ic1_kg_m2=0.0, ic2_kg_m2=0.0
    )
    with pytest.raises(PendulumInvariantError, match="MASS_MATRIX_SINGULAR"):
        diagnose_mass_matrix(near_singular, delta_theta_rad=0.0)


def test_drift_gate_fails_closed_on_dissipative_stepper() -> None:
    params = _nominal_params()

    def _leaky_stepper(
        p: PendulumGateParams, s: PendulumState, tilt: float, dt: float
    ) -> PendulumState:
        nxt = rk4_step_tilt_pendulum(p, s, tilt, dt)
        return PendulumState(
            nxt.theta1_rad,
            nxt.theta2_rad,
            nxt.omega1_rad_s * 0.999,
            nxt.omega2_rad_s * 0.999,
        )

    with pytest.raises(PendulumInvariantError, match="HAMILTONIAN_DRIFT_EXCEEDED"):
        audit_energy_conservation(
            params,
            initial_state=PendulumState(0.5, -0.4, 1.0, -0.8),
            tilt_rad=0.25,
            dt_s=1e-3,
            n_steps=200,
            max_rel_drift_tol=1e-6,
            stepper=_leaky_stepper,
        )


def test_audit_rejects_out_of_domain_controls() -> None:
    params = _nominal_params()
    state = PendulumState(0.1, 0.0, 0.0, 0.0)
    with pytest.raises(PendulumInvariantError, match="STEP_COUNT_OUT_OF_DOMAIN"):
        audit_energy_conservation(
            params,
            initial_state=state,
            tilt_rad=0.0,
            dt_s=1e-3,
            n_steps=0,
            max_rel_drift_tol=1e-6,
        )
    with pytest.raises(PendulumInvariantError, match="TOLERANCE_OUT_OF_DOMAIN"):
        audit_energy_conservation(
            params,
            initial_state=state,
            tilt_rad=0.0,
            dt_s=1e-3,
            n_steps=10,
            max_rel_drift_tol=1e-2,
        )


def _ill_conditioned_params() -> PendulumGateParams:
    """det(M) ~ 1e-3 (> 1e-12) but cond(M) ~ 1e15 (> 1e8)."""
    return _nominal_params(
        l1_m=1.0,
        l2_m=1.0,
        lc1_m=1.0,
        lc2_m=1e-3,
        m1_kg=1e6,
        m2_kg=1e-3,
        ic1_kg_m2=0.0,
        ic2_kg_m2=0.0,
    )


def test_ill_conditioned_fixture_passes_the_determinant_guard_alone() -> None:
    params = _ill_conditioned_params()
    m11 = params.m1_kg * params.lc1_m**2 + params.m2_kg * params.l1_m**2
    m22 = params.m2_kg * params.lc2_m**2
    m12 = params.m2_kg * params.l1_m * params.lc2_m
    assert m11 * m22 - m12 * m12 > 1e-12
    with pytest.raises(
        PendulumInvariantError, match=r"MASS_MATRIX_SINGULAR: cond\(M\)"
    ):
        diagnose_mass_matrix(params, delta_theta_rad=0.0)


def test_rk4_step_rejects_cond_above_limit_when_det_is_healthy() -> None:
    with pytest.raises(
        PendulumInvariantError, match=r"MASS_MATRIX_SINGULAR: cond\(M\)"
    ):
        rk4_step_tilt_pendulum(
            _ill_conditioned_params(),
            PendulumState(0.1, 0.0, 0.0, 0.0),
            tilt_rad=0.0,
            dt_s=1e-4,
        )


def test_rhs_rejects_cond_above_limit_when_det_is_healthy() -> None:
    from shared.python.plane_tilts import pendulum_invariant_gate as gate

    with pytest.raises(
        PendulumInvariantError, match=r"MASS_MATRIX_SINGULAR: cond\(M\)"
    ):
        gate._rhs(_ill_conditioned_params(), 9.8, (0.1, 0.0, 0.0, 0.0))


@pytest.mark.parametrize(
    ("dt_s", "state", "code"),
    [
        (0.0, PendulumState(0.1, 0.0, 0.0, 0.0), "STEP_OUT_OF_DOMAIN"),
        (-1e-3, PendulumState(0.1, 0.0, 0.0, 0.0), "STEP_OUT_OF_DOMAIN"),
        (0.5, PendulumState(0.1, 0.0, 0.0, 0.0), "STEP_OUT_OF_DOMAIN"),
        (float("nan"), PendulumState(0.1, 0.0, 0.0, 0.0), "NON_FINITE_SCALAR"),
        (True, PendulumState(0.1, 0.0, 0.0, 0.0), "BOOL_NOT_ALLOWED"),
        (0.01, PendulumState(0.1, 0.0, 100.0, 0.0), "CFL_STEP_EXCEEDED"),
    ],
)
def test_audit_validates_dt_and_cfl_with_an_injected_stepper(
    dt_s: float, state: PendulumState, code: str
) -> None:
    calls: list[int] = []

    def _identity(
        p: PendulumGateParams, s: PendulumState, tilt: float, dt: float
    ) -> PendulumState:
        calls.append(1)
        return s

    with pytest.raises(PendulumInvariantError, match=code):
        audit_energy_conservation(
            _nominal_params(),
            initial_state=state,
            tilt_rad=0.0,
            dt_s=dt_s,
            n_steps=3,
            max_rel_drift_tol=1e-6,
            stepper=_identity,
        )
    assert calls == [], "the injected stepper must not run on an invalid dt_s"


def test_guards_survive_python_dash_o() -> None:
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    src = Path(__file__).resolve().parents[4] / "src"
    code = textwrap.dedent(
        """
        from shared.python.plane_tilts.pendulum_invariant_gate import *
        p = PendulumGateParams(1.0, 1.0, 1.0, 1e-3, 1e6, 1e-3, 0.0, 0.0)
        s = PendulumState(0.1, 0.0, 0.0, 0.0)
        for call in (
            lambda: rk4_step_tilt_pendulum(p, s, 0.0, 1e-4),
            lambda: audit_energy_conservation(
                PendulumGateParams(0.55, 0.65, 0.275, 0.325, 1.2, 0.2, 0.03, 0.007),
                initial_state=s, tilt_rad=0.0, dt_s=0.5, n_steps=1,
                max_rel_drift_tol=1e-6, stepper=lambda p_, s_, t_, d_: s_),
        ):
            try:
                call()
            except PendulumInvariantError as exc:
                print(exc.code)
            else:
                raise SystemExit("guard missing under -O")
        """
    )
    out = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=src,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["MASS_MATRIX_SINGULAR", "STEP_OUT_OF_DOMAIN"]

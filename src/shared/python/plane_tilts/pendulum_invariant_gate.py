"""Energy-conservation and singularity gate for the tilt-coupled pendulum.

Model: a planar two-link pendulum swinging in a plane tilted by ``phi`` from
vertical, so in-plane gravity is ``g0 * cos(phi)``. ``theta1``/``theta2`` are
absolute link angles from the in-plane downward direction. With centroidal
inertias ``Ic`` and centre-of-mass offsets ``lc``::

    M11 = Ic1 + m1 lc1^2 + m2 L1^2      M22 = Ic2 + m2 lc2^2
    M12 = m2 L1 lc2 cos(theta1 - theta2)
    T   = 1/2 qdot^T M qdot
    V   = g0 cos(phi) [(m1 lc1 + m2 L1)(1 - cos theta1) + m2 lc2 (1 - cos theta2)]

Every guard is an explicit ``if ...: raise`` so ``python -O`` keeps them.
All quantities are SI float64. The module is pure: no I/O, RNG or clocks.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, fields

import numpy as np

from ._pendulum_potential import potential_energy_j

__all__ = [
    "InvariantGateReport",
    "MassMatrixDiagnostics",
    "PendulumGateParams",
    "PendulumInvariantError",
    "PendulumState",
    "audit_energy_conservation",
    "canonicalize_scalar",
    "diagnose_mass_matrix",
    "hamiltonian_energy_j",
    "rk4_step_tilt_pendulum",
]

_MAX_ANGLE_RAD = 2.0 * math.pi
_MAX_RATE_RAD_S = 200.0
_MAX_TILT_RAD = math.pi / 2.0
_MAX_DT_S = 0.05
_MAX_PHASE_STEP_RAD = 0.25
_MAX_STEPS = 200_000
_MAX_DRIFT_TOL = 1e-3
_MIN_MASS_DET_KG2_M4 = 1e-12
_MAX_COND_NUMBER = 1e8
_COS_SNAP = 1e-15  # cos(pi/2) leaves a 6.1e-17 residue in float64
_ENERGY_FLOOR_J = 1e-12


class PendulumInvariantError(ValueError):
    """A precondition, physical invariant or drift budget was violated."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def canonicalize_scalar(val: float) -> float:
    """Return ``val`` with IEEE-754 ``-0.0`` normalised to ``+0.0``."""
    return 0.0 if val == 0.0 else val


def _require_float64(name: str, val: object) -> float:
    """Coerce a real scalar to a finite, canonical float64 or raise."""
    if isinstance(val, (bool, np.bool_)):
        raise PendulumInvariantError("BOOL_NOT_ALLOWED", f"{name} must not be bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise PendulumInvariantError(
            "TYPE_NOT_REAL", f"{name} must be a real number, got {type(val).__name__}"
        )
    out = float(np.float64(val))
    if not math.isfinite(out):
        raise PendulumInvariantError("NON_FINITE_SCALAR", f"{name}={out} not finite")
    return canonicalize_scalar(out)


def _require_within(code: str, name: str, val: float, limit: float) -> None:
    if abs(val) > limit:
        raise PendulumInvariantError(code, f"|{name}|={abs(val)} exceeds {limit}")


def _coerce_fields(obj: object) -> None:
    """Validate and canonicalise every float field of a frozen dataclass."""
    for field in fields(obj):  # type: ignore[arg-type]
        coerced = _require_float64(field.name, getattr(obj, field.name))
        object.__setattr__(obj, field.name, coerced)


@dataclass(frozen=True, slots=True)
class PendulumGateParams:
    """Link geometry and inertia (SI). Centroidal inertias ``Ic`` may be 0.

    Preconditions: ``L1, L2, m1, m2, g0 > 0``; ``0 < lc_i <= L_i``;
    ``Ic_i >= 0``; pivot inertias ``Ic_i + m_i lc_i^2 > 0``.
    """

    l1_m: float
    l2_m: float
    lc1_m: float
    lc2_m: float
    m1_kg: float
    m2_kg: float
    ic1_kg_m2: float
    ic2_kg_m2: float
    gravity_m_s2: float = 9.80665

    def __post_init__(self) -> None:
        _coerce_fields(self)
        positive = ("l1_m", "l2_m", "m1_kg", "m2_kg", "gravity_m_s2")
        for name in positive:
            if getattr(self, name) <= 0.0:
                raise PendulumInvariantError("PARAM_OUT_OF_DOMAIN", f"{name} <= 0")
        if not (0.0 < self.lc1_m <= self.l1_m and 0.0 < self.lc2_m <= self.l2_m):
            raise PendulumInvariantError(
                "PARAM_OUT_OF_DOMAIN", "require 0 < lc_i <= L_i"
            )
        if self.ic1_kg_m2 < 0.0 or self.ic2_kg_m2 < 0.0:
            raise PendulumInvariantError("PARAM_OUT_OF_DOMAIN", "Ic_i must be >= 0")


@dataclass(frozen=True, slots=True)
class PendulumState:
    """Absolute link angles (rad) and rates (rad/s).

    Preconditions: ``|theta_i| <= 2 pi``; ``|omega_i| <= 200 rad/s``.
    """

    theta1_rad: float
    theta2_rad: float
    omega1_rad_s: float
    omega2_rad_s: float

    def __post_init__(self) -> None:
        _coerce_fields(self)
        for name in ("theta1_rad", "theta2_rad"):
            _require_within(
                "ANGLE_OUT_OF_DOMAIN", name, getattr(self, name), _MAX_ANGLE_RAD
            )
        for name in ("omega1_rad_s", "omega2_rad_s"):
            _require_within(
                "RATE_OUT_OF_DOMAIN", name, getattr(self, name), _MAX_RATE_RAD_S
            )


@dataclass(frozen=True, slots=True)
class MassMatrixDiagnostics:
    """Conditioning of the 2x2 mass matrix at one relative angle."""

    det_kg2_m4: float
    cond_number: float
    lambda_min: float
    lambda_max: float

    def __post_init__(self) -> None:
        _coerce_fields(self)


@dataclass(frozen=True, slots=True)
class InvariantGateReport:
    """Outcome of :func:`audit_energy_conservation` (only emitted on pass)."""

    initial_energy_j: float
    final_energy_j: float
    max_abs_drift_j: float
    max_rel_drift: float
    min_mass_det: float
    max_cond_number: float
    steps_evaluated: int
    passed: bool

    def __post_init__(self) -> None:
        # Only the six float fields; steps_evaluated/passed are int/bool.
        for field in fields(self)[:6]:
            coerced = _require_float64(field.name, getattr(self, field.name))
            object.__setattr__(self, field.name, coerced)


Stepper = Callable[[PendulumGateParams, PendulumState, float, float], PendulumState]


def _mass_matrix_entries(
    params: PendulumGateParams, delta_theta_rad: float
) -> tuple[float, float, float]:
    """Return ``(M11, M12, M22)`` for relative angle ``theta1 - theta2``."""
    m11 = (
        params.ic1_kg_m2
        + params.m1_kg * params.lc1_m**2
        + params.m2_kg * params.l1_m**2
    )
    m22 = params.ic2_kg_m2 + params.m2_kg * params.lc2_m**2
    m12 = params.m2_kg * params.l1_m * params.lc2_m * math.cos(delta_theta_rad)
    return m11, m12, m22


def _effective_gravity(params: PendulumGateParams, tilt_rad: float) -> float:
    tilt = _require_float64("tilt_rad", tilt_rad)
    _require_within("TILT_OUT_OF_DOMAIN", "tilt_rad", tilt, _MAX_TILT_RAD)
    cos_tilt = math.cos(tilt)
    if abs(cos_tilt) <= _COS_SNAP:
        return 0.0
    return params.gravity_m_s2 * cos_tilt


def _checked_conditioning(
    m11: float, m12: float, m22: float
) -> tuple[float, float, float, float]:
    """Return ``(det, lambda_min, lambda_max, cond)`` or raise on singularity.

    The single guard shared by diagnostics, the right-hand side and the stepper:
    ``det > 1e-12`` and ``cond <= 1e8``. Explicit raises survive ``python -O``.
    """
    det = m11 * m22 - m12 * m12
    half_trace = 0.5 * (m11 + m22)
    spread = math.hypot(0.5 * (m11 - m22), m12)
    lam_max = half_trace + spread
    lam_min = det / lam_max if lam_max > 0.0 else 0.0  # stable for tiny lam_min
    if det <= _MIN_MASS_DET_KG2_M4 or lam_min <= 0.0:
        raise PendulumInvariantError("MASS_MATRIX_SINGULAR", f"det(M)={det:.3e}")
    cond = lam_max / lam_min
    if cond > _MAX_COND_NUMBER:
        raise PendulumInvariantError("MASS_MATRIX_SINGULAR", f"cond(M)={cond:.3e}")
    return det, lam_min, lam_max, cond


def diagnose_mass_matrix(
    params: PendulumGateParams, delta_theta_rad: float
) -> MassMatrixDiagnostics:
    """Return SPD diagnostics; raise ``MASS_MATRIX_SINGULAR`` when degenerate.

    Postcondition: ``det > 1e-12 kg^2 m^4`` and ``lambda_max/lambda_min <= 1e8``.
    """
    m11, m12, m22 = _mass_matrix_entries(
        params, _require_float64("delta_theta_rad", delta_theta_rad)
    )
    det, lam_min, lam_max, cond = _checked_conditioning(m11, m12, m22)
    return MassMatrixDiagnostics(det, cond, lam_min, lam_max)


def _energy(
    params: PendulumGateParams, g_eff: float, y: tuple[float, float, float, float]
) -> float:
    th1, th2, w1, w2 = y
    m11, m12, m22 = _mass_matrix_entries(params, th1 - th2)
    kinetic = 0.5 * (m11 * w1 * w1 + 2.0 * m12 * w1 * w2 + m22 * w2 * w2)
    if g_eff == 0.0:
        return canonicalize_scalar(kinetic)
    arm1 = params.m1_kg * params.lc1_m + params.m2_kg * params.l1_m
    arm2 = params.m2_kg * params.lc2_m
    potential = potential_energy_j(g_eff, (arm1, arm2), (th1, th2))
    return canonicalize_scalar(kinetic + potential)


def _as_tuple(state: PendulumState) -> tuple[float, float, float, float]:
    return (state.theta1_rad, state.theta2_rad, state.omega1_rad_s, state.omega2_rad_s)


def hamiltonian_energy_j(
    params: PendulumGateParams, state: PendulumState, tilt_rad: float
) -> float:
    """Total energy ``T + V`` in J, with ``V = 0`` at the hanging equilibrium."""
    return _energy(params, _effective_gravity(params, tilt_rad), _as_tuple(state))


def _rhs(
    params: PendulumGateParams, g_eff: float, y: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Lagrangian equations of motion solved for angular accelerations."""
    th1, th2, w1, w2 = y
    delta = th1 - th2
    m11, m12, m22 = _mass_matrix_entries(params, delta)
    coupling = params.m2_kg * params.l1_m * params.lc2_m * math.sin(delta)
    arm1 = params.m1_kg * params.lc1_m + params.m2_kg * params.l1_m
    arm2 = params.m2_kg * params.lc2_m
    rhs1 = -coupling * w2 * w2 - g_eff * arm1 * math.sin(th1)
    rhs2 = coupling * w1 * w1 - g_eff * arm2 * math.sin(th2)
    det, _, _, _ = _checked_conditioning(m11, m12, m22)
    alpha1 = (m22 * rhs1 - m12 * rhs2) / det
    alpha2 = (m11 * rhs2 - m12 * rhs1) / det
    return (w1, w2, alpha1, alpha2)


def _axpy(
    y: tuple[float, float, float, float],
    scale: float,
    k: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (
        y[0] + scale * k[0],
        y[1] + scale * k[1],
        y[2] + scale * k[2],
        y[3] + scale * k[3],
    )


def _validated_dt(state: PendulumState, dt_s: float) -> float:
    dt = _require_float64("dt_s", dt_s)
    if not 0.0 < dt <= _MAX_DT_S:
        raise PendulumInvariantError(
            "STEP_OUT_OF_DOMAIN", f"dt_s={dt} not in (0, {_MAX_DT_S}]"
        )
    phase_step = dt * max(abs(state.omega1_rad_s), abs(state.omega2_rad_s))
    if phase_step > _MAX_PHASE_STEP_RAD:
        raise PendulumInvariantError(
            "CFL_STEP_EXCEEDED", f"dt*max|omega|={phase_step} > {_MAX_PHASE_STEP_RAD}"
        )
    return dt


def rk4_step_tilt_pendulum(
    params: PendulumGateParams, state: PendulumState, tilt_rad: float, dt_s: float
) -> PendulumState:
    """Advance one classical RK4 step; output angles are wrapped to [-pi, pi]."""
    g_eff = _effective_gravity(params, tilt_rad)
    dt = _validated_dt(state, dt_s)
    y = _as_tuple(state)
    k1 = _rhs(params, g_eff, y)
    k2 = _rhs(params, g_eff, _axpy(y, 0.5 * dt, k1))
    k3 = _rhs(params, g_eff, _axpy(y, 0.5 * dt, k2))
    k4 = _rhs(params, g_eff, _axpy(y, dt, k3))
    nxt = _axpy(_axpy(y, dt / 6.0, _axpy(k1, 1.0, k4)), dt / 3.0, _axpy(k2, 1.0, k3))
    return PendulumState(
        math.remainder(nxt[0], 2.0 * math.pi),
        math.remainder(nxt[1], 2.0 * math.pi),
        nxt[2],
        nxt[3],
    )


def _validate_audit_controls(n_steps: int, max_rel_drift_tol: float) -> float:
    if isinstance(n_steps, (bool, np.bool_)) or not isinstance(
        n_steps, (int, np.integer)
    ):
        raise PendulumInvariantError("TYPE_NOT_REAL", "n_steps must be an integer")
    if not 1 <= n_steps <= _MAX_STEPS:
        raise PendulumInvariantError(
            "STEP_COUNT_OUT_OF_DOMAIN", f"n_steps={n_steps} not in [1, {_MAX_STEPS}]"
        )
    tol = _require_float64("max_rel_drift_tol", max_rel_drift_tol)
    if not 0.0 < tol <= _MAX_DRIFT_TOL:
        raise PendulumInvariantError(
            "TOLERANCE_OUT_OF_DOMAIN", f"tol={tol} not in (0, {_MAX_DRIFT_TOL}]"
        )
    return tol


def audit_energy_conservation(
    params: PendulumGateParams,
    *,
    initial_state: PendulumState,
    tilt_rad: float,
    dt_s: float,
    n_steps: int,
    max_rel_drift_tol: float,
    stepper: Stepper | None = None,
) -> InvariantGateReport:
    """Integrate undamped and fail closed on Hamiltonian drift or singularity.

    Raises ``HAMILTONIAN_DRIFT_EXCEEDED`` as soon as
    ``|H_k - H_0| / max(|H_0|, 1e-12)`` exceeds ``max_rel_drift_tol``.
    Postcondition: the returned report has ``passed is True``.
    """
    tol = _validate_audit_controls(n_steps, max_rel_drift_tol)
    _validated_dt(initial_state, dt_s)  # fail closed before any injected stepper runs
    step = stepper if stepper is not None else rk4_step_tilt_pendulum
    h0 = hamiltonian_energy_j(params, initial_state, tilt_rad)
    scale = max(abs(h0), _ENERGY_FLOOR_J)
    state, energy, max_abs = initial_state, h0, 0.0
    diag = diagnose_mass_matrix(params, state.theta1_rad - state.theta2_rad)
    min_det, max_cond = diag.det_kg2_m4, diag.cond_number
    for k in range(1, int(n_steps) + 1):
        _validated_dt(state, dt_s)  # CFL against the current state, any stepper
        state = step(params, state, tilt_rad, dt_s)
        diag = diagnose_mass_matrix(params, state.theta1_rad - state.theta2_rad)
        min_det = min(min_det, diag.det_kg2_m4)
        max_cond = max(max_cond, diag.cond_number)
        energy = hamiltonian_energy_j(params, state, tilt_rad)
        max_abs = max(max_abs, abs(energy - h0))
        if max_abs / scale > tol:
            raise PendulumInvariantError(
                "HAMILTONIAN_DRIFT_EXCEEDED",
                f"step {k}: rel drift {max_abs / scale:.3e} > {tol:.3e}",
            )
    return InvariantGateReport(
        h0, energy, max_abs, max_abs / scale, min_det, max_cond, int(n_steps), True
    )

"""Canonical planar bilateral-link RATTLE solver for the Falling-Chain Lab.

Slice 1 of Tools#6559 (Panel ``th_2db7a57432f0``). A chain of point masses
``m_i`` at planar positions ``q_i`` is joined by rigid links of length ``d_i``
through the bilateral constraint ``C_i = 0.5 * (||q_{i+1} - q_i||^2 - d_i^2)``,
optionally with fixed-coordinate (pinned) support nodes. Time integration is
RATTLE: the position stage resolves the constraint network with tridiagonal
Newton-SHAKE to a squared-length defect of ``1e-12 * d_i^2`` (kick along the
start-of-step Jacobian, which keeps the step reversible); the velocity stage
enforces ``J v = 0`` with one more tridiagonal solve; the step force is
recovered from both half-step constraint kicks (``lambda_bar = (lambda + mu)
/ 2``). The signed link tension is ``d_i * lambda_i`` and the pinned
multipliers give the support reaction; the accumulated support impulse is
reported in SI units (planar x-y frame, gravity along -y).

Conservation is measured, not assumed: with ``V_c = sqrt(max(g*L, 2*W_in/M))``
the run reports the normalized energy, linear-momentum and angular-momentum
residuals (panel threshold ``1e-6``) against the gravity and support-reaction
ledger (evaluated at step midpoint ``0.5 * (q_old + q)`` for exact discrete
angular balance); fixed supports do zero work. This kernel deliberately does
not mirror ``src/movement_optimizer`` chain code: Panel ``th_3aa9af53f1b5``
verified that code omits inertial coupling and constraint reactions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np
from scipy.linalg import solve_banded

from .mesh_contract import (
    DRIFT_TOL,
    POSITION_DEFECT_TOL,
    RESIDUAL_TOL,
    TANGENCY_TOL,
    ChainMesh,
    FallingChainError,
    characteristic_speed,
    checked_arithmetic,
    conservation_scales,
    mesh_arrays,
    squared_length_bounds,
    validate_scalar,
)

__all__ = [
    "DRIFT_TOL",
    "POSITION_DEFECT_TOL",
    "RESIDUAL_TOL",
    "TANGENCY_TOL",
    "ChainMesh",
    "ChainRun",
    "FallingChainError",
    "mesh_arrays",
    "simulate",
]

_MAX_SHAKE_ITERATIONS = 20
_MAX_TANGENCY_CORRECTIONS = 3
_MAX_DT_S = 2.0e-2
_MAX_STEPS = 50_000


@dataclass(frozen=True)
class ChainRun:
    """Sampled RATTLE run; sample 0 is the mesh state at t = 0."""

    time_s: np.ndarray
    positions: np.ndarray  # (samples, nodes, 2)
    velocities: np.ndarray  # (samples, nodes, 2)
    link_tension_n: np.ndarray  # (samples - 1, links), d_i * lambda_bar_i
    support_reaction_n: np.ndarray  # (samples - 1, nodes, 2)
    support_impulse_n: np.ndarray  # cumulative (samples, 2)
    kinetic_energy_j: np.ndarray
    potential_energy_j: np.ndarray
    v_c: float
    link_length_drift: float
    tangency_error: float
    energy_residual: float
    linear_residual: float
    angular_residual: float

    def __post_init__(self) -> None:
        # Some reductions (including einsum) can overflow without a NumPy trap.
        for field in fields(self):
            if not np.all(np.isfinite(getattr(self, field.name))):
                raise FallingChainError(f"nonfinite chain result: {field.name}")


@dataclass(frozen=True)
class _Tridiagonal:
    """Tridiagonal matrix blocks for the chain constraint network."""

    diag: np.ndarray
    upper: np.ndarray
    lower: np.ndarray


@dataclass(frozen=True)
class _SolverParams:
    """Precomputed time-invariant arrays for one RATTLE run."""

    d: np.ndarray
    mass: np.ndarray
    inv_m: np.ndarray
    pin_idx: np.ndarray
    pin_anchor: np.ndarray
    accel: np.ndarray
    gravity: float
    total_mass: float
    v_c: float
    dt: float
    dead: np.ndarray
    position_bounds: tuple[np.ndarray, np.ndarray]
    scales: tuple[float, float, float]


@dataclass(frozen=True)
class _RunTrace:
    """Recorded trajectory and force/impulse ledgers from a RATTLE run."""

    time_s: np.ndarray
    pos_hist: np.ndarray
    vel_hist: np.ndarray
    tension: np.ndarray
    reaction: np.ndarray
    impulse: np.ndarray
    ang_ledger: np.ndarray


def _banded(e_new: np.ndarray, e_old: np.ndarray, inv_m: np.ndarray) -> _Tridiagonal:
    """Banded blocks of ``J(q_new) M^-1 J^T(q_old)`` for a chain network."""
    diag = np.einsum("ij,ij->i", e_new, e_old) * (inv_m[:-1] + inv_m[1:])
    if e_new.shape[0] == 1:
        return _Tridiagonal(diag, np.empty(0), np.empty(0))
    upper = -np.einsum("ij,ij->i", e_new[:-1], e_old[1:]) * inv_m[1:-1]
    lower = -np.einsum("ij,ij->i", e_new[1:], e_old[:-1]) * inv_m[1:-1]
    return _Tridiagonal(diag, upper, lower)


def _solve_link_system(
    matrix: _Tridiagonal, rhs: np.ndarray, dead: np.ndarray, scale: float
) -> np.ndarray:
    diag = matrix.diag * scale
    upper = matrix.upper * scale
    lower = matrix.lower * scale
    if np.any(dead):
        diag = np.where(dead, 1.0, diag)
        rhs = np.where(dead, 0.0, rhs)
        active = ~(dead[:-1] | dead[1:])
        upper = np.where(active, upper, 0.0)
        lower = np.where(active, lower, 0.0)
    ab = np.zeros((3, diag.size))
    ab[1] = diag
    ab[0, 1:] = upper
    ab[2, :-1] = lower
    try:
        solved: np.ndarray = solve_banded((1, 1), ab, rhs)
        return solved
    except Exception as exc:
        raise FallingChainError(f"constraint network solve failed: {exc}") from exc


def _jacobian_transpose(mult: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Node array of ``J^T mult`` for the chain constraint rows."""
    jt = np.zeros((e.shape[0] + 1, 2))
    jt[:-1] -= mult[:, None] * e
    jt[1:] += mult[:, None] * e
    return jt


def _cross_z(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Planar (z-component) cross product of (..., 2) arrays."""
    out: np.ndarray = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def _shake_stage(
    q_pred: np.ndarray, e_old: np.ndarray, params: _SolverParams
) -> tuple[np.ndarray, np.ndarray]:
    """Tridiagonal Newton-SHAKE; kicks along ``e_old`` for step reversibility."""
    q = q_pred.copy()
    lam = np.zeros(params.d.size)
    d_sq, target = params.position_bounds
    coeff = 0.5 * params.dt * params.dt
    for _ in range(_MAX_SHAKE_ITERATIONS):
        e = q[1:] - q[:-1]
        sq_defect = np.einsum("ij,ij->i", e, e) - d_sq
        if np.all(np.abs(sq_defect) <= target):
            return q, lam
        if np.any(params.dead & (np.abs(sq_defect) > target)):
            raise FallingChainError("a link between two pinned nodes cannot close")
        matrix = _banded(e, e_old, params.inv_m)
        step = _solve_link_system(matrix, 0.5 * sq_defect, params.dead, coeff)
        lam = lam + step
        q = q - (coeff * params.inv_m)[:, None] * _jacobian_transpose(step, e_old)
    raise FallingChainError("Newton-SHAKE did not close the constraint network")


def _velocity_stage(
    q: np.ndarray, v_tent: np.ndarray, params: _SolverParams
) -> tuple[np.ndarray, np.ndarray]:
    """Tridiagonal velocity solve enforcing the tangency condition ``J v = 0``."""
    e = q[1:] - q[:-1]
    matrix = _banded(e, e, params.inv_m)
    coeff = 0.5 * params.dt
    mu = np.zeros(params.d.size)
    v = v_tent
    tol = TANGENCY_TOL * params.d * params.v_c
    for _ in range(_MAX_TANGENCY_CORRECTIONS):
        defect = np.einsum("ij,ij->i", e, v[1:] - v[:-1])
        if np.all(np.abs(defect) <= tol):
            return v, mu
        step = _solve_link_system(matrix, defect, params.dead, coeff)
        mu = mu + step
        v = v - (coeff * params.inv_m)[:, None] * _jacobian_transpose(step, e)
    raise FallingChainError("velocity projection did not enforce J v = 0")


def _step_rattle(
    q_old: np.ndarray, v_old: np.ndarray, params: _SolverParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Advance one reversible RATTLE step and compute forces and angular impulse."""
    e_old = q_old[1:] - q_old[:-1]
    drift = params.dt * v_old
    fall = 0.5 * params.dt * params.dt * params.accel
    # TwoSum keeps the small gravity term when drift cancels the initial height.
    displacement = drift + fall
    rounded_fall = displacement - drift
    error = (drift - (displacement - rounded_fall)) + (fall - rounded_fall)
    q_pred = (q_old + displacement) + error
    q_pred[params.pin_idx] = params.pin_anchor
    q, lam = _shake_stage(q_pred, e_old, params)
    # A short final drift can be smaller than one position ulp. Apply the
    # constraint kick directly so subtracting nearby positions cannot erase v.
    first_force = _jacobian_transpose(lam, e_old)
    v_tent = v_old + params.dt * (
        params.accel - 0.5 * params.inv_m[:, None] * first_force
    )
    v_tent[params.pin_idx] = 0.0
    v, mu = _velocity_stage(q, v_tent, params)
    v[params.pin_idx] = 0.0
    e = q[1:] - q[:-1]
    node_force = params.mass[:, None] * params.accel - 0.5 * (
        first_force + _jacobian_transpose(mu, e)
    )
    react = np.zeros_like(node_force)
    react[params.pin_idx] = -node_force[params.pin_idx]
    q_mid = 0.5 * (q_old + q)
    torque = _cross_z(q_mid, params.mass[:, None] * params.accel + react)
    step_tension = 0.5 * params.d * (lam + mu)
    return q, v, step_tension, react, params.dt * float(torque.sum())


def _residual(numerator: np.ndarray, scale: float) -> float:
    """Panel scaling: a zero scale implies an exactly zero numerator."""
    peak = float(numerator.max(initial=0.0))
    return peak / scale if scale else (0.0 if not peak else math.inf)


def _build_params(
    mesh: ChainMesh, dt_s: float, duration_s: float
) -> tuple[_SolverParams, np.ndarray, np.ndarray, int]:
    """Validate step parameters and build immutable solver arrays."""
    d, mass, q, v, gravity, pins = mesh_arrays(mesh)
    dt = validate_scalar("dt_s", dt_s)
    duration = validate_scalar("duration_s", duration_s)
    if not 0.0 < dt <= _MAX_DT_S:
        raise FallingChainError(f"dt_s must be in (0, {_MAX_DT_S}], got {dt}")
    if duration <= 0 or duration > _MAX_STEPS * dt:
        raise FallingChainError(f"duration_s must be in (0, {_MAX_STEPS * dt}]")
    # Compare grid times directly. Division can round an off-grid endpoint
    # onto an integer or put an exact endpoint just above one.
    whole = math.floor(duration / dt)
    steps = whole + int(whole * dt < duration)
    if not 1 <= steps <= _MAX_STEPS:
        raise FallingChainError(
            f"step count must be in [1, {_MAX_STEPS}], got {duration / dt:g}"
        )
    inv_m = 1.0 / mass
    inv_m[list(pins)] = 0.0
    pin_idx = np.fromiter(pins, dtype=int, count=len(pins))
    pin_anchor = np.stack([pins[i] for i in pins]) if pins else np.zeros((0, 2))
    total_mass = float(mass.sum())
    length = float(d.sum())
    speed = characteristic_speed(d, mass, v, gravity)
    params = _SolverParams(
        d=d,
        mass=mass,
        inv_m=inv_m,
        pin_idx=pin_idx,
        pin_anchor=pin_anchor,
        accel=np.array([0.0, -gravity]),
        gravity=gravity,
        total_mass=total_mass,
        v_c=speed,
        position_bounds=squared_length_bounds(d),
        scales=conservation_scales(total_mass, length, speed),
        dt=dt,
        dead=(inv_m[:-1] + inv_m[1:]) == 0.0,
    )
    return params, q, v, steps


def simulate(mesh: ChainMesh, dt_s: float, duration_s: float) -> ChainRun:
    """Integrate through exactly duration_s, shortening only the last step.

    Args:
        mesh: Initial bilateral chain satisfying length and velocity constraints.
        dt_s: Positive nominal RATTLE step in seconds.
        duration_s: Positive horizon within the step budget.

    Raises:
        FallingChainError: A constraint fails or a measurement cannot be represented.
    """
    with checked_arithmetic():
        return _integrate(mesh, dt_s, duration_s)


def _integrate(mesh: ChainMesh, dt_s: float, duration_s: float) -> ChainRun:
    params, q, v, steps = _build_params(mesh, dt_s, duration_s)
    nodes = params.mass.size
    time_s = params.dt * np.arange(steps + 1, dtype=float)
    time_s[-1] = duration_s
    trace = _RunTrace(
        time_s=time_s,
        pos_hist=np.empty((steps + 1, nodes, 2)),
        vel_hist=np.empty((steps + 1, nodes, 2)),
        tension=np.empty((steps, params.d.size)),
        reaction=np.empty((steps, nodes, 2)),
        impulse=np.zeros((steps + 1, 2)),
        ang_ledger=np.zeros(steps + 1),
    )
    trace.pos_hist[0], trace.vel_hist[0] = q, v
    for k in range(steps):
        step = params
        if k == steps - 1 and steps * params.dt != duration_s:
            step = replace(params, dt=float(duration_s - time_s[k]))
        q, v, step_tension, react, ang_delta = _step_rattle(q, v, step)
        trace.pos_hist[k + 1], trace.vel_hist[k + 1] = q, v
        trace.tension[k] = step_tension
        trace.reaction[k] = react
        trace.impulse[k + 1] = trace.impulse[k] + step.dt * react.sum(axis=0)
        trace.ang_ledger[k + 1] = trace.ang_ledger[k] + ang_delta
    return _measure(params, trace)


def _measure(params: _SolverParams, trace: _RunTrace) -> ChainRun:
    """Assemble the sampled run with the panel's conservation metrics."""
    pos_hist, vel_hist = trace.pos_hist, trace.vel_hist
    time_s = trace.time_s
    chord = np.linalg.norm(pos_hist[:, 1:] - pos_hist[:, :-1], axis=2)
    drift = float(np.max(np.abs(chord - params.d) / params.d, initial=0.0))
    rel_vel = np.einsum(
        "sti,sti->st",
        vel_hist[:, 1:] - vel_hist[:, :-1],
        pos_hist[:, 1:] - pos_hist[:, :-1],
    )
    tangency = (
        float(np.max(np.abs(rel_vel) / (params.d * params.v_c), initial=0.0))
        if params.v_c
        else 0.0
    )
    kinetic = 0.5 * np.einsum("tni,n,tni->t", vel_hist, params.mass, vel_hist)
    heights = pos_hist[:, :, 1]
    potential = params.gravity * np.einsum("tn,n->t", heights, params.mass)
    # A large common height can absorb the entire kinetic change in K + U.
    energy_change = kinetic - kinetic[0]
    if params.gravity:
        energy_change += params.gravity * np.einsum(
            "tn,n->t", heights - heights[0], params.mass
        )
    momentum = np.einsum("tni,n->ti", vel_hist, params.mass)
    gravity_p = np.array([0.0, -params.gravity * params.total_mass]) * time_s[:, None]
    # Squaring a representable impulse can erase the gap or overflow it.
    linear_gap = np.hypot.reduce(
        momentum - momentum[0] - gravity_p - trace.impulse, axis=1
    )
    angular = np.einsum("tn,n->t", _cross_z(pos_hist, vel_hist), params.mass)
    angular_gap = np.abs(angular - angular[0] - trace.ang_ledger)
    scale_e, scale_lin, scale_ang = params.scales
    return ChainRun(
        time_s=time_s,
        positions=pos_hist,
        velocities=vel_hist,
        link_tension_n=trace.tension,
        support_reaction_n=trace.reaction,
        support_impulse_n=trace.impulse,
        kinetic_energy_j=kinetic,
        potential_energy_j=potential,
        v_c=params.v_c,
        link_length_drift=drift,
        tangency_error=tangency,
        energy_residual=_residual(np.abs(energy_change), scale_e),
        linear_residual=_residual(linear_gap, scale_lin),
        angular_residual=_residual(angular_gap, scale_ang),
    )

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
ledger; fixed supports do zero work. This kernel deliberately does not mirror
``src/movement_optimizer`` chain code: Panel ``th_3aa9af53f1b5`` verified that
code omits inertial coupling and constraint reactions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_banded

# Panel th_2db7a57432f0 acceptance thresholds (relative to the named scale).
POSITION_DEFECT_TOL = 1e-12  # max |2*C_i| / d_i^2 after Newton-SHAKE
DRIFT_TOL = 1e-10  # max relative link-length drift over a run
TANGENCY_TOL = 1e-10  # max |J v| / (d * V_c) over a run
RESIDUAL_TOL = 1e-6  # energy / linear / angular conservation residual

_MAX_SHAKE_ITERATIONS = 20
_MAX_TANGENCY_CORRECTIONS = 3
_MAX_DT_S = 2.0e-2
_MAX_STEPS = 50_000
_MAX_GRAVITY_MPS2 = 1.0e3
_STANDARD_GRAVITY_MPS2 = 9.80665


class FallingChainError(ValueError):
    """An input violates a physical precondition, or a stage failed to close."""


def _scalar(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FallingChainError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(value):
        raise FallingChainError(f"{name} must be finite, got {value!r}")
    return float(value)


def _positive_series(name: str, values: object) -> np.ndarray:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise FallingChainError(f"{name} must be a sequence of real numbers")
    out = np.array([_scalar(f"{name}[{k}]", x) for k, x in enumerate(values)])
    if out.size == 0 or np.any(out <= 0.0):
        raise FallingChainError(f"{name} entries must all be strictly positive")
    return out


def _pair_series(name: str, values: object, count: int) -> np.ndarray:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise FallingChainError(f"{name} must be a sequence of {count} (x, y) pairs")
    if len(values) != count:
        raise FallingChainError(f"{name} must have {count} pairs, got {len(values)}")
    out = np.empty((count, 2))
    for k, pair in enumerate(values):
        not_pair = isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence)
        if not_pair or len(pair) != 2:
            raise FallingChainError(f"{name}[{k}] must be an (x, y) pair, got {pair!r}")
        x0, y0 = pair[0], pair[1]
        out[k] = (_scalar(f"{name}[{k}][0]", x0), _scalar(f"{name}[{k}][1]", y0))
    return out


@dataclass(frozen=True)
class ChainMesh:
    """A validated planar chain of ``len(lengths_m) + 1`` point-mass nodes."""

    lengths_m: Sequence[float]
    masses_kg: Sequence[float]
    positions: Sequence[Sequence[float]]
    velocities: Sequence[Sequence[float]] = ()
    pinned: Mapping[int, Sequence[float]] = field(default_factory=dict)
    gravity_mps2: float = _STANDARD_GRAVITY_MPS2

    def __post_init__(self) -> None:
        mesh_arrays(self)


def mesh_arrays(
    mesh: ChainMesh,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, dict[int, np.ndarray]
]:
    """Validate the Design-by-Contract mesh.

    Returns ``(lengths, masses, positions, velocities, gravity, pins)``;
    raises FallingChainError on non-numeric, bool, NaN, inf, non-positive,
    count-mismatch or moving/off-anchor pinned inputs.
    """
    d = _positive_series("lengths_m", mesh.lengths_m)
    mass = _positive_series("masses_kg", mesh.masses_kg)
    if mass.size != d.size + 1:
        raise FallingChainError(
            f"masses_kg needs {d.size + 1} entries (links + 1), got {mass.size}"
        )
    pos = _pair_series("positions", mesh.positions, mass.size)
    vel = (
        np.zeros((mass.size, 2))
        if len(mesh.velocities) == 0
        else _pair_series("velocities", mesh.velocities, mass.size)
    )
    gravity = _scalar("gravity_mps2", mesh.gravity_mps2)
    if not 0.0 <= gravity <= _MAX_GRAVITY_MPS2:
        raise FallingChainError(f"gravity_mps2 out of physical range: {gravity}")
    pins: dict[int, np.ndarray] = {}
    for index, anchor in mesh.pinned.items():
        if isinstance(index, bool) or not isinstance(index, int):
            raise FallingChainError(f"pinned index must be an int, got {index!r}")
        if not 0 <= index < mass.size:
            raise FallingChainError(f"pinned index {index} outside 0..{mass.size - 1}")
        fixed = _pair_series(f"pinned[{index}]", (anchor,), 1)[0]
        if np.linalg.norm(pos[index] - fixed) > 1e-14:
            raise FallingChainError(f"pinned node {index} must start at its anchor")
        if np.linalg.norm(vel[index]) > 1e-15:
            raise FallingChainError(f"pinned node {index} must start at rest")
        pins[index] = fixed
    return d, mass, pos, vel, gravity, pins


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


def _banded(
    e_new: np.ndarray, e_old: np.ndarray, inv_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Banded blocks of ``J(q_new) M^-1 J^T(q_old)`` for a chain network.

    RATTLE's position stage kicks along the start-of-step link directions
    (reversibility); the velocity stage passes one array twice (symmetric).
    """
    free_inv = inv_m
    diag = np.einsum("ij,ij->i", e_new, e_old) * (free_inv[:-1] + free_inv[1:])
    if e_new.shape[0] == 1:
        return diag, np.empty(0), np.empty(0)
    upper = -np.einsum("ij,ij->i", e_new[:-1], e_old[1:]) * free_inv[1:-1]
    lower = -np.einsum("ij,ij->i", e_new[1:], e_old[:-1]) * free_inv[1:-1]
    return diag, upper, lower


def _solve_link_system(
    diag: np.ndarray, upper: np.ndarray, lower: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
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
    q_pred: np.ndarray, e_old: np.ndarray, d: np.ndarray, inv_m: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Tridiagonal Newton-SHAKE; returns closed positions and the step-local
    multiplier. The kick follows ``e_old`` (start-of-step Jacobian), which is
    what makes the step reversible and its energy error bounded.
    """
    q = q_pred.copy()
    lam = np.zeros(d.size)
    target = POSITION_DEFECT_TOL * float(np.min(d * d))
    dead = (inv_m[:-1] + inv_m[1:]) == 0.0
    coeff = 0.5 * dt * dt
    for _ in range(_MAX_SHAKE_ITERATIONS):
        e = q[1:] - q[:-1]
        sq_defect = np.einsum("ij,ij->i", e, e) - d * d
        if np.all(np.abs(sq_defect) <= target):
            return q, lam
        if np.any(dead & (np.abs(sq_defect) > target)):
            raise FallingChainError("a link between two pinned nodes cannot close")
        diag, upper, lower = _banded(e, e_old, inv_m)
        rhs = 0.5 * sq_defect  # Newton works on C_i = 0.5*(|e_i|^2 - d_i^2)
        if np.any(dead):
            diag = np.where(dead, 1.0, diag)
            rhs = np.where(dead, 0.0, rhs)
            upper, lower = upper.copy(), lower.copy()
            for i in np.nonzero(dead)[0]:
                if i:
                    upper[i - 1] = 0.0
                    lower[i - 1] = 0.0
                if i + 1 < upper.size:
                    upper[i] = 0.0
                    lower[i] = 0.0
        step = _solve_link_system(diag * coeff, upper * coeff, lower * coeff, rhs)
        lam = lam + step
        q = q - (coeff * inv_m)[:, None] * _jacobian_transpose(step, e_old)
    raise FallingChainError("Newton-SHAKE did not close the constraint network")


def _velocity_stage(
    q: np.ndarray,
    v_tent: np.ndarray,
    d: np.ndarray,
    inv_m: np.ndarray,
    dt: float,
    v_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Tridiagonal velocity solve enforcing the tangency condition ``J v = 0``."""
    e = q[1:] - q[:-1]
    diag, upper, lower = _banded(e, e, inv_m)
    coeff = 0.5 * dt
    mu = np.zeros(d.size)
    v = v_tent
    for _ in range(_MAX_TANGENCY_CORRECTIONS):
        defect = np.einsum("ij,ij->i", e, v[1:] - v[:-1])
        if np.max(np.abs(defect)) <= TANGENCY_TOL * float(np.min(d)) * v_c:
            return v, mu
        step = _solve_link_system(diag * coeff, upper * coeff, lower * coeff, defect)
        mu = mu + step
        v = v - (coeff * inv_m)[:, None] * _jacobian_transpose(step, e)
    raise FallingChainError("velocity projection did not enforce J v = 0")


def _residual(numerator: np.ndarray, scale: float) -> float:
    """Panel scaling: a zero scale implies an exactly zero numerator."""
    peak = float(numerator.max(initial=0.0))
    return peak / scale if scale else (0.0 if not peak else math.inf)


def simulate(mesh: ChainMesh, dt_s: float, duration_s: float) -> ChainRun:
    """Integrate one bilateral RATTLE run over the validated mesh."""
    d, mass, q, v, gravity, pins = mesh_arrays(mesh)
    dt = _scalar("dt_s", dt_s)
    duration = _scalar("duration_s", duration_s)
    if not 0.0 < dt <= _MAX_DT_S:
        raise FallingChainError(f"dt_s must be in (0, {_MAX_DT_S}], got {dt}")
    steps = int(round(duration / dt))
    if not 1 <= steps <= _MAX_STEPS:
        raise FallingChainError(
            f"step count must be in [1, {_MAX_STEPS}], got {duration / dt:g}"
        )

    nodes = mass.size
    inv_m = 1.0 / mass
    inv_m[list(pins)] = 0.0
    pin_idx = np.fromiter(pins, dtype=int, count=len(pins))
    pin_anchor = np.stack([pins[i] for i in pins]) if pins else np.zeros((0, 2))
    accel = np.array([0.0, -gravity])
    total_mass = float(mass.sum())
    length = float(d.sum())
    kinetic0 = 0.5 * float(np.sum(mass[:, None] * v**2))
    v_c = math.sqrt(float(max(gravity * length, 2.0 * kinetic0 / total_mass)))

    pos_hist = np.empty((steps + 1, nodes, 2))
    vel_hist = np.empty_like(pos_hist)
    tension = np.empty((steps, d.size))
    reaction = np.empty((steps, nodes, 2))
    impulse = np.zeros((steps + 1, 2))
    ang_ledger = np.zeros(steps + 1)
    pos_hist[0], vel_hist[0] = q, v

    for k in range(steps):
        q_old, v_old = q, v
        e_old = q_old[1:] - q_old[:-1]
        q_pred = q_old + dt * v_old + 0.5 * dt * dt * accel
        q_pred[pin_idx] = pin_anchor  # fixed-coordinate constraints, pre-SHAKE
        q, lam = _shake_stage(q_pred, e_old, d, inv_m, dt)
        v_half = (q - q_old) / dt
        v_tent = v_half + 0.5 * dt * accel
        v_tent[pin_idx] = 0.0  # a supported node never carries a velocity kick
        v, mu = _velocity_stage(q, v_tent, d, inv_m, dt, v_c)
        v[pin_idx] = 0.0  # the solve is masked; state the invariant explicitly
        e = q[1:] - q[:-1]
        # Each stage's force acts along its own Jacobian configuration.
        node_force = mass[:, None] * accel - 0.5 * (
            _jacobian_transpose(lam, e_old) + _jacobian_transpose(mu, e)
        )
        react = np.zeros_like(node_force)
        react[pin_idx] = -node_force[pin_idx]
        torque = _cross_z(q, mass[:, None] * accel) + _cross_z(q, react)
        ang_ledger[k + 1] = ang_ledger[k] + dt * float(torque.sum())
        pos_hist[k + 1], vel_hist[k + 1] = q, v
        tension[k] = 0.5 * d * (lam + mu)
        reaction[k] = react
        impulse[k + 1] = impulse[k] + dt * react.sum(axis=0)

    return _measure(
        pos_hist,
        vel_hist,
        tension,
        reaction,
        impulse,
        ang_ledger,
        d,
        mass,
        gravity,
        total_mass,
        length,
        v_c,
        dt,
    )


def _measure(
    pos_hist: np.ndarray,
    vel_hist: np.ndarray,
    tension: np.ndarray,
    reaction: np.ndarray,
    impulse: np.ndarray,
    ang_ledger: np.ndarray,
    d: np.ndarray,
    mass: np.ndarray,
    gravity: float,
    total_mass: float,
    length: float,
    v_c: float,
    dt: float,
) -> ChainRun:
    """Assemble the sampled run with the panel's conservation metrics."""
    time_s = dt * np.arange(pos_hist.shape[0], dtype=float)
    chord = np.linalg.norm(pos_hist[:, 1:] - pos_hist[:, :-1], axis=2)
    drift = float(np.max(np.abs(chord - d) / d, initial=0.0))
    rel_vel = np.einsum(
        "sti,sti->st",
        vel_hist[:, 1:] - vel_hist[:, :-1],
        pos_hist[:, 1:] - pos_hist[:, :-1],
    )
    tangency = float(np.max(np.abs(rel_vel) / (d * v_c), initial=0.0)) if v_c else 0.0
    kinetic = 0.5 * np.einsum("tni,n,tni->t", vel_hist, mass, vel_hist)
    potential = gravity * np.einsum("tn,n->t", pos_hist[:, :, 1], mass)
    energy_gap = np.abs(kinetic + potential - (kinetic[0] + potential[0]))
    momentum = np.einsum("tni,n->ti", vel_hist, mass)
    gravity_p = np.array([0.0, -gravity * total_mass]) * time_s[:, None]
    linear_gap = np.linalg.norm(momentum - momentum[0] - gravity_p - impulse, axis=1)
    angular = np.einsum("tn,n->t", _cross_z(pos_hist, vel_hist), mass)
    angular_gap = np.abs(angular - angular[0] - ang_ledger)
    scale_lin = total_mass * v_c
    return ChainRun(
        time_s=time_s,
        positions=pos_hist,
        velocities=vel_hist,
        link_tension_n=tension,
        support_reaction_n=reaction,
        support_impulse_n=impulse,
        kinetic_energy_j=kinetic,
        potential_energy_j=potential,
        v_c=v_c,
        link_length_drift=drift,
        tangency_error=tangency,
        energy_residual=_residual(energy_gap, total_mass * v_c * v_c),
        linear_residual=_residual(linear_gap, scale_lin),
        angular_residual=_residual(angular_gap, total_mass * length * v_c),
    )

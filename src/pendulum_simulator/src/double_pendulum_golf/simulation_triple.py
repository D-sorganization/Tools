"""
Simulation engine for the driven triple pendulum.

Integrates the equations of motion using scipy's solve_ivp and
stores results in a structured TripleSimulationResult for easy access
by the GUI and analysis code.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial import polynomial as _poly

if TYPE_CHECKING:
    from .physics import JointLimitsNDOF

from .native_backend import simulate_triple, triple_native_enabled
from .physics_triple import (
    State,
    TorqueFunc,
    TriplePendulumParams,
    coriolis_vector,
    equations_of_motion,
    forward_kinematics,
    friction_torque_vector,
    gravity_vector,
    kinetic_energy,
    mass_matrix_components,
    net_joint_forces,
    potential_energy,
    total_energy,
)
from .simulation_core import integrate_ode, output_time_grid
from .simulation_result_base import TrajectoryResultMixin

# Re-export from shared utility for backwards compatibility (DRY — #1041)
from .torque_utils import make_polynomial_torque  # noqa: F401

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Simulation result container
# ---------------------------------------------------------------------------


@dataclass
class TripleSimulationResult(TrajectoryResultMixin):
    """Stores the complete trajectory and derived quantities."""

    t: np.ndarray
    states: np.ndarray
    params: TriplePendulumParams
    torque_func: TorqueFunc

    def __post_init__(self) -> None:
        self._validate_trajectory(expected_state_width=6)

    def mass_matrix_at(self, idx: int) -> dict:
        if idx is None:
            raise ValueError("idx must be provided")
        self._check_idx(idx)
        s = self.states[idx]
        return mass_matrix_components(s[1], s[2], self.params)

    def positions_at(self, idx: int) -> dict:
        if idx is None:
            raise ValueError("idx must be provided")
        self._check_idx(idx)
        s = self.states[idx]
        return forward_kinematics(s[0], s[1], s[2], self.params)

    def torques_at(self, idx: int) -> tuple[float, float, float]:
        self._check_idx(idx)
        return self.torque_func(self.t[idx])

    def accelerations_at(self, idx: int) -> np.ndarray:
        if idx is None:
            raise ValueError("idx must be provided")
        self._check_idx(idx)
        state_dot = equations_of_motion(
            self.states[idx], self.t[idx], self.params, self.torque_func
        )
        return state_dot[3:]

    def joint_forces_at(self, idx: int) -> dict:
        if idx is None:
            raise ValueError("idx must be provided")
        self._check_idx(idx)
        qddot = self.accelerations_at(idx)
        return net_joint_forces(self.states[idx], qddot, self.params)

    def coriolis_at(self, idx: int) -> np.ndarray:
        if idx is None:
            raise ValueError("idx must be provided")
        self._check_idx(idx)
        s = self.states[idx]
        return coriolis_vector(s[1], s[2], s[3], s[4], s[5], self.params)

    def gravity_at(self, idx: int) -> np.ndarray:
        if idx is None:
            raise ValueError("idx must be provided")
        self._check_idx(idx)
        s = self.states[idx]
        return gravity_vector(s[0], s[1], s[2], self.params)

    def energy_at(self, idx: int) -> dict:
        if idx is None:
            raise ValueError("idx must be provided")
        self._check_idx(idx)
        state = self.states[idx]
        result = {
            "kinetic": kinetic_energy(state, self.params),
            "potential": potential_energy(state, self.params),
            "total": total_energy(state, self.params),
        }
        self._assert_energy_finite(result, idx)
        return result

    def friction_torques_at(self, idx: int) -> np.ndarray:
        """Get dissipative friction torque vector at time idx.

        Returns
        -------
        np.ndarray, shape (3,)  [N·m]
        """
        if idx is None:
            raise ValueError("idx must be provided")
        self._check_idx(idx)
        s = self.states[idx]
        return friction_torque_vector(s[3], s[4], s[5], self.params)


def _checked_poly_coeffs(
    poly_coeffs: Sequence[Sequence[float]], torque_func: TorqueFunc, t_end: float
) -> np.ndarray:
    """Return ``poly_coeffs`` zero-padded to a (3, n) array, checked against torque_func.

    Pre: three non-empty finite coefficient lists that reproduce ``torque_func``
    on [0, t_end]. Raises ``ValueError`` otherwise.
    """
    if len(poly_coeffs) != 3 or any(len(c) == 0 for c in poly_coeffs):
        raise ValueError("poly_coeffs must give coefficients for three joints")
    width = max(len(c) for c in poly_coeffs)
    padded = np.zeros((3, width))
    for joint, coeffs in enumerate(poly_coeffs):
        padded[joint, : len(coeffs)] = coeffs
    if not np.all(np.isfinite(padded)):
        raise ValueError("poly_coeffs must be finite")
    for t in (0.0, 0.5 * t_end, t_end):
        expected = np.asarray(torque_func(t), dtype=float)
        if not np.allclose(_poly.polyval(t, padded.T), expected, rtol=1e-9, atol=1e-9):
            raise ValueError(f"poly_coeffs disagree with torque_func at t={t}")
    return padded


def _native_polynomial_run(
    params: TriplePendulumParams,
    initial_state: State,
    t_eval: np.ndarray,
    coeffs: np.ndarray,
) -> np.ndarray | None:
    """One native call (#6210), cubic-resampled onto ``t_eval``; ``None`` if unusable."""
    t_end = float(t_eval[-1])
    res = simulate_triple(
        params,
        initial_state[:3].tolist(),
        initial_state[3:].tolist(),
        coeffs.ravel().tolist(),
        coeffs.shape[1],
        (0.0, t_end),
        max(int(100 * t_end / 0.01), 100_000),  # h_max = 0.01 s in the kernel
    )
    if res is None:
        return None
    t_native, states_native = res
    if not (
        len(t_native) >= 2
        and np.isclose(t_native[-1], t_end, atol=1e-9)
        and np.all(np.isfinite(states_native))
    ):
        logger.warning("Native triple solve failed its postcondition; using Python")
        return None
    from scipy.interpolate import CubicSpline

    return np.asarray(CubicSpline(t_native, states_native, axis=0)(t_eval))


def _native_supported(params: TriplePendulumParams, *options: object) -> bool:
    """Rust models viscous damping only: no Coulomb friction, limits or clamps."""
    no_coulomb = params.mu1 == 0.0 and params.mu2 == 0.0 and params.mu3 == 0.0
    return no_coulomb and all(option is None for option in options)


# ---------------------------------------------------------------------------
# Simulation runner
# ---------------------------------------------------------------------------


def run_simulation(
    params: TriplePendulumParams,
    initial_state: State,
    t_end: float,
    torque_func: TorqueFunc,
    dt: float = 0.005,
    method: str = "DOP853",
    rtol: float = 1e-6,
    atol: float = 1e-8,
    torque_limits: np.ndarray | None = None,
    limits: "JointLimitsNDOF | None" = None,
    clamp: np.ndarray | None = None,
    poly_coeffs: Sequence[Sequence[float]] | None = None,
) -> TripleSimulationResult:
    """Integrate the triple pendulum equations of motion.

    Parameters
    ----------
    torque_limits : np.ndarray, shape (3,), optional
        Per-joint torque saturation limits (#1150).
        Use ``np.inf`` for unclamped joints.
    poly_coeffs : three sequences of float, optional
        Ascending polynomial coefficients per joint that ``torque_func``
        evaluates. When given for an unconstrained run (no limits, no torque
        saturation, no Coulomb friction) and the Rust backend is enabled, the
        whole trajectory is integrated in one ``py_simulate_triple`` call
        (RK45, rtol 1e-6) and cubic-resampled onto the ``dt`` grid (#6210).

    Performance notes
    -----------------
    - ``DOP853`` is an 8th-order Runge-Kutta method that is fast for
      non-stiff problems while being accurate enough for chaotic systems.
    - ``max_step`` is intentionally NOT set here — letting the solver
      choose an adaptive step is ~10-50x faster than forcing ``dt`` as
      the maximum step size.
    - The output is resampled to a uniform ``t_eval`` grid at spacing ``dt``
      after integration, giving the GUI a predictable frame count without
      slowing down the solver.
    - Tolerances: ``rtol=1e-6`` / ``atol=1e-8`` are appropriate for
      visualisation-quality results.  Use tighter values only when
      quantitative energy conservation is required.
    """
    if not (initial_state.shape == (6,)):
        raise ValueError(f"Initial state shape must be (6,), got {initial_state.shape}")
    if not (all(np.isfinite(initial_state))):
        raise ValueError("Initial state must be finite")
    if not (t_end > 0):
        raise ValueError(f"t_end must be positive, got {t_end}")
    if not (0 < dt < t_end):
        raise ValueError(f"dt must be in (0, t_end), got {dt}")

    # Merge clamp kwarg (from SimulationPanel) with torque_limits (legacy)
    effective_torque_limits = torque_limits if torque_limits is not None else clamp

    coeffs = None
    if poly_coeffs is not None:
        coeffs = _checked_poly_coeffs(poly_coeffs, torque_func, t_end)
    if (
        coeffs is not None
        and triple_native_enabled()
        and _native_supported(params, limits, effective_torque_limits)
    ):
        t_eval = output_time_grid(t_end, dt)
        native_states = _native_polynomial_run(params, initial_state, t_eval, coeffs)
        if native_states is not None:
            return _finish(t_eval, native_states, params, torque_func)

    def ode_rhs(t: float, y: np.ndarray) -> np.ndarray:
        if t is None:
            raise ValueError("t must be provided")
        dydt = equations_of_motion(y, t, params, torque_func, effective_torque_limits)
        # Apply joint limit penalty torques if enabled (#1151)
        if limits is not None:
            from .physics import joint_limit_torque_ndof

            q = y[:3]
            qdot = y[3:]
            tau_limit = joint_limit_torque_ndof(q, qdot, limits)
            # Re-solve with added penalty (tau_limit enters as extra torque)
            # We add the limit torques to qddot via M^-1 * tau_limit
            from .physics_triple import mass_matrix

            M = mass_matrix(y[1], y[2], params)
            try:
                qddot_correction = np.linalg.solve(M, tau_limit)
            except np.linalg.LinAlgError:
                qddot_correction = np.linalg.lstsq(M, tau_limit, rcond=None)[0]
            dydt[3:] += qddot_correction
        return dydt

    t, states = integrate_ode(
        ode_rhs,
        initial_state,
        t_end,
        dt=dt,
        method=method,
        rtol=rtol,
        atol=atol,
        # max_step deliberately omitted — adaptive step is much faster
    )

    return _finish(t, states, params, torque_func)


def _finish(
    t: np.ndarray,
    states: np.ndarray,
    params: TriplePendulumParams,
    torque_func: TorqueFunc,
) -> TripleSimulationResult:
    result = TripleSimulationResult(t=t, states=states, params=params, torque_func=torque_func)
    if not (result.n_steps >= 2):
        raise ValueError("Simulation must produce at least 2 time points")
    return result

# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Canonical planar bilateral-link RATTLE solver for falling-chain and whip work.

The model is the one specified by expert-panel record ``th_2db7a57432f0``: point
masses ``m_i`` at planar Cartesian positions ``q_i`` joined by bilateral links of
length ``d_i``, with

.. math::

    C_i(q) = \\tfrac{1}{2}\\left(\\lVert q_{i+1} - q_i \\rVert^2 - d_i^2\\right) = 0

and fixed-coordinate constraints ``q_f = c_f`` for supported nodes. The
constraint Jacobian ``J`` gives the constraint force ``-J^T \\lambda``; the link
multiplier carries the signed tension ``d_i * \\lambda_i`` and the fixed-node
multiplier carries the support reaction.

``RattleSolver.step`` performs one RATTLE step: a half-step velocity kick, an
O(N) tridiagonal Newton-SHAKE position solve on the squared-length defect, the
matching half-step constraint kick, a second half-step of external force, and an
O(N) tridiagonal velocity projection enforcing ``J v = 0``. Support impulse is
recovered from both constraint kicks and accumulated on the fixed nodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ._validation import FloatArray, as_finite_vector, require_real_float

MAX_NEWTON_ITERATIONS: Final[int] = 60
"""Upper bound on Newton-SHAKE iterations before a step is declared divergent."""

LINK_DEFECT_TOLERANCE: Final[float] = 1e-12
"""Maximum allowed squared-length defect, relative to ``d_i**2``."""

GRAVITY_AXIS: Final[FloatArray] = np.asarray([0.0, -1.0], dtype=np.float64)
"""Unit vector of gravitational acceleration in the lab frame."""


class ConstraintSolverError(RuntimeError):
    """Raised when the Newton-SHAKE iteration cannot reach the defect tolerance."""


@dataclass(frozen=True)
class ChainTopology:
    """Geometry and mass distribution of a planar chain.

    Preconditions:
        ``link_lengths_m`` holds one positive length per link.
        ``node_masses_kg`` holds one positive mass per node (``links + 1``).
        ``fixed_node_indices`` are distinct in-range node indices, and no link
        joins two fixed nodes (such a link could never be satisfied).
    """

    link_lengths_m: FloatArray
    node_masses_kg: FloatArray
    fixed_node_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        links = as_finite_vector("link_lengths_m", self.link_lengths_m, None)
        if links.size < 1:
            raise ValueError("link_lengths_m must hold at least one link")
        if np.any(links <= 0.0):
            raise ValueError("link_lengths_m must contain only positive lengths")
        masses = as_finite_vector("node_masses_kg", self.node_masses_kg, links.size + 1)
        if np.any(masses <= 0.0):
            raise ValueError("node_masses_kg must contain only positive masses")
        fixed_list: list[int] = []
        for raw_index in self.fixed_node_indices:
            if isinstance(raw_index, bool) or not isinstance(
                raw_index, (int, np.integer)
            ):
                raise TypeError("fixed_node_indices must contain integers")
            fixed_list.append(int(raw_index))
        fixed = tuple(fixed_list)
        if len(set(fixed)) != len(fixed):
            raise ValueError("fixed_node_indices must be distinct")
        for index in fixed:
            if not 0 <= index < masses.size:
                raise ValueError("fixed_node_indices must index existing nodes")
        fixed_mask = np.zeros(masses.size, dtype=bool)
        fixed_mask[list(fixed)] = True
        if np.any(fixed_mask[:-1] & fixed_mask[1:]):
            raise ValueError("a link cannot join two fixed nodes")
        object.__setattr__(self, "link_lengths_m", links)
        object.__setattr__(self, "node_masses_kg", masses)
        object.__setattr__(self, "fixed_node_indices", tuple(sorted(fixed)))

    @property
    def link_count(self) -> int:
        """Number of links in the chain."""
        return int(self.link_lengths_m.size)

    @property
    def node_count(self) -> int:
        """Number of point masses in the chain."""
        return int(self.node_masses_kg.size)

    @property
    def total_length_m(self) -> float:
        """Summed rest length of every link."""
        return float(np.sum(self.link_lengths_m))

    @property
    def total_mass_kg(self) -> float:
        """Summed point mass of every node."""
        return float(np.sum(self.node_masses_kg))

    @property
    def fixed_mask(self) -> NDArray[np.bool_]:
        """Boolean mask selecting the supported nodes."""
        mask = np.zeros(self.node_count, dtype=bool)
        mask[list(self.fixed_node_indices)] = True
        return mask

    @property
    def inverse_mass_per_kg(self) -> FloatArray:
        """Inverse point mass per node, zeroed on supported nodes."""
        inverse = np.zeros(self.node_count, dtype=np.float64)
        inverse[~self.fixed_mask] = 1.0 / self.node_masses_kg[~self.fixed_mask]
        return inverse


@dataclass(frozen=True)
class ChainState:
    """Planar positions and velocities of every chain node."""

    positions_m: FloatArray
    velocities_m_s: FloatArray


@dataclass(frozen=True)
class StepResult:
    """Outcome of a single RATTLE step."""

    state: ChainState
    link_tensions_n: FloatArray
    support_impulse_ns: FloatArray


def _solve_tridiagonal(
    lower: FloatArray,
    diagonal: FloatArray,
    upper: FloatArray,
    rhs: FloatArray,
) -> FloatArray:
    """Solve a symmetric tridiagonal system with the Thomas algorithm.

    Preconditions:
        ``lower``/``upper`` hold ``n - 1`` entries, ``diagonal`` and ``rhs`` hold
        ``n`` entries, and the matrix is diagonally solvable.
    """

    size = diagonal.size
    modified_upper = np.empty_like(diagonal)
    modified_rhs = np.empty_like(diagonal)
    pivot = diagonal[0]
    if pivot == 0.0:
        raise ConstraintSolverError("constraint system is singular")
    modified_upper[0] = upper[0] / pivot if size > 1 else 0.0
    modified_rhs[0] = rhs[0] / pivot
    for index in range(1, size):
        pivot = diagonal[index] - lower[index - 1] * modified_upper[index - 1]
        if pivot == 0.0:
            raise ConstraintSolverError("constraint system is singular")
        modified_upper[index] = upper[index] / pivot if index < size - 1 else 0.0
        modified_rhs[index] = (
            rhs[index] - lower[index - 1] * modified_rhs[index - 1]
        ) / pivot
    solution = np.empty_like(diagonal)
    solution[-1] = modified_rhs[-1]
    for index in range(size - 2, -1, -1):
        solution[index] = (
            modified_rhs[index] - modified_upper[index] * solution[index + 1]
        )
    return solution


class RattleSolver:
    """Integrate a planar bilateral-link chain with RATTLE.

    Preconditions:
        ``gravity_m_s2`` is finite and non-negative; gravity acts along ``-y``.
    """

    def __init__(self, topology: ChainTopology, gravity_m_s2: float = 9.80665) -> None:
        gravity = require_real_float("gravity_m_s2", gravity_m_s2)
        if gravity < 0.0:
            raise ValueError("gravity_m_s2 must be non-negative")
        self._topology = topology
        self._gravity = gravity
        self._inverse_mass = topology.inverse_mass_per_kg
        self._fixed_mask = topology.fixed_mask

    @property
    def topology(self) -> ChainTopology:
        """Topology the solver was built for."""
        return self._topology

    @property
    def gravity_m_s2(self) -> float:
        """Gravitational acceleration magnitude acting along ``-y``."""
        return self._gravity

    @property
    def gravity_vector_m_s2(self) -> FloatArray:
        """Gravitational acceleration vector in the lab frame."""
        return self._gravity * GRAVITY_AXIS

    @property
    def mass_kg(self) -> float:
        """Total chain mass."""
        return self._topology.total_mass_kg

    @property
    def characteristic_speed_m_s(self) -> float:
        """Characteristic speed ``sqrt(g * L)`` of the chain."""
        return float(np.sqrt(self._gravity * self._topology.total_length_m))

    def total_energy_j(self, state: ChainState) -> float:
        """Return kinetic plus gravitational potential energy of ``state``."""
        checked = self._checked_state(state)
        kinetic = 0.5 * np.sum(
            self._topology.node_masses_kg * np.sum(checked.velocities_m_s**2, axis=1)
        )
        potential = self._gravity * np.sum(
            self._topology.node_masses_kg * checked.positions_m[:, 1]
        )
        return float(kinetic + potential)

    def step(self, state: ChainState, dt_s: float) -> StepResult:
        """Advance ``state`` by ``dt_s`` seconds with one RATTLE step.

        Preconditions:
            ``dt_s`` is strictly positive and ``state`` matches the topology.
        """

        dt = require_real_float("dt_s", dt_s)
        if dt <= 0.0:
            raise ValueError("dt_s must be positive and finite")
        current = self._checked_state(state)
        positions = current.positions_m.copy()
        velocities = current.velocities_m_s.copy()
        velocities[self._fixed_mask] = 0.0

        acceleration = self.gravity_vector_m_s2
        half_velocity = velocities + 0.5 * dt * acceleration
        half_velocity[self._fixed_mask] = 0.0
        predicted_positions = positions + dt * half_velocity

        predicted_positions, position_multipliers = self._project_positions(
            positions, predicted_positions, 0.5 * dt**2
        )
        link_forces = self._nodal_constraint_forces(positions, position_multipliers)
        half_velocity = (
            half_velocity - 0.5 * dt * self._inverse_mass[:, None] * link_forces
        )
        half_velocity[self._fixed_mask] = 0.0

        full_velocity = half_velocity + 0.5 * dt * acceleration
        full_velocity[self._fixed_mask] = 0.0
        full_velocity, velocity_multipliers = self._project_velocities(
            predicted_positions, full_velocity
        )
        full_velocity[self._fixed_mask] = 0.0

        support_force = self._nodal_constraint_forces(
            predicted_positions, velocity_multipliers
        )
        support_impulse = 0.5 * dt * link_forces + support_force
        support_impulse[self._fixed_mask] -= (
            self._topology.node_masses_kg[self._fixed_mask, None] * acceleration * dt
        )
        support_impulse[~self._fixed_mask] = 0.0

        gaps = np.diff(predicted_positions, axis=0)
        signed_impulse = 0.5 * dt * position_multipliers + velocity_multipliers
        link_tensions = signed_impulse * np.linalg.norm(gaps, axis=1) / dt

        next_state = ChainState(
            positions_m=predicted_positions, velocities_m_s=full_velocity
        )
        return StepResult(
            state=next_state,
            link_tensions_n=link_tensions,
            support_impulse_ns=support_impulse,
        )

    def _checked_state(self, state: ChainState) -> ChainState:
        positions = np.asarray(state.positions_m, dtype=np.float64)
        velocities = np.asarray(state.velocities_m_s, dtype=np.float64)
        expected = (self._topology.node_count, 2)
        if positions.shape != expected:
            raise ValueError(f"positions_m must have shape {expected}")
        if velocities.shape != expected:
            raise ValueError(f"velocities_m_s must have shape {expected}")
        if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(velocities)):
            raise ValueError("state must contain only finite values")
        return ChainState(positions_m=positions, velocities_m_s=velocities)

    def _constraint_defect(self, positions: FloatArray) -> FloatArray:
        gaps = np.diff(positions, axis=0)
        lengths_squared = np.sum(gaps**2, axis=1)
        return np.asarray(
            0.5 * (lengths_squared - self._topology.link_lengths_m**2),
            dtype=np.float64,
        )

    def _constraint_matrix(
        self, positions: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        return self._asymmetric_constraint_matrix(positions, positions)

    def _asymmetric_constraint_matrix(
        self, left_positions: FloatArray, right_positions: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        left_gaps = np.diff(left_positions, axis=0)
        right_gaps = np.diff(right_positions, axis=0)
        inverse = self._inverse_mass
        diagonal = (inverse[:-1] + inverse[1:]) * np.sum(left_gaps * right_gaps, axis=1)
        lower = -inverse[1:-1] * np.sum(left_gaps[1:] * right_gaps[:-1], axis=1)
        upper = -inverse[1:-1] * np.sum(left_gaps[:-1] * right_gaps[1:], axis=1)
        return lower, diagonal, upper

    def _nodal_constraint_forces(
        self, positions: FloatArray, multipliers: FloatArray
    ) -> FloatArray:
        gaps = np.diff(positions, axis=0)
        link_forces = multipliers[:, None] * gaps
        nodal = np.zeros_like(positions)
        nodal[:-1] -= link_forces
        nodal[1:] += link_forces
        return nodal

    def _project_positions(
        self,
        base_positions: FloatArray,
        predicted_positions: FloatArray,
        scale_s: float,
    ) -> tuple[FloatArray, FloatArray]:
        multipliers = np.zeros(self._topology.link_count, dtype=np.float64)
        squared_lengths = self._topology.link_lengths_m**2
        projected = predicted_positions.copy()
        for _ in range(MAX_NEWTON_ITERATIONS):
            defect = self._constraint_defect(projected)
            if np.all(np.abs(defect) <= LINK_DEFECT_TOLERANCE * squared_lengths):
                return projected, multipliers
            lower, diagonal, upper = self._asymmetric_constraint_matrix(
                projected, base_positions
            )
            increment = _solve_tridiagonal(lower, diagonal, upper, defect / scale_s)
            multipliers = multipliers + increment
            projected = predicted_positions - (
                scale_s
                * self._inverse_mass[:, None]
                * self._nodal_constraint_forces(base_positions, multipliers)
            )
        raise ConstraintSolverError(
            "Newton-SHAKE failed to reach the squared-length defect tolerance"
        )

    def _project_velocities(
        self, positions: FloatArray, velocities: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        gaps = np.diff(positions, axis=0)
        velocity_gap = np.diff(velocities, axis=0)
        lower, diagonal, upper = self._constraint_matrix(positions)
        if diagonal.size == 0:
            return velocities, np.zeros(0, dtype=np.float64)
        multipliers = _solve_tridiagonal(
            lower, diagonal, upper, np.sum(gaps * velocity_gap, axis=1)
        )
        projected = velocities - self._inverse_mass[
            :, None
        ] * self._nodal_constraint_forces(positions, multipliers)
        return projected, multipliers

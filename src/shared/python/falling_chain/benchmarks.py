# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Panel-spec Falling-Chain / Whip benchmarks for the RATTLE solver (#6559).

Three benchmarks and the conservation residuals of expert-panel record
``th_2db7a57432f0``:

1. unsupported free fall - rigid shape, every node at ``g``, zero tension;
2. supported folded U-drop - lossless fold transfer and a support reaction that
   balances linear momentum through ``0.5 * sqrt(L / g)``;
3. matched-work tapered whip - identical launch work for a uniform and a linear
   base-to-tip 10:1 taper, with tapered tip speed strictly above uniform.

Every measured quantity is reported alongside its normalised residuals so a
refinement sweep (timestep halving, mesh doubling) can gate on ``<= 1%``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from .rattle_chain import ChainState, ChainTopology, FloatArray, RattleSolver

STANDARD_GRAVITY_M_S2: Final[float] = 9.80665  # m/s^2, ISO 80000-3 standard gravity
SEMICIRCLE_RADIUS_FRACTION: Final[float] = 1.0 / 20.0
MINIMUM_U_DROP_CHORDS: Final[int] = 8
WHIP_PAYLOAD_FRACTION: Final[float] = 0.1
DEFAULT_TAPER_RATIO: Final[float] = 10.0
DEFAULT_LAUNCH_WORK_J: Final[float] = 0.25
LAUNCH_PROFILE_FRACTION: Final[float] = 4.0
"""Coefficient of ``s`` in the transverse profile ``(1 - 4 s / L)_+^2``."""


@dataclass(frozen=True)
class FreeFallBenchmarkReport:
    """Measured outcome of the unsupported free-fall benchmark."""

    timestep_s: float
    duration_s: float
    links: int
    total_mass_kg: float
    gravity_m_s2: float
    max_tension_n: float
    shape_drift_m: float
    node_acceleration_spread_m_s2: float
    energy_residual: float
    linear_momentum_residual: float
    angular_momentum_residual: float


@dataclass(frozen=True)
class SupportedDropBenchmarkReport:
    """Measured outcome of the supported folded U-drop benchmark."""

    timestep_s: float
    duration_s: float
    chords: int
    leg_segments: int
    links: int
    total_mass_kg: float
    gravity_m_s2: float
    support_impulse_ns: FloatArray
    support_impulse_norm_ns: float
    support_impulse_consistency_residual: float
    max_relative_link_drift: float
    energy_residual: float


@dataclass(frozen=True)
class WhipBenchmarkReport:
    """Measured outcome of the matched-work tapered-whip benchmark."""

    timestep_s: float
    links: int
    length_m: float
    total_mass_kg: float
    taper_ratio: float
    launch_work_j: float
    uniform_launch_work_j: float
    tapered_launch_work_j: float
    uniform_peak_tip_speed_m_s: float
    tapered_peak_tip_speed_m_s: float
    work_relative_mismatch: float
    amplification_ratio: float
    max_initial_tangency_error: float
    energy_residual: float
    window_s: float


def _uniform_chain_topology(
    links: int,
    length_m: float,
    total_mass_kg: float,
    fixed: tuple[int, ...] = (),
) -> ChainTopology:
    link_length = length_m / links
    return ChainTopology(
        link_lengths_m=np.full(links, link_length, dtype=np.float64),
        node_masses_kg=np.full(
            links + 1, total_mass_kg / (links + 1), dtype=np.float64
        ),
        fixed_node_indices=fixed,
    )


def _straight_chain_state(topology: ChainTopology, along_x: bool = True) -> ChainState:
    cumulative = np.concatenate(([0.0], np.cumsum(topology.link_lengths_m)))
    if along_x:
        positions = np.column_stack((cumulative, np.zeros_like(cumulative)))
    else:
        positions = np.column_stack((np.zeros_like(cumulative), -cumulative))
    return ChainState(positions_m=positions, velocities_m_s=np.zeros_like(positions))


def _normalised_residuals(
    solver: RattleSolver,
    before: ChainState,
    after: ChainState,
    support_impulse_ns: FloatArray,
    dt_s: float,
    drive_work_j: float = 0.0,
) -> tuple[float, float, float]:
    """Return normalised (energy, linear, angular) conservation residuals."""

    masses = solver.topology.node_masses_kg
    length = solver.topology.total_length_m
    velocity_scale = solver.characteristic_speed_m_s
    if velocity_scale == 0.0:
        velocity_scale = 1.0
    gravity_vector = solver.gravity_vector_m_s2

    energy_before = solver.total_energy_j(before)
    energy_after = solver.total_energy_j(after)
    energy_residual = abs(energy_after - energy_before - drive_work_j) / (
        solver.mass_kg * velocity_scale**2
    )

    momentum_before = masses @ before.velocities_m_s
    momentum_after = masses @ after.velocities_m_s
    external_impulse = solver.mass_kg * gravity_vector * dt_s + support_impulse_ns.sum(
        axis=0
    )
    linear_residual = float(
        np.linalg.norm(momentum_after - momentum_before - external_impulse)
        / (solver.mass_kg * velocity_scale)
    )

    def moments(state: ChainState) -> float:
        return float(
            np.sum(
                masses
                * (
                    state.positions_m[:, 0] * state.velocities_m_s[:, 1]
                    - state.positions_m[:, 1] * state.velocities_m_s[:, 0]
                )
            )
        )

    gravity_moment_per_second = float(
        np.sum(masses * (after.positions_m[:, 0] * gravity_vector[1]))
    )
    support_moment = float(
        np.sum(
            after.positions_m[:, 0] * support_impulse_ns[:, 1]
            - after.positions_m[:, 1] * support_impulse_ns[:, 0]
        )
    )
    external_moment = gravity_moment_per_second * dt_s + support_moment
    angular_residual = abs(moments(after) - moments(before) - external_moment) / (
        solver.mass_kg * length * velocity_scale
    )
    return energy_residual, linear_residual, angular_residual


def run_free_fall_benchmark(
    timestep_s: float = 2e-4,
    *,
    links: int = 8,
    length_m: float = 1.0,
    total_mass_kg: float = 1.0,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    duration_s: float | None = None,
) -> FreeFallBenchmarkReport:
    """Benchmark 1: release a straight unsupported chain from rest in gravity.

    Preconditions:
        ``links`` and ``timestep_s`` are positive.
    """

    if links < 1:
        raise ValueError("links must be at least 1")
    if timestep_s <= 0.0:
        raise ValueError("timestep_s must be positive")
    topology = _uniform_chain_topology(links, length_m, total_mass_kg)
    solver = RattleSolver(topology, gravity_m_s2=gravity_m_s2)
    window = (
        0.5 * np.sqrt(length_m / gravity_m_s2) if duration_s is None else duration_s
    )
    steps = max(1, int(np.ceil(window / timestep_s)))

    start = _straight_chain_state(topology)
    state = start
    relative_start = start.positions_m[1:] - start.positions_m[0]
    max_tension = 0.0
    for _ in range(steps):
        step = solver.step(state, timestep_s)
        state = step.state
        max_tension = max(max_tension, float(np.max(np.abs(step.link_tensions_n))))

    relative_end = state.positions_m[1:] - state.positions_m[0]
    shape_drift = float(np.max(np.linalg.norm(relative_end - relative_start, axis=1)))
    accelerations = (state.velocities_m_s - start.velocities_m_s) / (steps * timestep_s)
    spread = float(np.max(np.ptp(accelerations, axis=0)))
    energy_residual, linear_residual, angular_residual = _normalised_residuals(
        solver, start, state, np.zeros_like(start.positions_m), steps * timestep_s
    )
    return FreeFallBenchmarkReport(
        timestep_s=timestep_s,
        duration_s=steps * timestep_s,
        links=links,
        total_mass_kg=float(topology.total_mass_kg),
        gravity_m_s2=gravity_m_s2,
        max_tension_n=max_tension,
        shape_drift_m=shape_drift,
        node_acceleration_spread_m_s2=spread,
        energy_residual=energy_residual,
        linear_momentum_residual=linear_residual,
        angular_momentum_residual=angular_residual,
    )


def _folded_u_topology(
    chords: int,
    leg_segments: int,
    length_m: float,
    total_mass_kg: float,
) -> tuple[ChainTopology, ChainState]:
    """Build the folded U-drop chain: two straight legs joined by a semicircle.

    Preconditions:
        ``chords`` is at least ``MINIMUM_U_DROP_CHORDS`` and ``leg_segments`` is
        at least 1, so the legs keep half the length left after the chords.
    """

    if chords < MINIMUM_U_DROP_CHORDS:
        raise ValueError(f"chords must be at least {MINIMUM_U_DROP_CHORDS}")
    if leg_segments < 1:
        raise ValueError("leg_segments must be at least 1")
    radius = SEMICIRCLE_RADIUS_FRACTION * length_m
    chord_length = 2.0 * radius * np.sin(np.pi / (2.0 * chords))
    leg_length = 0.5 * (length_m - chords * chord_length)
    if leg_length <= 0.0:
        raise ValueError("semicircle leaves no leg length for this chord count")

    leg_nodes = np.column_stack(
        (
            np.zeros(leg_segments + 1),
            -leg_length * np.arange(leg_segments + 1) / leg_segments,
        )
    )
    angles = np.pi + np.pi * np.arange(1, chords + 1) / chords
    arc_nodes = np.column_stack(
        (
            radius + radius * np.cos(angles),
            -leg_length + radius * np.sin(angles),
        )
    )
    rise_nodes = np.column_stack(
        (
            np.full(leg_segments, 2.0 * radius),
            -leg_length + leg_length * np.arange(1, leg_segments + 1) / leg_segments,
        )
    )
    positions = np.vstack((leg_nodes, arc_nodes, rise_nodes))

    links = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    topology = ChainTopology(
        link_lengths_m=links,
        node_masses_kg=np.full(positions.shape[0], total_mass_kg / positions.shape[0]),
        fixed_node_indices=(0,),
    )
    state = ChainState(positions_m=positions, velocities_m_s=np.zeros_like(positions))
    return topology, state


def run_supported_u_drop_benchmark(
    timestep_s: float = 1e-4,
    *,
    chords: int = MINIMUM_U_DROP_CHORDS,
    leg_segments: int = 3,
    length_m: float = 1.0,
    total_mass_kg: float = 1.0,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> SupportedDropBenchmarkReport:
    """Benchmark 2: release a folded chain from rest with one end fixed."""

    if timestep_s <= 0.0:
        raise ValueError("timestep_s must be positive")
    topology, start = _folded_u_topology(chords, leg_segments, length_m, total_mass_kg)
    solver = RattleSolver(topology, gravity_m_s2=gravity_m_s2)
    window = 0.5 * np.sqrt(length_m / gravity_m_s2)
    steps = max(1, int(np.ceil(window / timestep_s)))
    dt = timestep_s

    state = start
    accumulated_support = np.zeros_like(start.positions_m)
    max_drift = 0.0
    for _ in range(steps):
        step = solver.step(state, dt)
        state = step.state
        accumulated_support += step.support_impulse_ns
        measured = np.linalg.norm(np.diff(state.positions_m, axis=0), axis=1)
        drift = float(
            np.max(np.abs(measured - topology.link_lengths_m) / topology.link_lengths_m)
        )
        max_drift = max(max_drift, drift)

    energy_residual, _, _ = _normalised_residuals(
        solver, start, state, accumulated_support, steps * dt
    )
    momentum_change = topology.node_masses_kg @ state.velocities_m_s - (
        topology.node_masses_kg @ start.velocities_m_s
    )
    gravity_impulse = solver.mass_kg * solver.gravity_vector_m_s2 * steps * dt
    balance_impulse = momentum_change - gravity_impulse
    consistency = float(
        np.linalg.norm(accumulated_support.sum(axis=0) - balance_impulse)
        / (solver.mass_kg * solver.characteristic_speed_m_s)
    )
    return SupportedDropBenchmarkReport(
        timestep_s=dt,
        duration_s=steps * dt,
        chords=chords,
        leg_segments=leg_segments,
        links=topology.link_count,
        total_mass_kg=float(topology.total_mass_kg),
        gravity_m_s2=gravity_m_s2,
        support_impulse_ns=accumulated_support.sum(axis=0),
        support_impulse_norm_ns=float(np.linalg.norm(accumulated_support.sum(axis=0))),
        support_impulse_consistency_residual=consistency,
        max_relative_link_drift=max_drift,
        energy_residual=energy_residual,
    )


def _whip_topology(
    links: int,
    length_m: float,
    total_mass_kg: float,
    taper_ratio: float,
) -> ChainTopology:
    driveline_mass = (1.0 - WHIP_PAYLOAD_FRACTION) * total_mass_kg
    link_length = length_m / links
    midpoints_m = (np.arange(links) + 0.5) * link_length
    if taper_ratio == 1.0:
        shape = np.ones(links, dtype=np.float64)
    else:
        shape = 1.0 - (1.0 - 1.0 / taper_ratio) * midpoints_m / length_m
    weights = shape * link_length
    link_masses = driveline_mass * weights / np.sum(weights)

    node_masses = np.zeros(links + 1, dtype=np.float64)
    node_masses[:-1] += 0.5 * link_masses
    node_masses[1:] += 0.5 * link_masses
    node_masses[-1] += WHIP_PAYLOAD_FRACTION * total_mass_kg
    return ChainTopology(
        link_lengths_m=np.full(links, link_length, dtype=np.float64),
        node_masses_kg=node_masses,
    )


def _launch_state(
    topology: ChainTopology, launch_work_j: float, length_m: float
) -> tuple[ChainState, float]:
    distances = np.concatenate(([0.0], np.cumsum(topology.link_lengths_m)))
    profile = np.maximum(1.0 - LAUNCH_PROFILE_FRACTION * distances / length_m, 0.0) ** 2
    amplitude_squared = (
        2.0 * launch_work_j / float(np.sum(topology.node_masses_kg * profile**2))
    )
    velocities = np.zeros((topology.node_count, 2), dtype=np.float64)
    velocities[:, 1] = np.sqrt(amplitude_squared) * profile
    cumulative = np.concatenate(([0.0], np.cumsum(topology.link_lengths_m)))
    positions = np.column_stack((cumulative, np.zeros_like(cumulative)))
    state = ChainState(positions_m=positions, velocities_m_s=velocities)
    kinetic = 0.5 * float(
        np.sum(topology.node_masses_kg * np.sum(velocities**2, axis=1))
    )
    return state, kinetic


def _initial_tangency_error(state: ChainState, topology: ChainTopology) -> float:
    gaps = np.diff(state.positions_m, axis=0)
    velocity_gap = np.diff(state.velocities_m_s, axis=0)
    axial = np.sum(gaps * velocity_gap, axis=1)
    return float(np.max(np.abs(axial) / topology.link_lengths_m))


def _peak_tip_speed(
    solver: RattleSolver, state: ChainState, timestep_s: float, window_s: float
) -> tuple[float, float]:
    steps = max(1, int(np.ceil(window_s / timestep_s)))
    peak = float(np.linalg.norm(state.velocities_m_s[-1]))
    initial_energy = solver.total_energy_j(state)
    for _ in range(steps):
        state = solver.step(state, timestep_s).state
        peak = max(peak, float(np.linalg.norm(state.velocities_m_s[-1])))
    final_energy = solver.total_energy_j(state)
    return peak, abs(final_energy - initial_energy)


def run_tapered_whip_benchmark(
    timestep_s: float = 4e-4,
    *,
    links: int = 24,
    length_m: float = 1.0,
    total_mass_kg: float = 1.0,
    taper_ratio: float = DEFAULT_TAPER_RATIO,
    launch_work_j: float = DEFAULT_LAUNCH_WORK_J,
) -> WhipBenchmarkReport:
    """Benchmark 3: matched-work uniform vs linear 10:1 tapered whip.

    Preconditions:
        ``links`` is at least 2, ``taper_ratio`` is at least 1 and
        ``launch_work_j`` is positive.
    """

    if links < 2:
        raise ValueError("links must be at least 2")
    if taper_ratio < 1.0:
        raise ValueError("taper_ratio must be at least 1")
    if launch_work_j <= 0.0:
        raise ValueError("launch_work_j must be positive")
    if timestep_s <= 0.0:
        raise ValueError("timestep_s must be positive")

    uniform_topology = _whip_topology(links, length_m, total_mass_kg, 1.0)
    tapered_topology = _whip_topology(links, length_m, total_mass_kg, taper_ratio)
    uniform_state, uniform_work = _launch_state(
        uniform_topology, launch_work_j, length_m
    )
    tapered_state, tapered_work = _launch_state(
        tapered_topology, launch_work_j, length_m
    )

    velocity_scale = np.sqrt(2.0 * launch_work_j / total_mass_kg)
    window = 0.5 * length_m / velocity_scale
    uniform_solver = RattleSolver(uniform_topology, gravity_m_s2=0.0)
    tapered_solver = RattleSolver(tapered_topology, gravity_m_s2=0.0)

    uniform_peak, uniform_drift = _peak_tip_speed(
        uniform_solver, uniform_state, timestep_s, window
    )
    tapered_peak, tapered_drift = _peak_tip_speed(
        tapered_solver, tapered_state, timestep_s, window
    )
    energy_scale = total_mass_kg * velocity_scale**2
    return WhipBenchmarkReport(
        timestep_s=timestep_s,
        links=links,
        length_m=length_m,
        total_mass_kg=total_mass_kg,
        taper_ratio=taper_ratio,
        launch_work_j=launch_work_j,
        uniform_launch_work_j=uniform_work,
        tapered_launch_work_j=tapered_work,
        uniform_peak_tip_speed_m_s=uniform_peak,
        tapered_peak_tip_speed_m_s=tapered_peak,
        work_relative_mismatch=abs(uniform_work - tapered_work) / launch_work_j,
        amplification_ratio=tapered_peak / uniform_peak,
        max_initial_tangency_error=max(
            _initial_tangency_error(uniform_state, uniform_topology),
            _initial_tangency_error(tapered_state, tapered_topology),
        ),
        energy_residual=max(uniform_drift, tapered_drift) / energy_scale,
        window_s=window,
    )

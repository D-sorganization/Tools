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

The benchmarks run on the single canonical RATTLE kernel merged in #6565
(:mod:`shared.python.falling_chain.rattle_chain_model`); this module only
builds its meshes and reduces its runs to the panel reports. Uniform chains are
lumped by adjacent link length (half-link lumping), so refining the U-drop legs
or the semicircle chords independently converges to the same continuum chain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Final

import numpy as np

from ._validation import FloatArray, require_min_int, require_positive_real
from .mesh_contract import ChainMesh
from .rattle_chain_model import ChainRun, simulate
from .reports import (
    BalancePeaks,
    FreeFallBenchmarkReport,
    SupportedDropBenchmarkReport,
    WhipBenchmarkReport,
)

STANDARD_GRAVITY_M_S2: Final[float] = 9.80665  # m/s^2, ISO 80000-3 standard gravity
SEMICIRCLE_RADIUS_FRACTION: Final[float] = 1.0 / 20.0
MINIMUM_U_DROP_CHORDS: Final[int] = 8
WHIP_PAYLOAD_FRACTION: Final[float] = 0.1
DEFAULT_TAPER_RATIO: Final[float] = 10.0
DEFAULT_LAUNCH_WORK_J: Final[float] = 0.25
LAUNCH_PROFILE_FRACTION: Final[float] = 4.0
"""Coefficient of ``s`` in the transverse profile ``(1 - 4 s / L)_+^2``."""


def _peaks(run: ChainRun) -> BalancePeaks:
    return BalancePeaks(
        energy_residual=run.energy_residual,
        linear_momentum_residual=run.linear_residual,
        angular_momentum_residual=run.angular_residual,
        max_relative_link_drift=run.link_length_drift,
        max_tangency_error=run.tangency_error,
    )


def _half_link_masses(link_lengths_m: FloatArray, total_mass_kg: float) -> FloatArray:
    """Lump a uniform chain by adjacent link length.

    Each interior node carries half of each neighbouring link; end nodes
    carry half of their single link. Probing the U-drop with independent
    leg/chord refinement gates on this lumping.
    """
    density = total_mass_kg / float(np.sum(link_lengths_m))
    masses = np.empty(link_lengths_m.size + 1, dtype=np.float64)
    masses[0] = 0.5 * density * link_lengths_m[0]
    masses[-1] = 0.5 * density * link_lengths_m[-1]
    if link_lengths_m.size > 1:
        masses[1:-1] = 0.5 * density * (link_lengths_m[:-1] + link_lengths_m[1:])
    return masses


def _mesh(
    link_lengths_m: FloatArray,
    node_masses_kg: FloatArray,
    positions_m: FloatArray,
    velocities_m_s: FloatArray,
    gravity_m_s2: float,
    pinned: tuple[int, ...] = (),
) -> ChainMesh:
    """Build a validated canonical-kernel mesh from benchmark arrays."""
    return ChainMesh(
        lengths_m=link_lengths_m.tolist(),
        masses_kg=node_masses_kg.tolist(),
        positions=positions_m.tolist(),
        velocities=velocities_m_s.tolist(),
        pinned={index: positions_m[index].tolist() for index in pinned},
        gravity_mps2=gravity_m_s2,
    )


def _straight_positions(link_lengths_m: FloatArray) -> FloatArray:
    cumulative = np.concatenate(([0.0], np.cumsum(link_lengths_m)))
    return np.column_stack((cumulative, np.zeros_like(cumulative)))


def _free_fall_error(run: ChainRun, gravity: float) -> float:
    """Compare each mean acceleration since release from rest with gravity."""
    mean = run.velocities[1:] / run.time_s[1:, None, None]
    return float(np.max(np.hypot(mean[..., 0], mean[..., 1] + gravity)))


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
    links = require_min_int("links", links, 1)
    timestep_s = require_positive_real("timestep_s", timestep_s)
    length_m = require_positive_real("length_m", length_m)
    total_mass_kg = require_positive_real("total_mass_kg", total_mass_kg)
    gravity_m_s2 = require_positive_real("gravity_m_s2", gravity_m_s2)
    if duration_s is not None:
        duration_s = require_positive_real("duration_s", duration_s)

    link_lengths = np.full(links, length_m / links, dtype=np.float64)
    masses = _half_link_masses(link_lengths, total_mass_kg)
    positions = _straight_positions(link_lengths)
    velocities = np.zeros_like(positions)
    window = (
        0.5 * np.sqrt(length_m / gravity_m_s2) if duration_s is None else duration_s
    )
    run = simulate(
        _mesh(link_lengths, masses, positions, velocities, gravity_m_s2),
        timestep_s,
        window,
    )

    relative_start = positions[1:] - positions[0]
    final_positions = run.positions[-1]
    relative_end = final_positions[1:] - final_positions[0]
    shape_drift = float(np.max(np.linalg.norm(relative_end - relative_start, axis=1)))
    duration = float(run.time_s[-1])
    spread = (
        float(np.max(np.ptp(run.velocities[-1] / duration, axis=0)))
        if duration > 0
        else 0.0
    )
    return FreeFallBenchmarkReport(
        timestep_s=timestep_s,
        duration_s=duration,
        links=links,
        length_m=length_m,
        total_mass_kg=float(masses.sum()),
        gravity_m_s2=gravity_m_s2,
        max_tension_n=float(np.max(np.abs(run.link_tension_n), initial=0.0)),
        shape_drift_m=shape_drift,
        node_acceleration_spread_m_s2=spread,
        max_mean_acceleration_error_m_s2=_free_fall_error(run, gravity_m_s2),
        **asdict(_peaks(run)),
    )


def _folded_u_positions(chords: int, leg_segments: int, length_m: float) -> FloatArray:
    """Positions of the folded U-drop chain: two legs joined by a semicircle."""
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
        (radius + radius * np.cos(angles), -leg_length + radius * np.sin(angles))
    )
    rise_nodes = np.column_stack(
        (
            np.full(leg_segments, 2.0 * radius),
            -leg_length + leg_length * np.arange(1, leg_segments + 1) / leg_segments,
        )
    )
    return np.vstack((leg_nodes, arc_nodes, rise_nodes))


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
    dt = require_positive_real("timestep_s", timestep_s)
    chords = require_min_int("chords", chords, MINIMUM_U_DROP_CHORDS)
    leg_segments = require_min_int("leg_segments", leg_segments, 1)
    length_m = require_positive_real("length_m", length_m)
    total_mass_kg = require_positive_real("total_mass_kg", total_mass_kg)
    gravity_m_s2 = require_positive_real("gravity_m_s2", gravity_m_s2)

    positions = _folded_u_positions(chords, leg_segments, length_m)
    link_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    masses = _half_link_masses(
        np.asarray(link_lengths, dtype=np.float64), total_mass_kg
    )
    velocities = np.zeros_like(positions)
    mesh = _mesh(link_lengths, masses, positions, velocities, gravity_m_s2, pinned=(0,))
    window = 0.5 * np.sqrt(length_m / gravity_m_s2)
    run = simulate(mesh, dt, window)
    duration = float(run.time_s[-1])

    support_impulse = run.support_impulse_n[-1]
    momentum_change = masses @ run.velocities[-1] - masses @ velocities
    gravity_impulse = float(masses.sum()) * np.array([0.0, -gravity_m_s2]) * duration
    balance_impulse = momentum_change - gravity_impulse
    velocity_scale = run.v_c if run.v_c else 1.0
    consistency = float(
        np.hypot.reduce(support_impulse - balance_impulse)
        / (float(masses.sum()) * velocity_scale)
    )
    return SupportedDropBenchmarkReport(
        timestep_s=dt,
        duration_s=duration,
        chords=chords,
        leg_segments=leg_segments,
        links=int(link_lengths.size),
        total_mass_kg=float(masses.sum()),
        gravity_m_s2=gravity_m_s2,
        support_impulse_ns=np.asarray(support_impulse, dtype=np.float64),
        support_impulse_norm_ns=float(np.hypot.reduce(support_impulse)),
        support_impulse_consistency_residual=consistency,
        **asdict(_peaks(run)),
    )


def _whip_node_masses(
    links: int, length_m: float, total_mass_kg: float, taper_ratio: float
) -> FloatArray:
    """Half-link lumped whip masses for a linear base-to-tip taper."""
    driveline_mass = (1.0 - WHIP_PAYLOAD_FRACTION) * total_mass_kg
    link_length = length_m / links
    midpoints_m = (np.arange(links, dtype=np.float64) + 0.5) * link_length
    shape: FloatArray = (
        np.ones(links, dtype=np.float64)
        if taper_ratio == 1.0
        else np.asarray(
            1.0 - (1.0 - 1.0 / taper_ratio) * midpoints_m / length_m, dtype=np.float64
        )
    )
    weights = shape * link_length
    link_masses = driveline_mass * weights / np.sum(weights)
    node_masses = np.zeros(links + 1, dtype=np.float64)
    node_masses[:-1] += 0.5 * link_masses
    node_masses[1:] += 0.5 * link_masses
    node_masses[-1] += WHIP_PAYLOAD_FRACTION * total_mass_kg
    return node_masses


def _launch_velocities(
    node_masses_kg: FloatArray,
    link_lengths_m: FloatArray,
    launch_work_j: float,
    length_m: float,
) -> tuple[FloatArray, FloatArray, float]:
    """Tangency-consistent transverse launch velocities at matched work."""
    distances = np.concatenate(([0.0], np.cumsum(link_lengths_m)))
    profile = np.maximum(1.0 - LAUNCH_PROFILE_FRACTION * distances / length_m, 0.0) ** 2
    amplitude_squared = 2.0 * launch_work_j / float(np.sum(node_masses_kg * profile**2))
    velocities = np.zeros((node_masses_kg.size, 2), dtype=np.float64)
    velocities[:, 1] = np.sqrt(amplitude_squared) * profile
    kinetic = 0.5 * float(np.sum(node_masses_kg * np.sum(velocities**2, axis=1)))
    return _straight_positions(link_lengths_m), velocities, kinetic


def _initial_tangency_error(
    positions: FloatArray, velocities: FloatArray, link_lengths_m: FloatArray
) -> float:
    gaps = np.diff(positions, axis=0)
    axial = np.sum(gaps * np.diff(velocities, axis=0), axis=1)
    return float(np.max(np.abs(axial) / link_lengths_m))


@dataclass(frozen=True)
class _WhipCase:
    peak: float
    work: float
    tangency: float
    peaks: BalancePeaks


@dataclass(frozen=True)
class _WhipSetup:
    links: int
    length_m: float
    total_mass_kg: float
    launch_work_j: float
    timestep_s: float
    window_s: float


def _run_whip_case(setup: _WhipSetup, taper_ratio: float) -> _WhipCase:
    """Run one whip case on the canonical kernel; return peak, work, residuals."""
    links, length_m = setup.links, setup.length_m
    link_lengths = np.full(links, length_m / links, dtype=np.float64)
    masses = _whip_node_masses(links, length_m, setup.total_mass_kg, taper_ratio)
    positions, velocities, work = _launch_velocities(
        masses, link_lengths, setup.launch_work_j, length_m
    )
    tangency = _initial_tangency_error(positions, velocities, link_lengths)
    run = simulate(
        _mesh(link_lengths, masses, positions, velocities, 0.0),
        setup.timestep_s,
        setup.window_s,
    )
    tip_speeds = np.linalg.norm(run.velocities[:, -1], axis=1)
    return _WhipCase(float(tip_speeds.max()), work, tangency, _peaks(run))


def _combined_peaks(left: BalancePeaks, right: BalancePeaks) -> BalancePeaks:
    # Unlike built-in max, maximum propagates a NaN from either trajectory.
    other = asdict(right)
    return BalancePeaks(
        **{
            name: float(np.maximum(value, other[name]))
            for name, value in asdict(left).items()
        }
    )


def run_tapered_whip_benchmark(
    timestep_s: float = 2e-4,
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
    links = require_min_int("links", links, 2)
    timestep_s = require_positive_real("timestep_s", timestep_s)
    length_m = require_positive_real("length_m", length_m)
    total_mass_kg = require_positive_real("total_mass_kg", total_mass_kg)
    taper_ratio = require_positive_real("taper_ratio", taper_ratio)
    launch_work_j = require_positive_real("launch_work_j", launch_work_j)
    if taper_ratio < 1.0:
        raise ValueError("taper_ratio must be at least 1")

    velocity_scale = float(np.sqrt(2.0 * launch_work_j / total_mass_kg))
    window = 0.5 * length_m / velocity_scale
    setup = _WhipSetup(
        links, length_m, total_mass_kg, launch_work_j, timestep_s, window
    )
    uniform = _run_whip_case(setup, 1.0)
    tapered = _run_whip_case(setup, taper_ratio)
    return WhipBenchmarkReport(
        timestep_s=timestep_s,
        links=links,
        length_m=length_m,
        total_mass_kg=total_mass_kg,
        taper_ratio=taper_ratio,
        launch_work_j=launch_work_j,
        uniform_launch_work_j=uniform.work,
        tapered_launch_work_j=tapered.work,
        uniform_peak_tip_speed_m_s=uniform.peak,
        tapered_peak_tip_speed_m_s=tapered.peak,
        work_relative_mismatch=abs(uniform.work - tapered.work) / launch_work_j,
        amplification_ratio=tapered.peak / uniform.peak,
        max_initial_tangency_error=max(uniform.tangency, tapered.tangency),
        window_s=window,
        **asdict(_combined_peaks(uniform.peaks, tapered.peaks)),
    )

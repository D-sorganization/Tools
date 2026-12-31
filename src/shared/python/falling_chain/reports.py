# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Immutable benchmark report dataclasses for the falling-chain suite."""

from __future__ import annotations

from dataclasses import dataclass

from ._validation import FloatArray


@dataclass(frozen=True, kw_only=True)
class BalancePeaks:
    """Dimensionless maxima over every RATTLE sample, including launch."""

    energy_residual: float
    linear_momentum_residual: float
    angular_momentum_residual: float
    max_relative_link_drift: float
    max_tangency_error: float


@dataclass(frozen=True)
class FreeFallBenchmarkReport(BalancePeaks):
    """Measured outcome of the unsupported free-fall benchmark."""

    timestep_s: float
    duration_s: float
    links: int
    length_m: float
    total_mass_kg: float
    gravity_m_s2: float
    max_tension_n: float
    shape_drift_m: float
    node_acceleration_spread_m_s2: float
    max_mean_acceleration_error_m_s2: float  # max over nodes and t > 0 of |v(t)/t - g|


@dataclass(frozen=True)
class SupportedDropBenchmarkReport(BalancePeaks):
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


@dataclass(frozen=True)
class WhipBenchmarkReport(BalancePeaks):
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
    window_s: float

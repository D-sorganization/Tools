"""Analytic first-touch solutions for the one-dimensional impact audit."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from shared.python.golf_club import _coupled_impact_solver
from shared.python.golf_club.impact_coupling import CoupledImpactConfig, GripBoundary
from shared.python.golf_club.impact_coupling_audit import (
    CoupledImpactInitialState,
    audit_coupled_impact,
)
from tests.shared.python.golf_club.test_coupled_impact_audit import _config

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_critical_contact_releases_before_clearance() -> None:
    """Resolve the repeated root and the ensuing force-free coast in SI units."""
    config = _config()
    speed = config.head_speed_mps
    reduced_mass = 1 / (1 / config.head_mass_kg + 1 / config.ball_mass_kg)
    omega = math.sqrt(config.contact_stiffness_n_m / reduced_mass)
    critical_damping = 2 * reduced_mass * omega
    audit = audit_coupled_impact(
        replace(config, contact_damping_n_s_m=critical_damping)
    )

    # Compression = speed * t * exp(-omega*t). Force first vanishes at
    # omega*t = 2, with rebound speed speed/e² and 2/omega more to coast.
    restitution = math.exp(-2)
    impulse = reduced_mass * speed * (1 + restitution)
    assert audit.force_release_time_s == pytest.approx(2 / omega, rel=2e-6)
    assert audit.clearance_time_s == pytest.approx(4 / omega, rel=2e-6)
    assert audit.peak_contact_force_n == pytest.approx(critical_damping * speed)
    assert audit.contact_impulse_n_s == pytest.approx(impulse, rel=2e-6)

    # Residual spring energy at release is lost during clipped unloading.
    incident = 0.5 * reduced_mass * speed**2
    cutoff = 4 * incident * restitution**2
    viscous = incident * (1 - restitution**2) - cutoff
    ledger = audit.energy
    assert ledger.contact_cutoff_dissipation_j == pytest.approx(cutoff, rel=2e-5)
    assert ledger.contact_damping_dissipation_j == pytest.approx(viscous, rel=2e-6)


def test_finite_shaft_mode_balances_contact_in_a_moving_frame() -> None:
    """Two matched oscillators leave the head in uniform motion."""
    ball_mass, grip_mass = 0.045, 0.90  # kg
    approach, drift = 30.0, -2.0  # m/s in the fixed-anchor frame
    omega = 4000.0  # rad/s for each spring with the head held fixed
    config = CoupledImpactConfig(
        head_mass_kg=0.2,
        ball_mass_kg=ball_mass,
        head_speed_mps=approach,
        contact_stiffness_n_m=ball_mass * omega**2,
        contact_damping_n_s_m=0.0,
        shaft_stiffness_n_m=grip_mass * omega**2,
        grip=GripBoundary(grip_mass, 0.0, 0.0, "synthetic free grip"),
        dt_s=1e-6,
    )
    grip_speed = approach * ball_mass / grip_mass
    initial = CoupledImpactInitialState(
        head_velocity_mps=drift, grip_velocity_mps=drift + grip_speed
    )
    audit = audit_coupled_impact(config, initial_state=initial)

    # Both springs exert m_ball * approach * omega * sin(omega*t) on the
    # head, in opposite directions. The end masses reverse after half a cycle.
    assert audit.clearance_time_s == pytest.approx(math.pi / omega, rel=2e-7)
    assert audit.head_velocity_mps == pytest.approx(drift, abs=1e-6)
    assert audit.ball_velocity_mps == pytest.approx(drift + approach, rel=2e-7)
    assert audit.grip_velocity_mps == pytest.approx(drift - grip_speed, rel=2e-7)
    assert audit.contact_impulse_n_s == pytest.approx(
        2 * ball_mass * approach, rel=2e-7
    )
    assert audit.stored_spring_energy_j == pytest.approx(0.0, abs=1e-10)


def test_audit_refuses_an_unvalidated_initial_state() -> None:
    """A dictionary must not be silently treated as a relaxed start."""
    supplied: Any = {"head_velocity_mps": 1.0}
    with pytest.raises(TypeError, match="initial_state"):
        audit_coupled_impact(_config(), initial_state=supplied)


def test_reported_success_cannot_hide_a_nonfinite_terminal_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a nonfinite integrator result before constructing a physical ledger."""

    def invalid_solution(
        derivative: object, interval: object, start: np.ndarray, **options: object
    ) -> SimpleNamespace:
        states = np.column_stack((start, np.full_like(start, np.nan)))
        return SimpleNamespace(success=True, t_events=([0.001], []), y=states)

    monkeypatch.setattr(_coupled_impact_solver, "solve_ivp", invalid_solution)
    with pytest.raises(RuntimeError, match="nonfinite"):
        audit_coupled_impact(_config())

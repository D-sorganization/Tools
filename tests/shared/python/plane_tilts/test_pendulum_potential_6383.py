"""Absolute energy references for both Plane Tilts pendulum oracles (#6383)."""

from __future__ import annotations

import math

import pytest

from shared.python.plane_tilts._pendulum_potential import potential_energy_j
from shared.python.plane_tilts.pendulum_invariant_gate import (
    PendulumGateParams,
    PendulumInvariantError,
    PendulumState,
    audit_energy_conservation,
    hamiltonian_energy_j,
)
from shared.python.plane_tilts.tilt_double_pendulum_impact_kernel import (
    TiltPendulumParams,
    evaluate_energy,
)

pytestmark = pytest.mark.unit

# Unit masses at the ends of unit links give potential coefficients 16 and 8 J.
_GATE = PendulumGateParams(1, 1, 1, 1, 1, 1, 0, 0, gravity_m_s2=8)
_IMPACT = TiltPendulumParams(1, 1, 1, 1, g_m_s2=8)
_ANGLE = 2.0**-27


@pytest.mark.parametrize(
    ("theta1", "theta2", "expected_j"),
    [
        # At these angles the omitted tail of 1-cos(x) after x²/2 is
        # bounded by x⁴/24, below half a binary64 spacing even from below.
        (_ANGLE, 0.0, 2.0**-51),
        (0.0, -_ANGLE, 2.0**-52),
        (-_ANGLE, _ANGLE, 3 * 2.0**-52),
        (0.0, 2.0**-538, 2.0**-1074),
        # Half and a quarter of the least subnormal must round together.
        (2.0**-539, 2.0**-539, 2.0**-1074),
        (math.pi, -math.pi, 48.0),
        (0.0, -0.0, 0.0),
    ],
)
def test_absolute_link_potential(
    theta1: float, theta2: float, expected_j: float
) -> None:
    """A stationary state has only gravitational energy above equilibrium."""
    state = (theta1, theta2, 0.0, 0.0)
    assert potential_energy_j(8.0, (2.0, 1.0), (theta1, theta2)) == expected_j
    diagnostic = evaluate_energy(_IMPACT, state)
    assert diagnostic.potential_j == expected_j
    assert diagnostic.total_j == expected_j
    assert hamiltonian_energy_j(_GATE, PendulumState(*state), 0.0) == expected_j


def test_audit_detects_lost_potential_near_equilibrium() -> None:
    """A stepper that erases 2^-51 J exceeds the 1e-18 J absolute budget."""
    with pytest.raises(PendulumInvariantError, match="HAMILTONIAN_DRIFT_EXCEEDED"):
        audit_energy_conservation(
            _GATE,
            initial_state=PendulumState(_ANGLE, 0, 0, 0),
            tilt_rad=0.0,
            dt_s=0.001,
            n_steps=1,
            max_rel_drift_tol=1e-6,
            stepper=lambda *_: PendulumState(0, 0, 0, 0),
        )


def test_potential_just_below_a_subnormal_midpoint() -> None:
    """The strictly negative fourth-order correction decides the rounding."""
    angle = 2.0**-539
    state = (angle, angle, 0.0, 0.0)
    # 48 * angle²/2 is 1.5 times the smallest subnormal. The exact energy
    # lies strictly below that midpoint and above the smallest subnormal.
    expected_j = 2.0**-1074
    gate = PendulumGateParams(1, 1, 1, 1, 1, 1, 0, 0, gravity_m_s2=16)
    impact = TiltPendulumParams(1, 1, 1, 1, g_m_s2=16)
    assert hamiltonian_energy_j(gate, PendulumState(*state), 0.0) == expected_j
    assert evaluate_energy(impact, state).potential_j == expected_j


def test_subnormal_arm_at_inverted_equilibrium() -> None:
    """A tiny arm can require rescaling even when the deflection is large."""
    mass = 2.0**-1023
    gate = PendulumGateParams(1, 1, 1, 1, 1, mass, 0, 1, gravity_m_s2=8)
    inverted = PendulumState(0, math.pi, 0, 0)
    assert hamiltonian_energy_j(gate, inverted, 0) == 16 * mass

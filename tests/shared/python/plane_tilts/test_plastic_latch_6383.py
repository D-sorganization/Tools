"""Perfectly inelastic internal contacts in the Plane Tilts impact map."""

import math

import pytest

from shared.python.plane_tilts.tilt_double_pendulum_impact_kernel import (
    KernelDomainError,
    TiltPendulumParams,
    apply_impact_map,
    evaluate_energy,
)

pytestmark = pytest.mark.unit

_UNIT_LINKS = TiltPendulumParams(1, 1, 1, 1)
_APPROACH = (0.0, 0.0, -2.0, 1.0)


def test_plastic_latch_cannot_trigger_another_impact() -> None:
    """A locked pair has zero closing speed, even at the strict sign gate."""
    result = apply_impact_map(_UNIT_LINKS, _APPROACH, 0.0)
    with pytest.raises(KernelDomainError, match="not approaching"):
        apply_impact_map(_UNIT_LINKS, result.post_state, 0.0)


@pytest.mark.parametrize(
    ("first_rate", "second_rate", "expected"),
    [(-2, 1, -4 / 5), (-1, 1, -1 / 5), (-2, 3, 0.0), (1, 5, 13 / 5)],
)
def test_locked_rate_from_pivot_momentum(
    first_rate: int, second_rate: int, expected: float
) -> None:
    """Aligned unit links have L = 3ω₁ + 2ω₂ and locked inertia 5 kg m²."""
    pre = (0.5, 0.5, float(first_rate), float(second_rate))
    result = apply_impact_map(_UNIT_LINKS, pre, 0.0)
    assert result.post_state == (*pre[:2], expected, expected)
    assert result.pre_pivot_momentum_nms == 3 * first_rate + 2 * second_rate
    assert result.delta_energy_j == -((second_rate - first_rate) ** 2) / 10
    assert result.in_plane_impulse == (second_rate - first_rate) / 5
    if expected == 0:
        assert all(math.copysign(1, rate) == 1 for rate in result.post_state[2:])


def test_only_a_plastic_internal_latch_locks_the_rates() -> None:
    """A distal stop constrains tip speed and a rebounding latch separates."""
    stop = apply_impact_map(_UNIT_LINKS, (0.0, 0.0, 1.0, 2.0), 0.0, mode="distal_stop")
    assert stop.post_state == (0.0, 0.0, 1.0, -1.0)
    bounce = apply_impact_map(_UNIT_LINKS, (0.0, 0.0, -2.0, 3.0), 0.5)
    assert bounce.post_state == (0.0, 0.0, 1.0, -1.5)


def test_oblique_latch_with_equal_diagonal_inertias() -> None:
    """M11 = M22 = 4 gives equal momentum weights for any interlink angle."""
    params = TiltPendulumParams(3, 1, 1, 2, gamma_rad=0.25)
    result = apply_impact_map(params, (2.5, 0.0, -2.0, 1.0), 0.0)
    assert result.post_state == (2.5, 0.0, -0.5, -0.5)
    assert result.pre_pivot_momentum_nms == result.post_pivot_momentum_nms


def test_common_length_scale_cancels_before_rounding_the_locked_rate() -> None:
    """Changing both lengths scales angular momentum and inertia equally."""
    quantum = math.ulp(0.0)
    params = TiltPendulumParams(1, 1, 1 / 16, 1 / 16)
    pre = (0.0, 0.0, -2000 * quantum, 1000 * quantum)
    result = apply_impact_map(params, pre, 0.0)
    assert result.post_state[2:] == (-800 * quantum, -800 * quantum)


@pytest.mark.parametrize(
    ("distal_length", "first_rate", "second_rate"),
    [(0.3, -2.0, 3.0), (0.6, -3.0, 2.0), (0.15, -3.0, 10.0)],
)
def test_balanced_aligned_links_lock_at_rest(
    distal_length: float, first_rate: float, second_rate: float
) -> None:
    """For L₂/L₁ = 1, 2, ½ the momentum weights are 3:2, 4:6, 10:3."""
    params = TiltPendulumParams(1, 1, 0.3, distal_length)
    pre = (0.0, 0.0, first_rate, second_rate)
    result = apply_impact_map(params, pre, 0.0)
    assert result.post_state[2:] == (0.0, 0.0)
    assert result.pre_pivot_momentum_nms == result.post_pivot_momentum_nms == 0.0
    assert evaluate_energy(params, pre).pivot_ang_momentum_nms == 0.0


def test_lock_retains_a_single_ulp_of_unbalanced_motion() -> None:
    """The extra distal speed contributes exactly 2/5 of its value."""
    params = TiltPendulumParams(1, 1, 0.3, 0.3)
    pre = (0.0, 0.0, -2.0, math.nextafter(3.0, math.inf))
    result = apply_impact_map(params, pre, 0.0)
    expected = 2 * math.ulp(3.0) / 5
    assert result.post_state[2:] == (expected, expected)


def test_folded_pair_can_lock_at_rest_with_two_positive_rates() -> None:
    """At a half turn and L₂ = L₁/2 the momentum weights are 6 to −1."""
    params = TiltPendulumParams(1, 1, 0.3, 0.15)
    result = apply_impact_map(params, (math.pi, 0.0, 1.0, 6.0), 0.0)
    assert result.post_state == (math.pi, 0.0, 0.0, 0.0)
    assert result.pre_pivot_momentum_nms == result.post_pivot_momentum_nms == 0.0

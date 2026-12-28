"""Regression tests for start-point turnaround event guard (Tools#6571)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.astronaut_yoyo.yoyo_lab_model import (
    AxleYoyoParams,
    YoyoLabError,
    simulate_axle_yoyo,
)

_PR6568_L = 1.5379171586336606
_PR6568_CASE = AxleYoyoParams(
    initial_length_m=_PR6568_L,
    max_length_m=_PR6568_L,
    axle_radius_m=0.05,
    axle_inertia_kgm2=8.781686098285546e-05,
    mass_hand_kg=54.76649530507526,
    mass_axle_kg=1.3090986798480215,
    initial_spin_radps=0.0,
    initial_angular_rate_radps=9.510931657671723,
    initial_angle_rad=-2.4822334391972047,
    wrap_side=-1,
)


def test_pr6568_post_turnaround_excursion_when_l0_equals_max_length() -> None:
    """PR #6568 case integrates the post-turnaround inward excursion to ~0.014049 s."""
    run = simulate_axle_yoyo(_PR6568_CASE)
    assert run.turnaround is not None
    assert run.turnaround.time_s == pytest.approx(0.00702449175, rel=1e-6)
    assert run.termination_reason == "turnaround"
    assert run.time_s[-1] > run.turnaround.time_s
    assert run.time_s[-1] == pytest.approx(0.0140489835, rel=1e-6)
    seg2_lengths = run.length_m[_PR6568_CASE.samples_per_segment :]
    assert float(np.min(seg2_lengths)) < _PR6568_L - 1e-4
    assert run.conservation.within_tolerances


@pytest.mark.parametrize("sign", [1, -1])
def test_inward_launch_at_max_length_does_not_false_trigger_turnaround(
    sign: int,
) -> None:
    """Starting at l0 == L moving inward integrates cleanly without raising."""
    params = AxleYoyoParams(
        initial_length_m=_PR6568_L,
        max_length_m=_PR6568_L,
        axle_radius_m=0.05,
        axle_inertia_kgm2=8.781686098285546e-05,
        mass_hand_kg=54.76649530507526,
        mass_axle_kg=1.3090986798480215,
        initial_spin_radps=sign * 19.00122730012362,
        initial_angular_rate_radps=sign * 9.49029560137126,
        initial_angle_rad=-2.4804482613367456,
        wrap_side=sign,
    )
    run = simulate_axle_yoyo(params)
    assert run.turnaround is not None
    assert run.turnaround.time_s == pytest.approx(0.00702449175, rel=1e-6)
    assert run.turnaround.radial_vel_mps[0] > 0.0
    assert run.time_s[-1] == pytest.approx(0.0140489835, rel=1e-6)
    assert run.conservation.within_tolerances


@pytest.mark.parametrize("eps", [0.0, 1e-12, 1e-10, 1e-9, 1e-6])
def test_l0_near_max_length_and_outward_launch_integrate_second_segment(
    eps: float,
) -> None:
    """l0 at or within 1e-6 of L (inward or immediate outward) completes segment 2."""
    inward = replace(_PR6568_CASE, initial_length_m=_PR6568_L - eps)
    run_in = simulate_axle_yoyo(inward)
    assert run_in.turnaround is not None
    assert run_in.time_s[-1] - run_in.turnaround.time_s > 1e-3
    assert run_in.conservation.within_tolerances

    outward = AxleYoyoParams(
        initial_length_m=2.077731510647727 - eps,
        max_length_m=2.077731510647727,
        axle_radius_m=0.05,
        axle_inertia_kgm2=8.781686098285546e-05,
        mass_hand_kg=54.76649530507526,
        mass_axle_kg=1.3090986798480215,
        initial_spin_radps=14.968656668612354,
        initial_angular_rate_radps=12.772914677086696,
        initial_angle_rad=0.0,
        wrap_side=-1,
    )
    run_out = simulate_axle_yoyo(outward)
    assert run_out.turnaround is not None
    assert run_out.time_s[-1] > run_out.turnaround.time_s + 1e-4
    assert float(np.min(run_out.length_m)) < outward.max_length_m
    assert run_out.conservation.within_tolerances


@pytest.mark.parametrize("td0", [0.0, 0.8])
def test_boundary_contracts_hand_clearance_and_short_horizon(td0: float) -> None:
    """Rewinding at l0==2a still stops at t=0; short horizons terminate cleanly."""
    rew = AxleYoyoParams(
        initial_length_m=0.06,
        max_length_m=1.2,
        axle_radius_m=0.03,
        axle_inertia_kgm2=2.0e-4,
        mass_hand_kg=80.0,
        mass_axle_kg=0.25,
        initial_spin_radps=25.0,
        initial_angular_rate_radps=td0,
        wrap_side=1,
    )
    run_rew = simulate_axle_yoyo(rew)
    assert run_rew.termination_reason == "hand_clearance"
    assert run_rew.hand_clearance_time_s == pytest.approx(0.0, abs=1e-12)
    assert run_rew.time_s[-1] == pytest.approx(0.0, abs=1e-12)

    short = replace(_PR6568_CASE, max_duration_s=1e-5)
    run_short = simulate_axle_yoyo(short)
    assert run_short.termination_reason == "horizon"
    assert run_short.turnaround is None
    assert run_short.time_s[-1] == pytest.approx(1e-5, rel=1e-12)
    assert run_short.length_m[-1] < _PR6568_L
    assert run_short.conservation.within_tolerances

    at_turn = replace(_PR6568_CASE, max_duration_s=0.007024491749900118)
    run_turn = simulate_axle_yoyo(at_turn)
    assert run_turn.termination_reason == "horizon"
    assert run_turn.time_s[-1] == pytest.approx(0.007024491749900118, rel=1e-12)
    assert run_turn.conservation.within_tolerances


@pytest.mark.parametrize("rate", [-1.0, 1.0])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("angle", [0.0, 1.0])
def test_full_extension_rejects_equal_nonzero_rates(
    rate: float, side: int, angle: float
) -> None:
    """At equal nonzero rates the string would accelerate beyond full extension."""
    with pytest.raises(YoyoLabError, match="full extension"):
        simulate_axle_yoyo(
            AxleYoyoParams(
                1.0, 1.0, 0.03, 0.0002, 80.0, 0.25, rate, rate, angle, wrap_side=side
            )
        )


@pytest.mark.parametrize("side", [-1, 1])
def test_full_extension_accepts_exact_rest(side: int) -> None:
    """A stationary axle at the length limit has no reason to switch wraps."""
    params = replace(
        _PR6568_CASE,
        initial_length_m=_PR6568_CASE.max_length_m,
        initial_spin_radps=0.0,
        initial_angular_rate_radps=0.0,
        wrap_side=side,
    )
    run = simulate_axle_yoyo(params)
    assert run.termination_reason == "stationary"
    assert run.turnaround is None
    assert np.all(run.length_m == params.max_length_m)
    assert np.all(run.wrap_side == side)


@pytest.mark.parametrize(("spin", "rate"), [(1.0, 0.0), (0.0, 1.0), (1.0, -1.0)])
def test_full_extension_accepts_unequal_rates(spin: float, rate: float) -> None:
    """Choose the inward wrap so each launch rewinds before the short horizon."""
    params = replace(
        _PR6568_CASE,
        initial_length_m=_PR6568_CASE.max_length_m,
        initial_spin_radps=spin,
        initial_angular_rate_radps=rate,
        wrap_side=1 if spin > rate else -1,
        max_duration_s=1e-5,
    )
    run = simulate_axle_yoyo(params)
    assert run.termination_reason == "horizon"
    assert run.turnaround is None
    assert run.length_m[-1] < params.max_length_m


@pytest.mark.parametrize("rate", [-1.0, 1.0])
def test_interior_accepts_equal_nonzero_rates(rate: float) -> None:
    """A tangent launch still has room to pay out inside the length limit."""
    params = replace(
        _PR6568_CASE,
        initial_length_m=_PR6568_CASE.max_length_m / 2,
        initial_spin_radps=rate,
        initial_angular_rate_radps=rate,
        max_duration_s=1e-5,
    )
    assert simulate_axle_yoyo(params).termination_reason == "horizon"

"""Physics tests for Astronaut Yoyo axle-winding dynamics (Tools#6558)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.astronaut_yoyo import yoyo_lab_model as model
from src.astronaut_yoyo.yoyo_lab_model import AxleYoyoParams, YoyoLabError

BASE = AxleYoyoParams(
    0.25, 1.20, 0.03, 2.0e-4, 80.0, 0.25, 25.0, 0.8, 0.0, None, (0.05, -0.02), 20.0
)


def _run(**kw: Any) -> Any:
    return model.simulate_axle_yoyo(AxleYoyoParams(**(BASE.__dict__ | kw)))


@pytest.mark.parametrize(("spin", "wrap"), [(20.0, -1), (-20.0, 1)])
def test_mirrored_zero_tension_payout_both_spin_signs(spin: float, wrap: int) -> None:
    """Mirrored exact T==0 payout hits L_max at (L_max - l0)/(a*|omega0|)."""
    run = _run(initial_spin_radps=spin, initial_angular_rate_radps=0.0, wrap_side=wrap)
    a, l0, lm = BASE.axle_radius_m, BASE.initial_length_m, BASE.max_length_m
    t_turn = (lm - l0) / (a * abs(spin))
    t_clear = t_turn + (lm - 2.0 * a) / (a * abs(spin))
    assert not run.tether_slack and run.turnaround is not None
    assert run.turnaround.time_s == pytest.approx(t_turn, abs=1e-10)
    assert run.turnaround.wrap_sides == (wrap, -wrap)
    assert run.turnaround.spins_radps[1] == pytest.approx(spin, rel=1e-12)
    assert run.hand_clearance_time_s == pytest.approx(t_clear, abs=1e-10)
    assert run.termination_reason == "hand_clearance"
    assert np.max(np.abs(run.tension_n)) <= 1e-12 and run.conservation.within_tolerances


def test_smooth_kinematics_and_turnaround_jump() -> None:
    """Verify no-slip geometry, minimal-coordinate tension, and Mechanism A jump."""
    run = _run()
    a, lm, iner = BASE.axle_radius_m, BASE.max_length_m, BASE.axle_inertia_kgm2
    mu = BASE.mass_hand_kg * BASE.mass_axle_kg / (BASE.mass_hand_kg + BASE.mass_axle_kg)
    n = np.column_stack([np.cos(run.angle_rad), np.sin(run.angle_rad)])
    jn = np.column_stack([-np.sin(run.angle_rad), np.cos(run.angle_rad)])
    r_exp = run.length_m[:, None] * n + (run.wrap_side * a)[:, None] * jn
    v_n = (-run.wrap_side * a * run.spin_radps)[:, None] * n
    v_t = (run.length_m * run.angular_rate_radps)[:, None] * jn
    np.testing.assert_allclose(run.pos_hand - run.pos_axle, r_exp, atol=1e-12)
    np.testing.assert_allclose(run.vel_hand - run.vel_axle, v_n + v_t, atol=1e-12)
    t_exp = run.length_m * run.angular_rate_radps**2 / (1.0 / mu + a * a / iner)
    np.testing.assert_allclose(run.tension_n, t_exp, rtol=1e-11, atol=1e-12)
    ev = run.turnaround
    assert ev is not None and ev.radial_vel_mps[0] > 0.0
    assert ev.radial_vel_mps[1] == pytest.approx(-ev.radial_vel_mps[0], rel=1e-12)
    assert ev.tangential_vel_mps[1] == pytest.approx(
        ev.tangential_vel_mps[0], rel=1e-12
    )
    assert ev.spins_radps[1] == pytest.approx(ev.spins_radps[0], rel=1e-12)
    assert ev.wrap_sides[1] == -ev.wrap_sides[0]
    d_th = 2.0 * ev.wrap_sides[0] * math.atan2(a, lm)
    assert ev.angles_rad[1] - ev.angles_rad[0] == pytest.approx(d_th, abs=1e-12)
    assert max(ev.jump_disp_m) <= 1e-12 * lm


def test_conservation_and_zero_angular_momentum_cancellation() -> None:
    """Conserve P, H_COM, E within 1e-9, including exact H_COM,0 == 0 cancellation."""
    a, l0, iner = BASE.axle_radius_m, BASE.initial_length_m, BASE.axle_inertia_kgm2
    mu = BASE.mass_hand_kg * BASE.mass_axle_kg / (BASE.mass_hand_kg + BASE.mass_axle_kg)
    w0 = 30.0
    td0 = -(mu * a * a + iner) * w0 / (mu * l0 * l0)
    run = _run(initial_spin_radps=w0, initial_angular_rate_radps=td0)
    c = run.conservation
    assert run.turnaround is not None and run.termination_reason == "hand_clearance"
    assert abs(run.angular_momentum_com_nms[0]) <= 1e-14
    errs = (c.linear_momentum_error, c.angular_momentum_error, c.energy_error)
    assert max(errs) <= 1e-9 and c.max_jump_displacement_m <= 1e-12 * BASE.max_length_m
    assert c.within_tolerances


@pytest.mark.parametrize(
    ("spin", "orb", "l0"),
    [(25.0, 0.3, 0.12), (-25.0, -0.3, 0.12), (15.0, 0.4, 0.06), (-18.0, 0.25, 0.10)],
)
def test_loaded_taut_rewind_reaches_hand_clearance_before_spin_zero(
    spin: float, orb: float, l0: float
) -> None:
    """Loaded T>0 launches reach l_min=2a on rewind without spin crossing zero."""
    run = _run(
        initial_spin_radps=spin, initial_angular_rate_radps=orb, initial_length_m=l0
    )
    assert run.turnaround is not None and not run.tether_slack
    assert run.termination_reason == "hand_clearance"
    assert run.length_m[-1] == pytest.approx(2.0 * BASE.axle_radius_m, abs=1e-9)
    assert not run.spin_crossed_zero
    assert np.all(np.sign(run.spin_radps) == math.copysign(1.0, spin))
    assert np.all(run.tension_n > 0.0) and run.conservation.within_tolerances


def test_slack_detector_contract() -> None:
    """Confirm slack only on strict T < -eps_T; handle grazing and neutral cases."""
    d, eps, tol = model.detect_slack_onset, 1e-8, 1e-11
    assert d(0.0, 2.0, lambda t: (t - 1.0) ** 2, eps, tol) is None
    assert d(0.0, 2.0, lambda _t: 0.0, eps, tol) is None
    assert d(0.0, 2.0, lambda _t: -0.5 * eps, eps, tol) is None
    assert d(0.3, 2.0, lambda _t: -2.0 * eps, eps, tol) == 0.3
    assert d(0.0, 2.0, lambda t: 0.75 - t, eps, tol) == pytest.approx(0.75, abs=1e-10)
    neu = lambda t: 0.0 if t <= 1.2 else -((t - 1.2) ** 2)  # noqa: E731
    assert d(0.0, 2.0, neu, eps, tol) == pytest.approx(1.2, abs=1e-9)


def test_exact_rest_and_fail_closed_preconditions() -> None:
    """Exact rest takes stationary branch; bad types/NaN/inf/ranges fail closed."""
    r = _run(initial_spin_radps=0.0, initial_angular_rate_radps=0.0, max_duration_s=2.0)
    assert r.termination_reason == "stationary" and r.turnaround is None
    assert not r.tether_slack and np.all(r.length_m == BASE.initial_length_m)
    assert np.all(r.spin_radps == 0.0) and r.conservation.within_tolerances
    k1 = "axle_radius_m axle_radius_m axle_inertia_kgm2 mass_hand_kg mass_axle_kg"
    k2 = "max_length_m initial_length_m initial_length_m initial_spin_radps"
    k3 = "initial_spin_radps wrap_side wrap_side drift_mps samples_per_segment"
    v1: tuple[Any, ...] = (True, 0.0, -1.0, math.nan, math.inf, 0.06, 0.05, 1.5)
    v2: tuple[Any, ...] = (math.nan, False, 0, True, (0.0, math.inf), 1, 0.0)
    for k, v in zip(
        (*f"{k1} {k2} {k3}".split(), "max_duration_s"), (*v1, *v2), strict=True
    ):
        with pytest.raises(YoyoLabError):
            _run(**{k: v})


# Full-extension, inward launch from the #6568 exact-head review (#6571).
LIMIT_M = 1.5379171586336606
REVIEW_CASE = AxleYoyoParams(
    initial_length_m=LIMIT_M,
    max_length_m=LIMIT_M,
    axle_radius_m=0.05,
    axle_inertia_kgm2=8.781686098285546e-05,
    mass_hand_kg=54.76649530507526,
    mass_axle_kg=1.3090986798480215,
    initial_spin_radps=0.0,
    initial_angular_rate_radps=9.510931657671723,
    initial_angle_rad=-2.4822334391972047,
    wrap_side=-1,
)


@pytest.mark.parametrize("side", [-1, 1])
def test_inward_departure_at_full_extension_is_not_a_return(side: int) -> None:
    """Changing wrap reverses the length, orbital-rate and spin equations."""
    params = replace(
        REVIEW_CASE,
        wrap_side=side,
        initial_angular_rate_radps=-side * REVIEW_CASE.initial_angular_rate_radps,
    )
    run = model.simulate_axle_yoyo(params)
    assert run.turnaround is not None
    assert run.termination_reason == "turnaround"
    assert run.turnaround.time_s > 0
    assert run.time_s[-1] == pytest.approx(2 * run.turnaround.time_s, abs=1e-10)
    count = params.samples_per_segment
    assert np.all(np.diff(run.time_s[count:]) > 0)
    assert np.min(run.length_m[count:]) < LIMIT_M
    np.testing.assert_allclose(
        run.length_m[count:], run.length_m[:count][::-1], rtol=0, atol=1e-10
    )
    assert run.conservation.within_tolerances


def test_remaining_payout_below_previous_length_cutoff_is_not_discarded() -> None:
    """Zero orbital rate gives exact constant-speed payout up to full extension."""
    start = BASE.max_length_m - 2.0**-41
    run = _run(initial_length_m=start, initial_angular_rate_radps=0.0)
    speed = BASE.axle_radius_m * BASE.initial_spin_radps
    assert run.turnaround is not None
    assert run.turnaround.time_s > 0.0
    assert run.turnaround.time_s == pytest.approx(
        (BASE.max_length_m - start) / speed, abs=1e-15
    )

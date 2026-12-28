"""Physics tests for Astronaut Yoyo axle-winding dynamics (Tools#6558)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from src.astronaut_yoyo import _axle_events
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


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("sign", [-1, 1])
def test_near_neutral_rewind_after_finite_payout(sign: int) -> None:
    """A trial near the zero-length pole must neither corrupt energy nor end early."""
    # Starting partway out changes the DOP853 step history. At full extension
    # alone, unbounded steps can miss the pole by a CPU-dependent rounding bit.
    radius = 2.0**-5
    run = _run(
        initial_length_m=0.5,
        max_length_m=1.0,
        axle_radius_m=radius,
        axle_inertia_kgm2=1.5 * radius**2,
        mass_hand_kg=1.0,
        mass_axle_kg=1.0,
        initial_spin_radps=sign / radius,
        initial_angular_rate_radps=sign * 2.0**-60,
        initial_angle_rad=sign * 0.75,
        drift_mps=(0.0, 0.0),
    )
    assert run.turnaround is not None
    assert run.termination_reason == "hand_clearance"
    assert run.hand_clearance_time_s == pytest.approx(1.4375, abs=1e-12)
    assert run.conservation.within_tolerances


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf, True])
@pytest.mark.parametrize("sample", [0.0, 0.25, 257 / 512])
def test_slack_rejects_invalid_tension_samples(sample: float, invalid: float) -> None:
    """Check the initial sample, an interior scan point and the first root probe."""

    def tension(time_s: float) -> float:
        return invalid if time_s == sample else 257 / 512 - time_s

    with pytest.raises(YoyoLabError, match="tension"):
        model.detect_slack_onset(0.0, 1.0, tension, 1e-8, 1e-11)


def test_slack_requires_a_preceding_zero_after_unconfirmed_compression() -> None:
    """The threshold crossing cannot substitute for missing zero-tension data."""
    with pytest.raises(YoyoLabError, match="zero"):
        model.detect_slack_onset(0.0, 1.0, lambda t: -0.5 - t, 1.0, 1e-11)


def test_slack_refuses_a_boundary_below_clock_resolution() -> None:
    """Adjacent timestamps are one second apart at 2**52 seconds."""
    start = 2.0**52
    with pytest.raises(YoyoLabError, match="resolution"):
        model.detect_slack_onset(
            start, start + 256, lambda t: 0.5 - (t - start), 0, 0.25
        )


def test_slack_stops_sampling_after_confirmed_compression() -> None:
    """Taut-branch evaluations past confirmation may be physically undefined."""

    def tension(time_s: float) -> float:
        if time_s > 0.5 + 1 / 256:
            raise AssertionError("sampled past strict compression")
        return 0.5 - time_s

    onset = model.detect_slack_onset(0.0, 1.0, tension, 0.0, 1e-11)
    assert onset == pytest.approx(0.5, abs=1e-11, rel=0)


def test_slack_event_cannot_replace_missing_compression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An event label alone cannot establish slack on a loaded payout."""
    monkeypatch.setattr(_axle_events, "resolve_event", lambda _times: "slack")
    with pytest.raises(YoyoLabError, match="compression"):
        _run(max_duration_s=0.001)


def test_slack_discards_an_unconfirmed_dip_before_a_neutral_interval() -> None:
    """The later zero plateau ends at 3/4 s, before confirmed compression."""

    def tension(time_s: float) -> float:
        return min(0.0, max(-1 / 8, time_s - 0.5), 0.75 - time_s)

    onset = model.detect_slack_onset(0.0, 1.0, tension, 1 / 8, 1e-11)
    assert onset == pytest.approx(0.75, abs=1e-11, rel=0)


@pytest.mark.parametrize("boundary", [0.0, 0.00011, 0.00025])
def test_slack_trajectory_stops_at_confirmed_zero(
    monkeypatch: pytest.MonkeyPatch, boundary: float
) -> None:
    """An earlier confirmed boundary ends the branch, even at time zero."""
    monkeypatch.setattr(_axle_events, "resolve_event", lambda _times: "slack")
    monkeypatch.setattr(model, "detect_slack_onset", lambda *_args: boundary)
    run = _run(max_duration_s=0.001)
    assert run.tether_slack and run.slack_time_s == boundary
    assert run.time_s[-1] == boundary


def test_slack_scan_visits_resolvable_times_in_order() -> None:
    """A seven-step clock interval offers only eight distinct timestamps."""
    start = 0.1
    step = math.ulp(start)
    samples: list[float] = []

    def neutral(time_s: float) -> float:
        samples.append(time_s)
        return 0.0

    assert model.detect_slack_onset(start, start + 7 * step, neutral, 0, step) is None
    assert samples == [start + index * step for index in range(8)]


@pytest.mark.parametrize("boundary", [0.0, 0.5, 0.75])
def test_slack_preserves_exact_zero_before_compression(boundary: float) -> None:
    """A measured zero must not move into compression at the final midpoint."""
    onset = model.detect_slack_onset(0.0, 1.0, lambda t: boundary - t, 0.0, 1e-11)
    assert onset == boundary


def test_slack_ends_on_taut_side_of_inexact_boundary() -> None:
    """A non-dyadic root still needs a nonnegative last taut sample."""
    tolerance = 2.0**-38
    onset = model.detect_slack_onset(0.0, 1.0, lambda t: 1 - 3 * t, 0.0, tolerance)
    assert onset is not None
    assert 0.0 <= 1 - 3 * onset <= 3 * tolerance

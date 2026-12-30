"""Exact mass and inertia scaling fixtures for the two axle engines (#6558)."""

from __future__ import annotations

import math
import subprocess
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from src.astronaut_yoyo import _axle_events as events
from src.astronaut_yoyo import yoyo_lab_model as model

from ._simulation import simulate


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("exponent", [-600, 0, 600])
@pytest.mark.parametrize("side", [-1, 1])
def test_loaded_clearance_scales_with_mass(
    engine: str, exponent: int, side: int
) -> None:
    """At clearance, mu = 3m/4, a²/I = 1/mu and l theta'² = 2."""
    mass = 2.0**exponent
    params = model.AxleYoyoParams(
        initial_length_m=0.5,
        max_length_m=1.0,
        axle_radius_m=0.25,
        axle_inertia_kgm2=3 * mass / 64,
        mass_hand_kg=3 * mass,
        mass_axle_kg=mass,
        initial_spin_radps=4.0 * side,
        initial_angular_rate_radps=2.0 * side,
        wrap_side=side,
        samples_per_segment=2,
    )
    run = simulate(params, engine)
    assert run["hand_clearance_time_s"] == 0
    np.testing.assert_array_equal(run["tension_n"], 3 * mass / 4)
    # mu (l² theta' + a² omega) + I omega = side (9m/16 + 3m/16).
    np.testing.assert_array_equal(run["angular_momentum_com_nms"], side * 3 * mass / 4)
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize(
    "exponent, diagnostic", [(1023, "total mass"), (-1074, "reduced mass")]
)
def test_unresolved_mass_cannot_certify_rest(
    engine: str, exponent: int, diagnostic: str
) -> None:
    """Finite inputs alone cannot establish finite barycentric diagnostics."""
    mass = 2.0**exponent
    params = model.AxleYoyoParams(0.5, 1.0, 0.25, 1.0, mass, mass, 0.0)
    _assert_rejected(params, engine, diagnostic)


def _assert_rejected(
    params: model.AxleYoyoParams, engine: str, diagnostic: str
) -> None:
    if engine == "python":
        with pytest.raises(model.YoyoLabError, match=diagnostic):
            simulate(params, engine)
    else:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            simulate(params, engine)
        assert f"RangeError: {diagnostic}" in caught.value.stderr.decode()


def _angular_launch(exponent: int) -> model.AxleYoyoParams:
    # At inbound clearance the tangent speed is 1 m/s, spin is zero,
    # mu = 2**899 kg and V = 1/2 m/s. No integration error is involved.
    length = 2.0**exponent
    return model.AxleYoyoParams(
        initial_length_m=length,
        max_length_m=2 * length,
        axle_radius_m=length / 2,
        axle_inertia_kgm2=1.0,
        mass_hand_kg=2.0**900,
        mass_axle_kg=2.0**900,
        initial_spin_radps=0.0,
        initial_angular_rate_radps=1 / length,
        wrap_side=-1,
        samples_per_segment=2,
    )


def _balanced_clearance(length_power: int, mass_power: int) -> model.AxleYoyoParams:
    # Unit tangential speed, zero spin and I = mu*a² make T = mu/(2*l).
    # Construct I by exponent addition because a² itself need not fit.
    mass = 2.0 ** (mass_power + 1)
    return replace(
        _angular_launch(length_power),
        mass_hand_kg=mass,
        mass_axle_kg=mass,
        axle_inertia_kgm2=2.0 ** (mass_power + 2 * length_power - 2),
    )


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize(
    "powers", [(0, -1024), (600, -200), (-600, 200), (512, -561), (-512, 512)]
)
def test_loaded_tension_survives_unrepresentable_intermediates(
    engine: str, powers: tuple[int, int]
) -> None:
    """A divergent reciprocal mass or unresolved a² must not erase load."""
    params = _balanced_clearance(*powers)
    with np.errstate(over="raise", invalid="raise"):
        run = simulate(params, engine)
    assert run["hand_clearance_time_s"] == 0
    np.testing.assert_array_equal(run["tension_n"], 2.0 ** (powers[1] - powers[0] - 1))
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("powers", [(512, -562), (-512, 513), (512, -600), (-512, 600)])
def test_unrepresentable_load_cannot_be_certified(
    engine: str, powers: tuple[int, int]
) -> None:
    """Reject the half-subnormal tie, the first overflowing power and beyond."""
    with np.errstate(over="raise", invalid="raise"):
        _assert_rejected(_balanced_clearance(*powers), engine, "tension")


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize(
    "length_power, mass, moment",
    [
        (512, 2.0, 2 / 3),
        (512, 2.0, math.nextafter(2 / 3, math.inf)),
        (-512, 3.0, math.nextafter(6.0, 0.0)),
        (-512, 2.5, 10.0 - 2 * math.ulp(10.0)),
    ],
)
def test_tension_rounds_once_at_force_limits(
    engine: str, length_power: int, mass: float, moment: float
) -> None:
    """The exact quotient can cross a limit during intermediate rounding."""
    # At unit tangential speed T = 2**power * mass * moment / (mass + moment).
    power = -1074 if length_power > 0 else 1023
    body_mass = math.ldexp(mass, power + length_power + 1)
    params = replace(
        _angular_launch(length_power),
        mass_hand_kg=body_mass,
        mass_axle_kg=body_mass,
        axle_inertia_kgm2=math.ldexp(moment, power + 3 * length_power - 2),
    )
    exact = Fraction(2) ** power / (1 / Fraction(mass) + 1 / Fraction(moment))
    try:
        expected = float(exact)
    except OverflowError:
        expected = math.inf
    if expected == 0 or not math.isfinite(expected):
        _assert_rejected(params, engine, "tension")
    else:
        run = simulate(params, engine)
        np.testing.assert_array_equal(run["tension_n"], expected)


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_last_finite_power_of_two_angular_scale(engine: str) -> None:
    """The scale MLV = 2**1023 and H = 2**1021 are both representable."""
    run = simulate(_angular_launch(122), engine)
    assert run["hand_clearance_time_s"] == 0
    np.testing.assert_array_equal(run["angular_momentum_com_nms"], 2.0**1021)
    assert run["conservation"]["angular_momentum_error"] == 0
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize(
    "exponent, diagnostic", [(123, "angular scale"), (125, "angular momentum")]
)
def test_unresolved_angular_diagnostics_fail_closed(
    engine: str, exponent: int, diagnostic: str
) -> None:
    """MLV = 2**(901+k) overflows two powers before H = 2**(899+k)."""
    with np.errstate(over="raise", invalid="raise"):
        _assert_rejected(_angular_launch(exponent), engine, diagnostic)


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_collapsed_angular_scale_fails_closed(engine: str) -> None:
    """With V = 1/2 m/s, MLV = 2**-1099 rounds to zero despite motion."""
    mass = 2.0**-900
    launch = replace(_angular_launch(-200), mass_hand_kg=mass, mass_axle_kg=mass)
    _assert_rejected(launch, engine, "angular scale")


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("exponent", [-512, 512])
def test_inbound_clearance_uses_si_velocity_before_squaring(
    engine: str, side: int, exponent: int
) -> None:
    """Either l² or rate² overflows, but l*rate is exactly ±1 and I=a²."""
    length = 2.0**exponent
    params = replace(
        _angular_launch(exponent),
        mass_hand_kg=2.0,
        mass_axle_kg=2.0,
        axle_inertia_kgm2=(length / 2) ** 2,
        initial_angular_rate_radps=-side / length,
        wrap_side=side,
    )
    run = simulate(params, engine)
    assert run["termination_reason"] == "hand_clearance"
    assert run["hand_clearance_time_s"] == 0
    np.testing.assert_array_equal(run["time_s"], [0, 0])
    np.testing.assert_array_equal(run["tension_n"], 0.5 / length)
    np.testing.assert_array_equal(run["angular_momentum_com_nms"], -side * length)
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("scale", [True, False, -1.0, 0.0, np.inf, np.nan])
def test_slack_scale_requires_a_positive_real(scale: float) -> None:
    """Invalid velocity scales cannot define the compression threshold."""
    with pytest.raises(model.YoyoLabError, match="v_scale_mps"):
        model.slack_threshold_n(_angular_launch(0), scale)


@pytest.mark.parametrize("span", [(False, 1, 1), (0, True, 1), (0, 1, True)])
def test_solver_times_cannot_be_flags(span: tuple[float, float, float]) -> None:
    """Reject booleans that compare as zero or one in the solver interval."""
    with pytest.raises(model.YoyoLabError, match="solver span"):
        events.solver_span(*span)


@pytest.mark.parametrize(
    "geometry,rates",
    [
        ((True, 0.25), (1, 0)),
        ((3, True), (1, 0)),
        ((3, 1), (True, 0)),
        ((3, 1), (1, False)),
    ],
)
def test_impact_rejects_flags(
    geometry: tuple[float, float], rates: tuple[float, float]
) -> None:
    """Reject booleans before constructing any tangent-frame projection."""
    with pytest.raises(ValueError, match="finite"):
        events.impact_components(geometry, rates, 1)


def _neutral_launch() -> model.AxleYoyoParams:
    return model.AxleYoyoParams(
        initial_length_m=1.0,
        max_length_m=2.0,
        axle_radius_m=0.25,
        axle_inertia_kgm2=0.125,
        mass_hand_kg=1.0,
        mass_axle_kg=5.0,
        initial_spin_radps=4.0,
        samples_per_segment=2,
    )


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("exponent", [-600, 600])
@pytest.mark.parametrize("spin,rate", [(4.0, 0.0), (4.0, 0.125), (-4.0, -0.125)])
def test_linear_momentum_residual_is_mass_invariant(
    engine: str, exponent: int, spin: float, rate: float
) -> None:
    """Scaling both masses and inertia leaves the trajectory and ΔP/MV fixed."""
    # The 1:5 mass split rounds differently on the two bodies. The impulse
    # rotates that rounding residual, so the norm must retain a nonzero value.
    launch = replace(
        _neutral_launch(),
        initial_spin_radps=spin,
        initial_angular_rate_radps=rate,
        samples_per_segment=17,
    )
    mass = 2.0**exponent
    scaled = replace(
        launch, mass_hand_kg=mass, mass_axle_kg=5 * mass, axle_inertia_kgm2=mass / 8
    )
    baseline = simulate(launch, engine)
    reference = baseline["conservation"]["linear_momentum_error"]
    assert reference > 0
    # DOP853 deliberately probes nextafter(0, +inf) at launch. Compare
    # the complete loaded residual directly, retaining traps for neutral motion.
    with np.errstate(
        over="raise", invalid="raise", under="raise" if rate == 0 else "ignore"
    ):
        run = simulate(scaled, engine)
    assert (
        run["turnaround"] is not None and run["termination_reason"] == "hand_clearance"
    )
    if rate == 0:
        assert run["turnaround"]["time_s"] == 1
        assert run["hand_clearance_time_s"] == 2.5
    else:
        assert np.all(np.asarray(run["tension_n"]) > 0)
        assert not run["spin_crossed_zero"]
    for field in ("time_s", "spin_radps", "vel_hand", "vel_axle"):
        np.testing.assert_array_equal(run[field], baseline[field])
    assert run["conservation"]["linear_momentum_error"] == reference
    assert run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
def test_jump_gate_preserves_small_displacements(engine: str) -> None:
    """A coarse angle can break continuity even on a very short tether."""
    # At this many turns, rounding the new tangent angle makes the measured
    # jump exceed 1e-12 L. Changing length units must not hide that defect.
    launch = replace(_neutral_launch(), initial_angle_rad=2.0**19)
    scale = 2.0**-508
    short = replace(
        launch,
        initial_length_m=scale,
        max_length_m=2 * scale,
        axle_radius_m=scale / 4,
        axle_inertia_kgm2=scale**2 / 8,
    )
    expected = np.asarray(simulate(launch, engine)["turnaround"]["jump_disp_m"])
    assert max(expected) > 1e-12 * launch.max_length_m
    run = simulate(short, engine)
    np.testing.assert_array_equal(run["turnaround"]["jump_disp_m"], expected * scale)
    assert not run["conservation"]["within_tolerances"]


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize(
    "powers",
    [
        (512, -200, 0),
        (480, 64, -2),
        (-490, -96, 2),
        # The SI multiplier of the slack event rounds to zero, but the
        # launch tension is exactly two units of 2**-1074 N.
        (256, -812, -2),
    ],
)
def test_loaded_flight_preserves_dimensionless_inertia(
    engine: str, powers: tuple[int, int, int]
) -> None:
    """Scaling lengths and times together must preserve the loaded trajectory."""
    length_power, mass_power, moment_power = powers
    radius, total = 2.0**length_power, 2.0**mass_power
    # I/(M a²) is exact even when a² or M a² is outside binary64.
    reference = model.AxleYoyoParams(
        4.0,
        8.0,
        1.0,
        2.0**moment_power,
        0.5,
        0.5,
        0.0,
        0.25,
        wrap_side=1,
        max_duration_s=1.0,
        samples_per_segment=9,
    )
    scaled = replace(
        reference,
        initial_length_m=4 * radius,
        max_length_m=8 * radius,
        axle_radius_m=radius,
        axle_inertia_kgm2=2.0 ** (moment_power + mass_power + 2 * length_power),
        mass_hand_kg=total / 2,
        mass_axle_kg=total / 2,
        initial_angular_rate_radps=0.25 / radius,
        max_duration_s=radius,
    )
    baseline = simulate(reference, engine)
    run = simulate(scaled, engine)
    assert not run["tether_slack"]
    assert run["termination_reason"] == "horizon"
    assert run["conservation"]["within_tolerances"]
    for field, factor in (
        ("length_m", radius),
        ("spin_radps", 1 / radius),
        ("tension_n", total / radius),
    ):
        np.testing.assert_array_equal(run[field], np.asarray(baseline[field]) * factor)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("power", [-1074, 1021, 1023])
def test_unresolved_inertia_cannot_drive_a_loaded_step(engine: str, power: int) -> None:
    """The solver must not silently substitute a zero or infinite inertia."""
    radius = 2.0 if power < 0 else 0.5
    params = model.AxleYoyoParams(
        4 * radius,
        8 * radius,
        radius,
        2.0**power,
        0.5,
        0.5,
        0.0,
        1.0,
        wrap_side=1,
        max_duration_s=0.25,
        samples_per_segment=3,
    )
    _assert_rejected(params, engine, "scaled inertia")

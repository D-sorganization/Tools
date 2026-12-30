"""Exact mass and inertia scaling fixtures for the two axle engines (#6558)."""

from __future__ import annotations

import subprocess
from dataclasses import replace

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
@pytest.mark.parametrize("powers", [(512, -600), (-512, 600)])
def test_unrepresentable_load_cannot_be_certified(
    engine: str, powers: tuple[int, int]
) -> None:
    """T equals 2**-1113 or 2**1111 N, outside positive binary64."""
    with np.errstate(over="raise", invalid="raise"):
        _assert_rejected(_balanced_clearance(*powers), engine, "tension")

"""Spin-energy scaling across exact changes of mass, length and time (#6558)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.astronaut_yoyo import yoyo_lab_model as model

from ._simulation import simulate


def _launch(power: int, sign: int, loaded: bool) -> model.AxleYoyoParams:
    # With I = mu*a² and a*omega = ±1, both spin and radial motion
    # contribute mu/2 joules. Choose mass so I remains normal.
    mass_power = -128 if power > 0 else 128 if power < 0 else 0
    radius = 2.0**power
    mass = 2.0**mass_power
    spin = sign / radius
    return model.AxleYoyoParams(
        initial_length_m=4 * radius,
        max_length_m=8 * radius,
        axle_radius_m=radius,
        axle_inertia_kgm2=2.0 ** (mass_power + 2 * power),
        mass_hand_kg=2 * mass,
        mass_axle_kg=2 * mass,
        initial_spin_radps=spin,
        initial_angular_rate_radps=spin / 32 if loaded else 0.0,
        max_duration_s=16 * radius,
        samples_per_segment=17,
    )


@pytest.mark.parametrize("power", [-550, 550])
@pytest.mark.parametrize("sign", [-1, 1])
def test_spin_dominates_slack_scale(power: int, sign: int) -> None:
    """At V² = 1/2, the spin force mu/a is 16 times the orbital scale."""
    params = _launch(power, sign, False)
    mass = params.mass_hand_kg / 2
    assert (
        model.slack_threshold_n(params, math.sqrt(0.5))
        == 1e-10 * mass / params.axle_radius_m
    )


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("power", [-550, 550])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("loaded", [False, True])
def test_spin_energy_survives_rescaling(
    engine: str, power: int, sign: int, loaded: bool
) -> None:
    """Changing units leaves the dimensionless trajectory and energy residual fixed."""
    params = _launch(power, sign, loaded)
    radius = params.axle_radius_m
    baseline = simulate(_launch(0, sign, loaded), engine)
    with np.errstate(over="raise", invalid="raise"):
        run = simulate(params, engine)
    assert run["termination_reason"] == "hand_clearance"
    assert run["conservation"]["within_tolerances"]
    assert (
        run["conservation"]["energy_error"] == baseline["conservation"]["energy_error"]
    )
    if not loaded:
        assert run["turnaround"]["time_s"] == 4 * radius
        assert run["hand_clearance_time_s"] == 10 * radius
        np.testing.assert_array_equal(run["tension_n"], 0)
    for field in ("time_s", "length_m"):
        np.testing.assert_array_equal(run[field], np.asarray(baseline[field]) * radius)
    np.testing.assert_array_equal(
        run["spin_radps"], np.asarray(baseline["spin_radps"]) / radius
    )


@pytest.mark.parametrize("power", [-550, 550])
def test_orbital_threshold_retains_finite_force(power: int) -> None:
    """With zero spin, V²/L stays finite even when V² alone cannot."""
    speed = 2.0**power
    params = model.AxleYoyoParams(speed / 2, speed, speed / 8, 1.0, 2.0, 2.0, 0.0)
    assert model.slack_threshold_n(params, speed) == 1e-10 * speed


def test_unrepresentable_threshold_has_a_domain_error() -> None:
    """A finite speed cannot certify a threshold above the binary64 limit."""
    with pytest.raises(model.YoyoLabError, match="slack threshold"):
        model.slack_threshold_n(_launch(0, 1, False), 2.0**550)

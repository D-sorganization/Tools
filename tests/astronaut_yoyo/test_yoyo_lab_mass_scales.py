"""Exact mass and inertia scaling fixtures for the two axle engines (#6558)."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest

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
    if engine == "python":
        with pytest.raises(model.YoyoLabError, match=diagnostic):
            simulate(params, engine)
    else:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            simulate(params, engine)
        assert f"RangeError: {diagnostic}" in caught.value.stderr.decode()

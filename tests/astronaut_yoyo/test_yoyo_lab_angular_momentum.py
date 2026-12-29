"""Rotation invariance at exact spin/orbit cancellation (Tools #6558)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.astronaut_yoyo import yoyo_lab_model as model

from ._simulation import simulate

_BASE = model.AxleYoyoParams(
    initial_length_m=0.75,
    max_length_m=1.1,
    axle_radius_m=0.25,
    axle_inertia_kgm2=1 / 16,
    mass_hand_kg=2.0,
    mass_axle_kg=2.0,
    initial_spin_radps=9.0,
    initial_angular_rate_radps=-2.0,
)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("angle", [0.0, 0.75, 1.25])
@pytest.mark.parametrize(
    "rate", [math.nextafter(-0.5, -1), -0.5, math.nextafter(-0.5, 0)]
)
def test_clearance_resolves_one_ulp_of_orbital_rate(
    engine: str, sign: int, angle: float, rate: float
) -> None:
    """With mu=1 and I=a²=1/16, H = sign * (rate + 1/2) / 4 at l=1/2."""
    params = replace(
        _BASE,
        initial_length_m=0.5,
        initial_spin_radps=float(sign),
        initial_angular_rate_radps=sign * rate,
        initial_angle_rad=angle,
        wrap_side=sign,
        samples_per_segment=2,
    )
    run = simulate(params, engine)
    assert run["hand_clearance_time_s"] == 0.0
    expected = sign * (rate + 0.5) / 4
    np.testing.assert_array_equal(run["angular_momentum_com_nms"], expected)


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("angle", [0.0, 0.75, 1.25])
@pytest.mark.parametrize("limit", [1.1, 1.4])
def test_loaded_launch_has_exact_zero_momentum(
    engine: str, sign: int, angle: float, limit: float
) -> None:
    """An exact launch must survive conversion to and from solver units."""
    params = replace(
        _BASE,
        max_length_m=limit,
        initial_spin_radps=sign * 9.0,
        initial_angular_rate_radps=sign * -2.0,
        initial_angle_rad=angle,
    )
    run = simulate(params, engine)
    assert run["length_m"][0] == params.initial_length_m
    assert run["angular_momentum_com_nms"][0] == 0.0
    assert run["turnaround"] is not None
    assert run["termination_reason"] == "hand_clearance"
    assert run["conservation"]["within_tolerances"]

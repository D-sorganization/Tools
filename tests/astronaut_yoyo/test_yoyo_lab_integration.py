"""Finite-domain and conservation checks for loaded axle motion (Tools #6558)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from src.astronaut_yoyo import yoyo_lab_model as model

_Rhs = Callable[[float, np.ndarray], np.ndarray]


@pytest.mark.parametrize("sign", [-1, 1])
def test_startup_probe_stays_inside_length_domain(
    monkeypatch: pytest.MonkeyPatch, sign: int
) -> None:
    """Even the first trial derivative must be evaluated at positive length."""
    radius = 2.0**-16
    params = model.AxleYoyoParams(
        4 * radius,
        1.0,
        radius,
        1.5 * radius**2,
        1.0,
        1.0,
        sign / radius,
        sign * 2.0**-40,
        wrap_side=sign,
    )
    integrate = model.solve_ivp
    evaluations: list[float] = []

    def instrument(rhs: _Rhs, *args: Any, **kwargs: Any) -> Any:
        def record(time: float, state: np.ndarray) -> np.ndarray:
            evaluations.append(float(state[0]))
            return rhs(time, state)

        return integrate(record, *args, **kwargs)

    monkeypatch.setattr(model, "solve_ivp", instrument)
    run = model.simulate_axle_yoyo(params)
    assert min(evaluations) > 0.0
    assert run.termination_reason == "hand_clearance"
    assert run.conservation.within_tolerances


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "launch",
    [(0.25, 0.4, 0.01, 0.0002, 10.0, -0.3), (1.0, 1.6, 0.05, 0.001, 40.0, -0.5)],
)
def test_loaded_slider_energy_at_dense_samples(
    sign: int, launch: tuple[float, float, float, float, float, float]
) -> None:
    """Independently check kinetic energy in minimal coordinates at every sample."""
    initial, limit, radius, inertia, spin, rate = launch
    params = model.AxleYoyoParams(
        initial,
        limit,
        radius,
        inertia,
        80.0,
        0.25,
        sign * spin,
        sign * rate,
        drift_mps=(0.05, 0.0),
        max_duration_s=20.0,
    )
    run = model.simulate_axle_yoyo(params)
    mu = 80.0 * 0.25 / (80.0 + 0.25)
    effective = inertia + mu * radius**2
    initial_twice_energy = effective * spin**2 + mu * (initial * rate) ** 2
    twice_energy = (
        effective * run.spin_radps**2
        + mu * (run.length_m * run.angular_rate_radps) ** 2
    )
    assert run.turnaround is not None
    assert np.max(np.abs(twice_energy / initial_twice_energy - 1)) <= 1e-9
    assert run.conservation.within_tolerances

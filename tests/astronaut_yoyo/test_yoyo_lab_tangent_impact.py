"""Full-extension impulse at small and large radial speeds (#6558)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from src.astronaut_yoyo import yoyo_lab_model as model
from src.astronaut_yoyo._axle_events import impact_components

from ._simulation import simulate


def _triangle_event(
    engine: str, rates: tuple[float, float], angle: float, horizon: float
) -> dict[str, Any]:
    """Launch at the hypotenuse of the 5–12–13 fixture and check the jump."""
    spin, rate = rates
    params = model.AxleYoyoParams(
        initial_length_m=12.0,
        max_length_m=12.0,
        axle_radius_m=5.0,
        axle_inertia_kgm2=25.0,
        mass_hand_kg=1.0,
        mass_axle_kg=1.0,
        initial_spin_radps=spin,
        initial_angular_rate_radps=rate,
        initial_angle_rad=angle,
        max_duration_s=horizon,
        samples_per_segment=3,
    )
    event = simulate(params, engine)["turnaround"]
    assert isinstance(event, dict) and event["time_s"] == 0
    assert tuple(event["spins_radps"]) == (spin, spin)
    return event


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("angle", [0.0, 0.75])
@pytest.mark.parametrize("gap", [1, 13])
def test_radial_impulse_near_tangent(
    engine: str, sign: int, angle: float, gap: int
) -> None:
    """The 5-12-13 triangle gives radial speed 60/13 times the rate gap."""
    difference = gap * math.ulp(1.0)
    spin = sign * (1.0 + difference)
    event = _triangle_event(engine, (spin, float(sign)), angle, 2.0**-60)
    expected = 60 * difference / 13
    assert tuple(event["radial_vel_mps"]) == (expected, -expected)
    before, after = event["tangential_vel_mps"]
    assert before == after


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_pure_radial_turnaround(engine: str, sign: int) -> None:
    """Opposite rates cancel orbital momentum, leaving exactly 780 m/s radial."""
    event = _triangle_event(engine, (sign * 144.0, -sign * 25.0), 0.75, 2.0**-10)
    assert tuple(event["radial_vel_mps"]) == (780, -780)
    assert tuple(event["tangential_vel_mps"]) == (0, 0)


@pytest.mark.parametrize("power", [-600, 600])
def test_impact_components_scale_with_length(power: int) -> None:
    """The projections stay finite when the squared lengths do not resolve."""
    scale = 2.0**power
    lengths = (12 * scale, 5 * scale)
    assert impact_components(lengths, (-25.0, 144.0), -1) == (780 * scale, 0.0)


@pytest.mark.parametrize(
    ("lengths", "side"),
    [((10.0, 5.0), 1), ((12.0, 0.0), 1), ((math.inf, 5.0), 1), ((12.0, 5.0), 0)],
)
def test_invalid_impact_geometry(lengths: tuple[float, float], side: int) -> None:
    """The contact basis requires a valid wrap and a reachable extension."""
    with pytest.raises(ValueError):
        impact_components(lengths, (-25.0, 144.0), side)


@pytest.mark.parametrize("rates", [(math.nan, 0.0), (0.0, math.inf)])
def test_invalid_impact_rates(rates: tuple[float, float]) -> None:
    """Reject a nonfinite angular rate before constructing an impact."""
    with pytest.raises(ValueError, match="finite"):
        impact_components((12.0, 5.0), rates, 1)


@pytest.mark.parametrize("rates", [(0.0, 2.0**1023), (2.0**1023, 0.0)])
def test_impact_components_reject_unrepresentable_velocity(
    rates: tuple[float, float],
) -> None:
    """Finite rates at a finite radius can still exceed the velocity range."""
    with pytest.raises(ValueError, match="velocity"):
        impact_components((12.0, 5.0), rates, 1)


def test_impact_rejects_boolean_wrap() -> None:
    """A flag is not a signed wrap direction even though True equals one."""
    with pytest.raises(ValueError, match="wrap"):
        impact_components((12.0, 5.0), (-25.0, 144.0), True)

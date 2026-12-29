"""Browser verdicts for the spin restriction in the axle-winding lab (#6558)."""

from __future__ import annotations

import pytest

from src.astronaut_yoyo.yoyo_lab_model import AxleYoyoParams

from ._simulation import simulate
from .test_yoyo_lab_6558_web import _run_page_verdict_probe


@pytest.mark.parametrize("engine", ["python", "javascript"])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("duration", [4.0, 6.0])
def test_loaded_spin_from_zero(engine: str, side: int, duration: float) -> None:
    """Spin-up is allowed, but returning past zero after the wrap flip is not."""
    params = AxleYoyoParams(
        initial_length_m=0.5,
        max_length_m=1.0,
        axle_radius_m=1 / 16,
        axle_inertia_kgm2=1 / 512,
        mass_hand_kg=1.0,
        mass_axle_kg=1.0,
        initial_spin_radps=0.0,
        initial_angular_rate_radps=float(side),
        wrap_side=side,
        max_duration_s=duration,
        samples_per_segment=2,
    )
    run = simulate(params, engine)
    assert run["conservation"]["within_tolerances"]
    assert run["termination_reason"] == "horizon"
    assert min(run["tension_n"]) > 0
    launch, before, after, final = run["spin_radps"]
    assert launch == 0 and side * before < 0 and before == after
    reversed_spin = duration == 6.0
    assert (float(final) * side > 0) is reversed_spin
    assert run["spin_crossed_zero"] is reversed_spin


@pytest.mark.parametrize(("spin", "rate"), [(-1, -0.5), (1, 0.5), (0, -0.5)])
def test_conserved_flight_can_fail_the_spin_check(spin: int, rate: float) -> None:
    """Conservation does not rule out reversal, even from zero initial spin."""
    view = _run_page_verdict_probe(
        {"initial-length": 0.5, "initial-spin": spin, "orbital-rate": rate}
    )["realView"]
    assert "(within tolerance)" in view["text"]
    assert "Spin check failed" in view["text"]
    assert "hand clearance" not in view["text"]
    assert view["cls"] == "result spin-failure"


@pytest.mark.parametrize("spin", [-25, 0, 25])
def test_neutral_launch_and_rest_have_no_spin_warning(spin: int) -> None:
    """Zero tension and exact rest are allowed by the launch contract."""
    view = _run_page_verdict_probe({"initial-spin": spin, "orbital-rate": 0})[
        "realView"
    ]
    assert "Spin check failed" not in view["text"]
    assert ("hand clearance" if spin else "stationary") in view["text"]
    assert view["cls"] == "result taut"


@pytest.mark.parametrize("rate", [-1, 1])
def test_full_extension_with_equal_nonzero_rates_has_no_elastic_jump(rate: int) -> None:
    """An impulse requires outward radial motion, even at the launch instant."""
    view = _run_page_verdict_probe(
        {
            "initial-length": 1,
            "max-length": 1,
            "initial-spin": rate,
            "orbital-rate": rate,
        }
    )["realView"]
    assert "full extension" in view["text"]
    assert "turnaround" not in view["text"]
    assert "within tolerance" not in view["text"]


@pytest.mark.parametrize("rate", [-1, 0, 1])
def test_tangent_limit_preserves_rest_and_interior_motion(rate: int) -> None:
    """Only the full-extension boundary excludes a nonstationary tangent launch."""
    view = _run_page_verdict_probe(
        {
            "initial-length": 0.5 if rate else 1,
            "max-length": 1,
            "initial-spin": rate,
            "orbital-rate": rate,
        }
    )["realView"]
    assert ("turnaround" if rate else "stationary") in view["text"]
    assert "within tolerance" in view["text"]

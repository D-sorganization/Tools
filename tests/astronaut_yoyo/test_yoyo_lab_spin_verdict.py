"""Browser verdicts for the spin restriction in the axle-winding lab (#6558)."""

from __future__ import annotations

import pytest

from .test_yoyo_lab_6558_web import _run_page_verdict_probe


@pytest.mark.parametrize("sign", [-1, 1])
def test_conserved_flight_can_fail_the_spin_check(sign: int) -> None:
    """The angular momentum counterexample in #6580 fails for both spin signs."""
    view = _run_page_verdict_probe(
        {"initial-length": 0.5, "initial-spin": sign, "orbital-rate": sign * 0.5}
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

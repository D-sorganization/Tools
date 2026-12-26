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

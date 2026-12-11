"""Non-finite stroke values must fail closed in descriptive summaries.

``EstimateSummaryV1`` bounds neither ``mean`` nor the interval endpoints, so a
single NaN shot value was reported as a successful estimate whose only field
was NaN. The summary contract promises a *finite* mean, so the boundary
rejects non-finite input instead of disguising it as a result.
"""

from __future__ import annotations

import pytest

from shared.python.contracts import PreconditionError
from shared.python.launch_monitor.strokes_gained import estimate_summary

_NAN = float("nan")
_POS_INF = float("inf")
_NEG_INF = float("-inf")


@pytest.mark.parametrize("value", [_NAN, _POS_INF, _NEG_INF])
def test_estimate_summary_rejects_non_finite_single_value(value: float) -> None:
    """A one-element NaN/inf sample must not become a NaN mean."""
    with pytest.raises(PreconditionError, match="strokes gained must be finite"):
        estimate_summary([value], 0.95)


@pytest.mark.parametrize("value", [_NAN, _POS_INF, _NEG_INF])
def test_estimate_summary_rejects_non_finite_member(value: float) -> None:
    """One bad shot poisons the mean and the Student-t interval."""
    with pytest.raises(PreconditionError, match="strokes gained must be finite"):
        estimate_summary([1.0, value, 2.0], 0.95)


def test_estimate_summary_keeps_empty_input_as_zero_count() -> None:
    """No shots is a valid empty estimate, not a non-finite one."""
    summary = estimate_summary([], 0.95)

    assert summary.count == 0
    assert summary.mean is None


def test_estimate_summary_keeps_finite_input() -> None:
    """Finite shot values still produce a finite mean and interval."""
    summary = estimate_summary([1.0, 2.0, 3.0], 0.95)

    assert summary.count == 3
    assert summary.mean == pytest.approx(2.0)
    assert summary.confidence_interval is not None

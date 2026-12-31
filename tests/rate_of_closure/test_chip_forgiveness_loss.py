"""Chip objective identity, dimensionless squared errors and contact penalties."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

from rate_of_closure.variation.chip_forgiveness import ChipTrialCohort as Cohort
from rate_of_closure.variation.forgiveness_loss import (
    ChipLossModel,
    objective_id_for_target_carry,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_objective_identity_keeps_submillimetre_changes_and_explicit_names() -> None:
    """A nearby target must not inherit an earlier target's objective."""
    assert objective_id_for_target_carry(0) == "chip-target-0m-balanced-v1"
    model = ChipLossModel(target_carry_m=27.4321)
    assert model.objective_id == "chip-target-27.4321m-balanced-v1"
    assert model.objective_id != ChipLossModel(target_carry_m=27.4322).objective_id
    assert replace(model, objective_id="custom").objective_id == "custom"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("objective_id", "  "),
        ("target_carry_m", -0.1),
        ("carry_tolerance_m", 0.0),
        ("lateral_tolerance_m", math.inf),
        ("maximum_turf_penetration_m", -0.01),
        ("ground_first_penalty", -1.0),
        ("unsupported_turf_penalty", math.nan),
    ],
)
def test_objective_rejects_invalid_scales_and_penalties(field: str, value: Any) -> None:
    """Invalid scales and penalties must be identified by name."""
    with pytest.raises(ValueError, match=field):
        ChipLossModel(**{field: value})


@pytest.mark.parametrize("value", [1, "ball_only"])
def test_contact_and_turf_flags_are_not_coerced(value: Any) -> None:
    """Require typed contact events and an explicit boolean turf switch."""
    with pytest.raises(TypeError, match="include_turf_penetration"):
        ChipLossModel(include_turf_penetration=value)
    with pytest.raises(TypeError, match="ChipTrialCohort"):
        ChipLossModel().evaluate(value, {})


@pytest.mark.parametrize(
    ("cohort", "penalty", "violated"),
    [
        (Cohort.BALL_FIRST, 0.0, False),
        (Cohort.BALL_ONLY, 0.0, False),
        (Cohort.GROUND_FIRST, 4.0, True),
        (Cohort.SIMULTANEOUS, 2.0, True),
        (Cohort.GROUND_ONLY_MISS, 12.0, True),
        (Cohort.NO_CONTACT_MISS, 13.0, True),
        (Cohort.NUMERICAL_FAILURE, 16.0, True),
    ],
)
def test_contact_penalties_are_separate_from_distance_errors(
    cohort: Cohort, penalty: float, violated: bool
) -> None:
    """A missed shot has no invented distance or extra missing-data charge."""
    # Distinct costs expose a swap of the two miss cohorts, both 12 by default.
    model = ChipLossModel(target_carry_m=20.0, no_contact_miss_penalty=13.0)
    misses = {Cohort.GROUND_ONLY_MISS, Cohort.NO_CONTACT_MISS, Cohort.NUMERICAL_FAILURE}
    metrics = {} if cohort in misses else {"carry_m": 20.0, "lateral_m": 0.0}
    assert model.evaluate(cohort, metrics) == (penalty, violated)


@pytest.mark.parametrize(
    ("depth", "margin", "expected_loss", "violated"),
    [(0.05, 0.01, 6.0, False), (0.05, 0.0, 6.0, True), (0.1, 0.01, 9.0, True)],
)
def test_penetration_limit_is_inclusive_but_contact_margin_must_be_positive(
    depth: float, margin: float, expected_loss: float, violated: bool
) -> None:
    """One carry tolerance and two lateral tolerances cost five before turf."""
    model = ChipLossModel(target_carry_m=20.0, include_turf_penetration=True)
    metrics = {
        "carry_m": 18.0,
        "lateral_m": -2.0,
        "peak_turf_penetration_m": depth,
        "ground_after_ball_margin_s": margin,
    }
    assert model.evaluate(Cohort.BALL_FIRST, metrics) == (expected_loss, violated)
    no_turf = replace(model, include_turf_penetration=False)
    assert no_turf.evaluate(Cohort.BALL_FIRST, metrics) == (5.0, margin == 0.0)


@pytest.mark.parametrize(
    "status", ["outside_calibrated_domain", "step_limit", "cancelled"]
)
def test_missing_and_unsupported_metrics_count_once_each(status: str) -> None:
    """Keep measured lateral error even when carry and turf evidence are absent."""
    model = ChipLossModel(
        missing_required_metric_penalty=7.0, unsupported_turf_penalty=11.0
    )
    assert model.evaluate(Cohort.BALL_ONLY, {}) == (7.0, True)
    result = model.evaluate(
        Cohort.SIMULTANEOUS,
        {"carry_m": None, "lateral_m": 2.0},
        turf_contact_status=status,
    )
    assert result == (2.0 + 4.0 + 7.0 + 11.0, True)

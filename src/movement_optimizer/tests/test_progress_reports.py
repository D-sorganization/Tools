# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Deterministic progress observations without workers, sleeps or solver jobs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from movement_optimizer.trajectory import ProgressReport, ProgressTracker, detect_stall
from movement_optimizer.trajectory.tuning import STALL_THRESHOLD, STALL_WINDOW

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_report_snapshots_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Best cost, history and elapsed seconds belong to one run at a time."""
    now = 10.0
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr("movement_optimizer.trajectory.optimizer_progress.time", clock)
    reports: list[ProgressReport] = []
    tracker = ProgressTracker(reports.append)
    tracker.reset()
    for cost in range(19, 0, -1):
        tracker.record(float(cost))
    assert not reports
    now += 0.75
    tracker.record(5.0)
    (first,) = reports
    assert (first.iteration, first.cost, first.best_cost) == (20, 5.0, 1.0)
    assert first.elapsed_s == tracker.elapsed() == 0.75
    assert first.cost_history == [*range(19, 0, -1), 5.0]
    tracker.record(0.5)
    assert len(first.cost_history) == 20
    tracker.reset()
    assert tracker.iteration_count == 0
    assert tracker.cost_history == []
    assert tracker.elapsed() == 0.0
    tracker.record_parallel(8.0, total_evals=13)
    assert reports[-1].best_cost == 8.0
    assert reports[-1].cost_history == [8.0]


@pytest.mark.parametrize("notify", [False, True])
def test_completed_starts_count_evaluations_separately_from_costs(notify: bool) -> None:
    """Three completions can account for many more than three evaluations."""
    reports: list[ProgressReport] = []
    tracker = ProgressTracker(reports.append if notify else None)
    tracker.reset()
    tracker.record_parallel(3.0, total_evals=4)
    tracker.record_parallel(1.0, total_evals=13)
    tracker.record_parallel(2.0, total_evals=17)
    if not notify:
        tracker.emit(2.0)
    with tracker.lock():
        assert tracker.iteration_count == 17
        assert tracker.cost_history == [3.0, 1.0, 2.0]
    if notify:
        assert [r.iteration for r in reports] == [4, 13, 17]
        assert [r.best_cost for r in reports] == [3.0, 1.0, 1.0]
        assert [r.cost for r in reports] == [3.0, 1.0, 2.0]
        assert reports[0].cost_history == [3.0]


@pytest.mark.parametrize("baseline", [0.0, -4.0, 7.0])
def test_flat_cost_reports_handle_zero_and_signed_values(baseline: float) -> None:
    """A constant window has zero percent change, even at a zero denominator."""
    reports: list[ProgressReport] = []
    tracker = ProgressTracker(reports.append)
    tracker.reset()
    for _ in range(STALL_WINDOW):
        tracker.record(baseline)
    report = reports[-1]
    assert report.improvement_pct == 0.0
    assert report.is_stalled == (baseline != 0.0)
    assert bool(report.stall_reason) == report.is_stalled


def test_stall_threshold_is_relative_and_uses_only_the_last_window() -> None:
    """A change exactly at the threshold is sufficient to avoid a stall."""
    baseline = -1.0 / STALL_THRESHOLD
    short = [baseline] * (STALL_WINDOW - 1)
    assert detect_stall(short) == (False, "")
    assert detect_stall([*short, baseline - 1]) == (False, "")
    stalled, reason = detect_stall([1.0, *short, baseline + 0.5])
    assert stalled and reason

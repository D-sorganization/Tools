"""Regional job previews and retained evidence without starting any worker."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtWidgets import QFileDialog
from pytestqt.qtbot import QtBot

from rate_of_closure.application.regional_ground_execution_job import (
    regional_ground_execution_job_to_json,
)
from rate_of_closure.ui.pyqt6.regional_ground_execution_workspace import (
    RegionalGroundExecutionWorkspace,
)
from rate_of_closure.variation.regional_ground_variation_control import (
    GroundRegionalVariationCancelled,
    GroundRegionalVariationFailed,
    GroundRegionalVariationFailureStage,
    GroundRegionalVariationProgress,
)
from rate_of_closure.web_authority.capability import AuthorityCapability
from tests.rate_of_closure.test_regional_ground_execution_result import _job, _result

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_open_and_invalid_replacement_preserve_the_accepted_preview(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local job can be inspected without an execution provider."""
    widget = RegionalGroundExecutionWorkspace()
    qtbot.addWidget(widget)
    job = _job()
    path = tmp_path / "example.json"
    path.write_text(regional_ground_execution_job_to_json(job), encoding="utf-8")
    chooser = Mock(side_effect=[(str(path), ""), (str(path), ""), ("", "")])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", chooser)
    widget.open_button.click()
    assert widget.current_job == job
    assert widget.save_job_button.isEnabled()
    assert not widget.run_button.isEnabled()
    assert not widget.prepare_button.isEnabled()
    assert widget.progress.maximum() == job.execution_options.max_trials
    assert job.job_id in widget.job_label.text()
    assert f"capture {job.capture_speed_m_s:g} m/s" in widget.job_label.text()
    assert "example.json" in widget.status_label.text()
    path.write_text("{", encoding="utf-8")
    widget.open_button.click()
    assert widget.status_label.property("state") == "error"
    widget.open_button.click()
    assert widget.current_job == job
    assert widget.current_result is None
    widget.invalidate_prepared_job()
    widget.run_imported_job()
    assert "unavailable" in widget.status_label.text().lower()
    assert not widget.is_running


def test_edit_invalidates_preparation_but_preserves_the_preview(qtbot: QtBot) -> None:
    """A stale job may be inspected but requires fresh preparation to run."""
    job = _job()
    submitter = Mock()
    confirmation = Mock(return_value=False)
    prepare = Mock(side_effect=[job, ValueError("incomplete"), job])
    widget = RegionalGroundExecutionWorkspace(
        capability=AuthorityCapability.qualified(),
        submitter=submitter,
        confirmation=confirmation,
        preparation=prepare,
    )
    qtbot.addWidget(widget)
    widget.prepare_button.click()
    assert widget.current_job is job
    assert widget.run_button.isEnabled()
    widget.invalidate_prepared_job()
    assert not widget.run_button.isEnabled()
    assert "stale" in widget.run_button.toolTip().lower()
    widget.run_imported_job()
    confirmation.assert_not_called()
    widget.prepare_button.click()
    assert widget.status_label.property("state") == "error"
    assert widget.current_job is job
    assert not widget.run_button.isEnabled()
    widget.prepare_button.click()
    widget.run_button.click()
    confirmation.assert_called_once_with(job)
    submitter.assert_not_called()
    assert "cancelled before submission" in widget.status_label.text()
    assert not widget.is_running
    widget.shutdown()


def _assert_no_exportable_result(widget: RegionalGroundExecutionWorkspace) -> None:
    assert widget.current_result is None
    assert not widget.export_csv_button.isEnabled()
    assert not widget.save_result_button.isEnabled()


def test_only_a_complete_matching_result_enables_export(qtbot: QtBot) -> None:
    """Simulate notifications synchronously using existing synthetic goldens."""
    widget = RegionalGroundExecutionWorkspace()
    qtbot.addWidget(widget)
    job, complete = _job(), _result()
    widget.accept_job(job, source_name="fixture")
    widget._on_progress(GroundRegionalVariationProgress(1, 4))
    assert widget.progress.value() == 1
    _assert_no_exportable_result(widget)
    widget._on_succeeded(complete)
    assert widget.current_result is complete
    assert widget.progress.value() == widget.progress.maximum()
    assert widget.export_csv_button.isEnabled()
    assert complete.dataset_sha256 in widget.status_label.text()

    widget._on_succeeded(replace(complete, job_id="another-example"))
    assert "different job" in widget.status_label.text()
    assert widget.current_result is complete
    widget._on_cancelled(GroundRegionalVariationCancelled(2, 4))
    assert widget.progress.value() == 2
    assert widget.current_result is complete
    widget._on_failed(
        GroundRegionalVariationFailed(
            GroundRegionalVariationFailureStage.PREFLIGHT, 0, 4, ValueError("fixture")
        )
    )
    assert "preflight" in widget.status_label.text()
    assert widget.current_result is complete
    assert widget.save_result_button.isEnabled()

    widget.accept_job(job, source_name="reopened")
    _assert_no_exportable_result(widget)
    assert widget.progress.value() == 0


def test_evidence_is_unchanged_after_unavailable_or_invalid_actions(
    qtbot: QtBot,
) -> None:
    """An untyped or incomplete notification cannot supply complete rows."""
    widget = RegionalGroundExecutionWorkspace()
    qtbot.addWidget(widget)
    widget.prepare_current_job()
    assert "Preparation unavailable" in widget.status_label.text()
    widget.run_imported_job()
    assert "Run unavailable" in widget.status_label.text()
    widget._on_progress(None)
    widget._on_succeeded(None)
    assert "invalid result" in widget.status_label.text()
    widget._on_failed(None)
    assert "invalid terminal" in widget.status_label.text()
    assert widget.current_job is None
    _assert_no_exportable_result(widget)

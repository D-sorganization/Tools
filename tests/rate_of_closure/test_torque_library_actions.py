"""Torque authoring actions with synthetic histories and local-only dialogs."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtWidgets import QFileDialog, QMessageBox
from pytestqt.qtbot import QtBot

from rate_of_closure.simulation.records import SimulationRun
from rate_of_closure.ui.pyqt6.torque_profile_panel import TorqueProfilePanel
from shared.python.swing_sim.run_config import JointLockConfig

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def warning(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Capture any validation error without opening a modal dialog."""
    error = Mock()
    monkeypatch.setattr(QMessageBox, "warning", error)
    return error


@pytest.fixture
def panel(qtbot: QtBot, warning: Mock) -> TorqueProfilePanel:
    """Construct the editor by itself, with no simulation host attached."""
    widget = TorqueProfilePanel()
    qtbot.addWidget(widget)
    return widget


def test_clearing_multiple_locks_emits_one_complete_change(
    panel: TorqueProfilePanel,
) -> None:
    """Observers must never see a partially cleared lock set."""
    checks = panel.joint_lock_checkboxes()
    for checkbox in checks.values():
        checkbox.setChecked(True)
    changed = Mock()
    panel.jointLocksChanged.connect(changed)
    panel.clear_joint_locks()
    panel.clear_joint_locks()
    changed.assert_called_once_with(JointLockConfig())
    assert not panel.joint_locks().has_locks
    checks["joint.wrist"].setChecked(True)
    assert changed.call_count == 2
    panel.clear_joint_locks(emit=False)
    assert changed.call_count == 2
    assert not panel.joint_locks().has_locks


def test_fit_uses_retained_nm_and_preserves_last_profile_on_failure(
    panel: TorqueProfilePanel, warning: Mock
) -> None:
    """Fit exact linear records and try replacing them with empty history."""
    times = np.array([0.0, 0.25, 0.5, 0.75])
    run = Mock(
        spec=SimulationRun,
        config=SimpleNamespace(
            source_kind="double_pendulum",
            swing_run_config=SimpleNamespace(joint_locks=JointLockConfig()),
        ),
        impact_outcome=SimpleNamespace(status=SimpleNamespace(value="hit")),
        swing_times=times,
        swing_joint_ids=("joint.wrist", "joint.shoulder"),
        swing_applied_torques_nm=np.column_stack((2 * times - 1, 6 - 4 * times)),
    )
    changed = Mock()
    panel.profileChanged.connect(changed)
    profile = panel.fit_current_run(run, degree=1)
    assert profile is not None
    assert profile.time_domain_s == (0.0, 0.75)
    assert profile.evaluate(0.125) == pytest.approx(
        {"joint.shoulder": 5.5, "joint.wrist": -0.75}
    )
    run.swing_joint_ids = ()
    run.swing_applied_torques_nm = np.empty((4, 0))
    assert panel.fit_current_run(run) is None
    assert "no applied joint torque" in panel._status_label.text()
    assert panel.selection().profile == profile
    changed.assert_called_once_with(profile)
    warning.assert_not_called()


def test_portable_profile_and_directory_restore_the_selected_coefficients(
    panel: TorqueProfilePanel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    warning: Mock,
) -> None:
    """Restoring from either source must refresh the editor and active library."""
    path = tmp_path / "single.json"
    folder = tmp_path / "profiles"
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", Mock(return_value=str(folder))
    )
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", Mock(return_value=(str(path), ""))
    )
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", Mock(return_value=(str(path), ""))
    )
    buttons = panel.library_action_buttons()
    panel.accept_polynomial("joint.shoulder", [3.0, -1.0])
    original = panel.selection().profile
    assert original is not None
    buttons["export"].click()
    panel.accept_polynomial("joint.shoulder", [8.0])
    revised = panel.selection().profile
    assert revised != original
    buttons["save"].click()
    buttons["import"].click()
    assert panel.selection().profile == original
    assert panel.assignment_status("joint.shoulder") == "c = [3, -1]"
    buttons["load"].click()
    assert panel.selection().profile == revised
    assert panel.assignment_status("joint.shoulder") == "c = [8]"
    warning.assert_not_called()


def test_invalid_import_and_assignment_keep_existing_data(
    panel: TorqueProfilePanel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    warning: Mock,
) -> None:
    """Reject malformed JSON and inconsistent model changes without losing work."""
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", Mock(return_value=(str(path), ""))
    )
    panel.accept_polynomial("joint.wrist", [2.0])
    library = panel.canonical_library()
    panel.library_action_buttons()["import"].click()
    assert warning.call_args.args[1] == "Torque Profile Error"
    panel._model_combo.setCurrentIndex(1)
    panel.accept_polynomial("joint.club", [5.0])
    assert warning.call_args.args[1] == "Invalid Torque Profile"
    assert panel.canonical_library() == library


def test_export_with_no_active_profile_never_opens_file_picker(
    panel: TorqueProfilePanel, monkeypatch: pytest.MonkeyPatch, warning: Mock
) -> None:
    """An empty editor must request a profile first."""
    chooser = Mock()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", chooser)
    panel.library_action_buttons()["export"].click()
    chooser.assert_not_called()
    assert warning.call_args.args[1] == "No Profile Selected"


def test_switching_profiles_restores_each_assignment_and_physical_domain(
    panel: TorqueProfilePanel, warning: Mock
) -> None:
    """The profile selector must repopulate the full draft across two IDs."""
    panel.accept_polynomial("joint.shoulder", [2.25])
    first = panel.selection().profile
    assert first is not None
    panel._profile_id_edit.setText("profile.example.two")
    panel._name_edit.setText("Second sample")
    panel._time_end_spin.setValue(0.75)
    panel.accept_polynomial("joint.wrist", [-5.5])
    panel._profile_combo.setCurrentIndex(
        panel._profile_combo.findData(first.profile_id)
    )
    assert panel.selection().profile == first
    assert panel._time_end_spin.value() == first.time_domain_s[1]
    assert panel.assignment_status("joint.shoulder") == "c = [2.25]"
    assert panel.assignment_status("joint.wrist") == "Not Assigned"
    warning.assert_not_called()

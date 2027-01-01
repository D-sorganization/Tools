"""Input-only club controls, with no study, sweep or export connected."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtWidgets import QFileDialog
from pytestqt.qtbot import QtBot

from rate_of_closure.ui.pyqt6.club_tester_controls import ClubTesterControlsPanel
from rate_of_closure.ui.pyqt6.club_tester_models import ClubTesterState

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_HAND_MODEL = """<robot name="fixture">
  <link name="arm"/>
  <link name="hand"><inertial><mass value="4.75"/>
    <inertia ixx="1" iyy="1" izz="1" ixy="0" iyz="0" ixz="0"/>
  </inertial></link>
  <joint name="grip" type="continuous">
    <parent link="arm"/><child link="hand"/><dynamics damping="23.5"/>
  </joint>
</robot>"""


@pytest.fixture
def controls(qtbot: QtBot) -> ClubTesterControlsPanel:
    """Leave all operational action signals unconnected."""
    panel = ClubTesterControlsPanel()
    qtbot.addWidget(panel)
    return panel


def test_signed_offsets_convert_from_mm_only_once(
    controls: ClubTesterControlsPanel,
) -> None:
    """The two CG offsets use metres while loft and angular speed retain units."""
    initial = controls.state()
    assert initial == ClubTesterState()
    changed = Mock()
    controls.stateChanged.connect(changed)
    controls._cg_toe_spin.setValue(-6.5)
    controls._cg_back_spin.setValue(12.5)
    controls._loft_delta_spin.setValue(-2.5)
    controls._omega_spin.setValue(32.5)
    controls._coupling_check.setChecked(False)
    assert changed.call_count == 5
    assert controls.state() == replace(
        initial,
        cg_toe_delta_m=-0.0065,
        cg_back_delta_m=0.0125,
        loft_delta_deg=-2.5,
        omega_rad_s=32.5,
        enable_heavy_hit=False,
    )
    assert initial == ClubTesterState()


def test_preset_switch_replaces_grip_only(controls: ClubTesterControlsPanel) -> None:
    """Switching grip replaces all dependent fields, preserving shaft edits."""
    controls._shaft_stiffness_spin.setValue(5400)
    before = controls.state()
    controls._golfer_combo.setCurrentText("Firm Grip (3.5 kg, 100 kN/m)")
    assert controls.state() == replace(
        before,
        grip_mass_kg=3.5,
        grip_stiffness_n_m=100000,
        grip_damping_n_s_m=80,
        grip_provenance="firm_grip_golfer",
    )
    controls._golfer_combo.setCurrentIndex(0)
    assert controls.state() == before


def test_import_reads_leaf_and_failed_replacement_preserves_it(
    controls: ClubTesterControlsPanel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load local URDF text, then reject a broken replacement and a cancellation."""
    path = tmp_path / "hand.urdf"
    path.write_text(_HAND_MODEL, encoding="utf-8")
    choose = Mock(side_effect=[(str(path), ""), (str(path), ""), ("", "")])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose)
    controls._import_model_button.click()
    imported = controls.state()
    assert imported.grip_mass_kg == 4.75
    assert imported.grip_damping_n_s_m == 23.5
    assert imported.grip_stiffness_n_m == 0.0
    path.write_text("<robot/>", encoding="utf-8")
    changed = Mock()
    controls.stateChanged.connect(changed)
    controls._import_model_button.click()
    controls._import_model_button.click()
    assert controls.state() == imported
    changed.assert_not_called()

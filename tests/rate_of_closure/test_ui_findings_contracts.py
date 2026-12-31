"""Regression contracts for the batch-1254 UI findings."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtWidgets import QFileDialog, QMessageBox
from pytestqt.qtbot import QtBot

from rate_of_closure.ui.pyqt6.club_tester_controls import ClubTesterControlsPanel
from rate_of_closure.ui.pyqt6.club_tester_models import import_golfer_model
from rate_of_closure.ui.pyqt6.torque_profile_panel import TorqueProfilePanel

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_URDF = """<robot name="fixture">
  <link name="arm"/>
  <link name="hand"><inertial><mass value="4.75"/>
    <inertia ixx="1" iyy="1" izz="1" ixy="0" iyz="0" ixz="0"/>
  </inertial></link>
  <joint name="grip" type="continuous">
    <parent link="arm"/><child link="hand"/><dynamics damping="23.5"/>
  </joint>
</robot>"""

_MJCF = (
    '<mujoco model="fixture"><worldbody><body name="hand">'
    '<inertial pos="0 0 0" mass="4.75" diaginertia="1 1 1"/>'
    "</body></worldbody></mujoco>"
)

_URDF_WITH_MUJOCO_EXTENSION = _URDF.replace(
    '<robot name="fixture">',
    '<robot name="fixture">\n  <mujoco><compiler/></mujoco>',
)
_URDF_COMMENT_MENTIONS_MUJOCO = f"<!-- converted from <mujoco> source -->\n{_URDF}"
_URDF_LONG_LICENCE = f"<!-- {'license text ' * 300} -->\n{_URDF}"

_OSIM = (
    '<OpenSimDocument><Model name="fixture"><BodySet><objects>'
    '<Body name="hand"><mass>4.75</mass><inertia>1 1 1 0 0 0</inertia></Body>'
    "</objects></BodySet></Model></OpenSimDocument>"
)


@pytest.fixture
def controls(qtbot: QtBot) -> ClubTesterControlsPanel:
    """Leave all operational action signals unconnected."""
    panel = ClubTesterControlsPanel()
    qtbot.addWidget(panel)
    return panel


def test_imported_grip_loses_preset_attribution(
    controls: ClubTesterControlsPanel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Imported values must not keep claiming the previously selected preset."""
    path = tmp_path / "hand.urdf"
    path.write_text(_URDF, encoding="utf-8")
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", Mock(return_value=(str(path), ""))
    )
    controls._import_model_button.click()
    state = controls.state()
    assert state.grip_mass_kg == 4.75
    assert state.grip_provenance == "custom_import"


def test_xml_import_reads_model_content(tmp_path: Path) -> None:
    """Identical MJCF text loads from a plain .xml name in a neutral folder."""
    plain = tmp_path / "plain" / "hand.xml"
    plain.parent.mkdir()
    plain.write_text(_MJCF, encoding="utf-8")
    chain = import_golfer_model(_MJCF, str(plain))
    assert chain.bodies[-1].mass_kg == 4.75


@pytest.mark.parametrize(
    "text",
    [
        _URDF_WITH_MUJOCO_EXTENSION,
        _URDF_COMMENT_MENTIONS_MUJOCO,
        _URDF_LONG_LICENCE,
        _URDF,
        _OSIM,
    ],
    ids=["urdf-mujoco-extension", "urdf-comment", "urdf-long-licence", "urdf", "osim"],
)
def test_xml_import_dispatches_on_parsed_root_tag(tmp_path: Path, text: str) -> None:
    """Plain .xml names dispatch on the parsed root element, not substrings."""
    plain = tmp_path / "hand.xml"
    plain.write_text(text, encoding="utf-8")
    chain = import_golfer_model(text, str(plain))
    assert chain.bodies[-1].mass_kg == 4.75


@pytest.mark.parametrize(
    ("directory", "text"),
    [("mjcf", _URDF), ("urdf", _MJCF), ("osim", _URDF)],
    ids=["urdf-in-mjcf-dir", "mjcf-in-urdf-dir", "urdf-in-osim-dir"],
)
def test_xml_import_ignores_parser_name_in_directory(
    tmp_path: Path, directory: str, text: str
) -> None:
    """A parser name in a directory component must never decide the parser."""
    path = tmp_path / directory / "hand.xml"
    path.parent.mkdir()
    path.write_text(text, encoding="utf-8")
    chain = import_golfer_model(text, str(path))
    assert chain.bodies[-1].mass_kg == 4.75


def test_empty_torque_library_clears_assignment_display(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading an empty library must not leave obsolete coefficients visible."""
    monkeypatch.setattr(QMessageBox, "warning", Mock())
    panel = TorqueProfilePanel()
    qtbot.addWidget(panel)
    panel.accept_polynomial("joint.shoulder", [3.0, -1.0])
    assert panel.assignment_status("joint.shoulder").startswith("c = [3, -1]")
    # Precondition: retained profile fields start populated, so the
    # empty-library assertions below cannot pass vacuously.
    assert panel._profile_id_edit.text() != ""
    assert panel._name_edit.text() != ""
    assert panel._description_edit.text() != ""

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", Mock(return_value=str(empty))
    )
    panel.library_action_buttons()["load"].click()

    assert panel.selection().profile is None
    assert panel.assignment_status("joint.shoulder") == "Not Assigned"
    assert panel._profile_id_edit.text() == ""
    assert panel._name_edit.text() == ""
    assert panel._description_edit.text() == ""

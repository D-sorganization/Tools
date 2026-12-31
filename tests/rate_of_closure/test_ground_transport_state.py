"""Ground-result transport behavior driven by a synthetic clock."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtWidgets import QFileDialog
from pytestqt.qtbot import QtBot

from rate_of_closure.ui.pyqt6.ground_playback_tab import GroundPlaybackTab

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_FIXTURES = Path(__file__).parents[2] / "src/rate_of_closure/web/src/model/__fixtures__"


def _ground_text() -> str:
    """The four retained samples span absolute times 5.2 to 8.0 seconds."""
    path = _FIXTURES / "flight_to_ground_golden_v1.json"
    return json.dumps(json.loads(path.read_text(encoding="utf-8"))["result"])


@pytest.fixture
def clock() -> Mock:
    """Wall time starts well away from the first ground contact."""
    return Mock(return_value=100.0)


@pytest.fixture
def tab(qtbot: QtBot, clock: Mock) -> Iterator[GroundPlaybackTab]:
    """Stop timers even if an assertion fails during active playback."""
    widget = GroundPlaybackTab(clock=clock)
    qtbot.addWidget(widget)
    yield widget
    widget.stop()


def test_first_import_enables_only_available_phase_jumps(
    tab: GroundPlaybackTab,
) -> None:
    """Phase buttons and the slider work in absolute trajectory time."""
    with pytest.raises(RuntimeError, match="no ground result"):
        _ = tab.timeline
    tab.play()
    tab.set_time(1)
    assert not tab.playback_timer.isActive()
    assert not tab.play_button.isEnabled()
    tab.import_json_text(_ground_text(), source_name="example")
    assert tab.play_button.isEnabled()
    assert tab.trajectory_table.rowCount() == 4
    assert tab.phase_buttons["bounce"].isHidden()
    assert not tab.phase_buttons["roll"].isHidden()
    tab.phase_buttons["roll"].click()
    assert tab.current_time_s == 6.0
    assert tab.phase_label.text() == "Roll"
    tab.previous_button.click()
    assert tab.current_time_s == 5.5
    tab.next_button.click()
    assert tab.current_time_s == 6.0
    tab.scrubber.setValue(tab.scrubber.maximum() // 2)
    assert tab.current_time_s == pytest.approx(6.6)
    assert "elapsed 1.4000 s" in tab.time_label.text()
    tab.first_button.click()
    assert tab.current_time_s == 5.2


def test_speed_change_and_loop_reanchor_without_retiming_previous_frames(
    tab: GroundPlaybackTab, clock: Mock
) -> None:
    """Charge elapsed time at the old speed before applying each new setting."""
    tab.import_json_text(_ground_text())
    tab.play_button.click()
    clock.return_value = 100.25
    tab.speed_combo.setCurrentText("2×")
    assert tab.current_time_s == pytest.approx(5.45)
    clock.return_value = 100.5
    tab.loop_checkbox.setChecked(True)
    assert tab.current_time_s == pytest.approx(5.95)
    clock.return_value = 101.75
    tab.playback_timer.timeout.emit()
    # 3.25 s elapsed on a 2.8 s timeline, leaving 0.45 s after first contact.
    assert tab.current_time_s == pytest.approx(5.65)
    assert tab.playback_timer.isActive()
    tab.play_button.click()
    clock.return_value += 20
    tab.playback_timer.timeout.emit()
    assert not tab.playback_timer.isActive()
    assert tab.current_time_s == pytest.approx(5.65)


def test_finish_stops_and_play_at_end_rewinds(
    tab: GroundPlaybackTab, clock: Mock
) -> None:
    """A late timer tick snaps to the exact last sample and stops."""
    tab.import_json_text(_ground_text())
    tab.play()
    clock.return_value += 10
    tab.playback_timer.timeout.emit()
    assert tab.current_time_s == 8.0
    assert tab.scrubber.value() == tab.scrubber.maximum()
    assert not tab.playback_timer.isActive()
    tab.play()
    assert tab.current_time_s == 5.2
    assert tab.playback_timer.isActive()
    tab.end_button.click()
    assert not tab.playback_timer.isActive()
    assert tab.current_time_s == 8.0


def test_bad_replacements_keep_playhead_and_tables(tab: GroundPlaybackTab) -> None:
    """Neither malformed text nor a cancelled regional envelope can replace data."""
    tab.import_json_text(_ground_text())
    tab.next_frame()
    previous = tab.timeline
    with pytest.raises(ValueError):
        tab.import_json_text("{", source_name="broken")
    assert "broken" in tab.status_label.text()
    path = _FIXTURES / "ground_regional_execution_golden_v1.json"
    envelopes = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="playable ground result"):
        tab.import_regional_json_text(json.dumps(envelopes["cancelled"]["result"]))
    assert tab.timeline is previous
    assert tab.current_time_s == 5.5
    assert tab.trajectory_table.rowCount() == 4
    assert tab.status_label.property("state") == "error"
    tab.import_regional_json_text(json.dumps(envelopes["representable"]["result"]))
    assert tab.status_label.property("state") == "ready"
    assert tab.current_time_s == tab.timeline.start_time_s
    assert tab.timeline is not previous


def test_local_import_cancel_and_read_error_leave_the_same_result(
    tab: GroundPlaybackTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise file selection with local data and no native dialogs."""
    path = tmp_path / "local.json"
    path.write_text(_ground_text(), encoding="utf-8")
    chooser = Mock(
        side_effect=[(str(path), ""), ("", ""), (str(tmp_path / "missing.json"), "")]
    )
    monkeypatch.setattr(QFileDialog, "getOpenFileName", chooser)
    tab.import_button.click()
    previous = tab.timeline
    tab.regional_import_button.click()
    assert "local.json" in tab.status_label.text()
    tab.regional_import_button.click()
    assert "missing.json" in tab.status_label.text()
    assert tab.status_label.property("state") == "error"
    assert tab.timeline is previous

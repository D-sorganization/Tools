"""Putting distance changes preserve the accepted shot and its plotted evidence."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from pytestqt.qtbot import QtBot  # noqa: E402

from rate_of_closure.ui.pyqt6.controls_panel import ControlsPanel  # noqa: E402
from rate_of_closure.ui.pyqt6.putting_tab import PuttingTab  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def breaking_putt(qtbot: QtBot) -> tuple[ControlsPanel, PuttingTab]:
    """Use the real distance selector with a nonzero break and effective rim."""
    controls = ControlsPanel()
    tab = PuttingTab()
    qtbot.addWidget(controls)
    qtbot.addWidget(tab)
    controls.distanceUnitChanged.connect(tab.refresh_units)
    tab.stroke_controls().speed_spin.setValue(1.55)
    tab.green_controls().grade_spin.setValue(2.0)
    tab.green_controls().aspect_spin.setValue(-90.0)

    return controls, tab


def test_unit_change_converts_both_apex_distances(
    breaking_putt: tuple[ControlsPanel, PuttingTab],
) -> None:
    """Switch both apex distances while keeping the capture margin in mm."""
    controls, tab = breaking_putt
    result = tab.result()
    document = tab.document()
    assert document is not None and document.effective_hole_radius_m > 0
    apex = tab._rows["putt_apex_break_m"].value_label
    margin = tab._rows["putt_capture_margin_m"].value_label
    assert apex.text() == "-0.69 yd at 3.56 yd"
    for unit, expected in (("m", "-0.63 m at 3.26 m"), ("yd", "-0.69 yd at 3.56 yd")):
        controls._unit_combos["distance"].setCurrentText(unit)
        assert tab.result() is result
        assert tab.document() is document
        assert apex.text() == expected
        assert margin.text() == "-362.1 mm of 31.9 mm effective radius"
        axes = tab._plot_view.path_axes()
        assert f"[{unit}]" in axes.get_xlabel()


def test_unit_change_keeps_the_break_and_capture_overlays(
    breaking_putt: tuple[ControlsPanel, PuttingTab],
) -> None:
    """A redraw needs the accepted document as well as the trajectory."""
    controls, tab = breaking_putt
    expected = {"Start line", "Apex break", "Effective rim at arrival speed"}
    for unit in ("yd", "m", "yd"):
        controls._unit_combos["distance"].setCurrentText(unit)
        axes = tab._plot_view.path_axes()
        assert expected <= set(axes.get_legend_handles_labels()[1])

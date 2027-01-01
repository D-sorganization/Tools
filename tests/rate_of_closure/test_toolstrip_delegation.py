"""Isolated command routing without a main window or project operations."""

from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import Mock, call

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("pytestqt")

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QListWidget, QMenu, QTextBrowser, QToolButton
from pytestqt.qtbot import QtBot

from rate_of_closure.application.commands import AppCommandId
from rate_of_closure.ui.pyqt6.app_toolstrip import (
    ApplicationToolstrip,
    ModuleManagerDialog,
    ModuleManagerHost,
    ToolstripHost,
)
from rate_of_closure.ui.pyqt6.workspace_navigation import PrimaryModuleEntry

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def host() -> Mock:
    """Record only calls belonging to the toolstrip host protocol."""
    return Mock(spec=ToolstripHost)


@pytest.fixture
def strip(qtbot: QtBot, host: Mock) -> ApplicationToolstrip:
    """Keep the component independent of the simulator-backed main window."""
    widget = ApplicationToolstrip(host)
    qtbot.addWidget(widget)
    return widget


def test_losing_the_recent_path_removes_every_stale_reference(
    strip: ApplicationToolstrip, host: Mock
) -> None:
    """Keep the short label and detailed status in sync across transitions."""
    path = Path("examples") / "study.json"
    action = strip.command(AppCommandId.FILE_OPEN_RECENT_WORKSPACE)
    strip.set_open_recent_available(True, str(path))
    assert action.text() == "Open Recent (study.json)"
    assert str(path) in action.statusTip()
    assert action.statusTip() == action.toolTip()
    action.trigger()
    host.open_recent_workspace.assert_called_once()
    strip.set_open_recent_available(True, "")
    assert not action.isEnabled()
    assert "study.json" not in action.text() + action.statusTip() + action.toolTip()
    assert "no recent" in action.statusTip().lower()
    with pytest.raises(TypeError, match="AppCommandId"):
        strip.command(cast(AppCommandId, action.objectName()))


def test_host_gets_distinct_views_and_layouts_in_trigger_order(
    strip: ApplicationToolstrip, host: Mock
) -> None:
    """Handlers bound in loops must preserve each action's own identifier."""
    for command in (AppCommandId.VIEW_SHOW_SWING, AppCommandId.VIEW_SHOW_IMPACT):
        strip.command(command).trigger()
    for layout in ("split_vertical", "single"):
        action = strip.findChild(QAction, f"view.layout.{layout}")
        assert action is not None
        action.trigger()
    assert host.show_compositor_view.call_args_list == [call("swing"), call("impact")]
    assert host.show_compositor_layout.call_args_list == [
        call("split_vertical"),
        call("single"),
    ]


def test_shortcut_help_uses_the_current_binding_and_strips_mnemonics(
    strip: ApplicationToolstrip,
) -> None:
    """A changed shortcut should be discoverable without rebuilding the toolbar."""
    action = strip.command(AppCommandId.FILE_SAVE_WORKSPACE)
    action.setText("&Save example")
    action.setShortcut(QKeySequence("Alt+F7"))
    strip.show_shortcut_help()
    dialog = strip.shortcut_dialog()
    assert dialog is not None
    browser = dialog.findChild(QTextBrowser, "shortcutHelpBrowser")
    assert browser is not None
    binding = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
    assert f"Save example: {binding}" in browser.toPlainText().splitlines()
    dialog.close()


def test_theme_placeholder_yields_to_the_launcher_menu(
    strip: ApplicationToolstrip,
) -> None:
    """A missing launcher must leave the unavailable reason intact."""
    placeholder = strip.command(AppCommandId.GLOBAL_TOGGLE_THEME)
    with pytest.raises(ValueError, match="theme menu"):
        strip.bind_theme_menu(cast(QMenu, None))
    assert not placeholder.isEnabled()
    assert placeholder.statusTip()
    strip.bind_theme_menu(QMenu("Theme", strip))
    assert not placeholder.isVisible()
    assert not placeholder.statusTip()


def test_rejected_visibility_toggle_reloads_host_state_and_keeps_selection(
    qtbot: QtBot,
) -> None:
    """A rejected toggle must not drift from the host's accepted entries."""
    host = Mock(spec=ModuleManagerHost)
    host.primary_module_entries.return_value = (
        PrimaryModuleEntry("base", "Base", visible=True, required=True),
        PrimaryModuleEntry("plot", "Plot", visible=False, required=False),
    )
    host.set_primary_module_visible.return_value = False
    dialog = ModuleManagerDialog(host)
    qtbot.addWidget(dialog)
    listing = dialog.findChild(QListWidget)
    down = dialog.findChild(QToolButton, "moveModuleDownButton")
    restore = dialog.findChild(QToolButton, "restoreModulesButton")
    assert listing is not None and down is not None and restore is not None
    listing.setCurrentRow(-1)
    down.click()
    host.move_primary_module.assert_not_called()
    dialog.module_item("plot").setCheckState(Qt.CheckState.Checked)
    host.set_primary_module_visible.assert_called_once_with("plot", True)
    assert dialog.module_item("plot").checkState() == Qt.CheckState.Unchecked
    assert listing.currentItem() is dialog.module_item("plot")
    down.click()
    host.move_primary_module.assert_called_once_with("plot", 1)
    restore.click()
    host.restore_default_workspace.assert_called_once()
    with pytest.raises(ValueError, match="unknown module"):
        dialog.module_item("missing")

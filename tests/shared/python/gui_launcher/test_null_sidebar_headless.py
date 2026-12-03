"""Headless fallback must not construct a widgets QLabel without QApplication."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from shared.python.gui_launcher.tools_sidebar_integration import NullToolsSidebar

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CHILD = textwrap.dedent(
    """
    import os
    from pathlib import Path

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QCoreApplication

    # The process owns this application for the whole check. Dropping the
    # reference destroys it and hides the abort this test exists to catch.
    core_app = QCoreApplication([])
    if core_app.instance() is not core_app:
        raise RuntimeError("QCoreApplication was not installed")
    from shared.python.gui_launcher.tools_sidebar_integration import (
        NullToolsSidebar,
    )

    sidebar = NullToolsSidebar()
    kind = "stub" if sidebar.widget() is sidebar else type(sidebar.widget()).__name__
    Path(os.environ["NULL_SIDEBAR_RESULT"]).write_text(kind, encoding="utf-8")
    """
)
_WIDGETS_CHILD = textwrap.dedent(
    """
    import os
    from pathlib import Path

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    widgets_app = QApplication([])
    if not isinstance(widgets_app, QApplication):
        raise RuntimeError("widgets application was not installed")
    from shared.python.gui_launcher.tools_sidebar_integration import (
        NullToolsSidebar,
    )

    sidebar = NullToolsSidebar()
    kind = "stub" if sidebar.widget() is sidebar else type(sidebar.widget()).__name__
    Path(os.environ["NULL_SIDEBAR_RESULT"]).write_text(kind, encoding="utf-8")
    """
)


def _run_sidebar_child(source: str, tmp_path: Path) -> tuple[int, str]:
    """Run one fresh interpreter and return its exit code and result text."""
    if NullToolsSidebar.__name__ not in source:
        raise AssertionError("child must construct NullToolsSidebar")
    result_path = tmp_path / "result.txt"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["MPLBACKEND"] = "Agg"
    env["NULL_SIDEBAR_RESULT"] = str(result_path)
    completed = subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    written = result_path.read_text(encoding="utf-8") if result_path.exists() else ""
    return completed.returncode, written


@pytest.mark.unit
def test_null_sidebar_survives_qcoreapplication_only(tmp_path: Path) -> None:
    """A core-only Qt process must stay alive and keep the pure-Python stub."""
    pytest.importorskip("PyQt6")
    code, kind = _run_sidebar_child(_CHILD, tmp_path)
    assert code == 0
    assert kind == "stub"


@pytest.mark.unit
def test_null_sidebar_builds_label_when_widgets_app_exists(tmp_path: Path) -> None:
    """A real widgets application still receives the not-installed notice."""
    pytest.importorskip("PyQt6")
    code, kind = _run_sidebar_child(_WIDGETS_CHILD, tmp_path)
    assert code == 0
    assert kind == "QLabel"

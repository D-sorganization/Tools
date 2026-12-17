"""Dropping a durable ensemble tab must never destroy a running QThread.

Qt aborts the whole process ("QThread: Destroyed while thread is still
running") when a ``QThread`` object is destroyed before its thread exits. The
tab's capability and run workers had no owner but the tab, so a tab collected
while a worker still ran killed the pytest-xdist worker that held it. The
scenario runs in a subprocess so a regression fails this test instead of
aborting the test session.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

ROOT = Path(__file__).resolve().parents[2]

_SCENARIO = textwrap.dedent(
    """
    import gc
    import time

    from PyQt6.QtWidgets import QApplication

    from rate_of_closure.application.durable_ensemble import DurableEnsembleCapability
    from rate_of_closure.ui.pyqt6.durable_ensemble_tab import DurableEnsembleTab
    from rate_of_closure.ui.pyqt6.durable_ensemble_worker import live_worker_count


    class SlowClient:
        def capability(self):
            time.sleep(0.02)
            return DurableEnsembleCapability(True, "/api/rate-of-closure/v1")


    app = QApplication([])
    for _ in range(10):
        tab = DurableEnsembleTab(SlowClient(), lambda: None)
        del tab
        gc.collect()
        app.processEvents()
    deadline = time.monotonic() + 10.0
    while live_worker_count() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert live_worker_count() == 0, live_worker_count()
    print("survived")
    """
)


def test_dropped_tab_does_not_destroy_running_capability_thread() -> None:
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen"}
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT / "src"), env.get("PYTHONPATH")))
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and inline script
        [sys.executable, "-c", _SCENARIO],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert "Destroyed while thread" not in result.stderr, result.stderr
    assert result.returncode == 0, result.stderr
    assert "survived" in result.stdout

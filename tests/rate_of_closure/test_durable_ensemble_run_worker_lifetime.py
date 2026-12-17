"""Dropping a running DurableEnsembleRunWorker must not destroy its QThread.

Companion to ``test_durable_ensemble_thread_lifetime.py``, which covers the
capability worker. Both worker classes inherit the same retention; this pins the
run worker too. The scenario runs in a subprocess so a regression (Qt's
"QThread: Destroyed while thread is still running" abort) fails this test
instead of killing the test session.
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

    from PyQt6.QtCore import QCoreApplication

    from rate_of_closure.ui.pyqt6 import durable_ensemble_worker as dew


    class SlowFailingClient:
        def create(self, request):
            time.sleep(0.05)
            raise RuntimeError("authority offline")


    RunWorker = dew.DurableEnsembleRunWorker
    app = QCoreApplication([])
    for generation in range(5):
        worker = RunWorker(SlowFailingClient(), object(), generation, 1)
        worker.start()
        del worker
        gc.collect()
        app.processEvents()

    deadline = time.monotonic() + 10.0
    while dew.live_worker_count() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert dew.live_worker_count() == 0, dew.live_worker_count()
    print("survived")
    """
)


def test_dropped_run_worker_does_not_destroy_running_thread() -> None:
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

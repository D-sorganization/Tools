"""Regression tests for matplotlib backend isolation (Tools #6732).

Design by Contract for ``plot_engine.matplotlib_renderer`` and its test module:

* Precondition: none on the process-wide matplotlib backend. Callers (PyQt6
  widgets, exporters, test workers that already ran Qt GUI tests) may have any
  backend configured.
* Postcondition: importing or running the renderer, or importing its test
  module, never imports ``matplotlib.pyplot``, never switches the global
  matplotlib backend, and never registers figures in pyplot's global manager.

CI worker gw3 in run 53169330871 imported the renderer test module after a
Sidekick GUI test had switched matplotlib to QtAgg; the module-level
``matplotlib.use("Agg")`` then forced ``pyplot.switch_backend("Agg")`` in a
process with a live QApplication, and pytest-qt's next ``_process_events()``
crashed the worker with a segmentation fault.

Each scenario runs in a child interpreter so a backend regression fails one
test instead of leaving a half-switched backend in the xdist worker.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_SHARED_PYTHON = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[5]

# A sentinel backend that the renderer must leave untouched.
_SENTINEL_BACKEND = "svg"

_RENDERER_ISOLATION_SCRIPT = textwrap.dedent(
    """
    import sys

    import matplotlib

    matplotlib.rcParams["backend"] = "svg"
    backend_before = matplotlib.get_backend()

    import plot_engine.matplotlib_renderer as renderer_module
    from plot_engine.specs import PlotSpec, SeriesData

    assert "matplotlib.pyplot" not in sys.modules, (
        "importing plot_engine.matplotlib_renderer imported matplotlib.pyplot"
    )

    renderer = renderer_module.MatplotlibRenderer()
    fig = renderer.render(
        PlotSpec(
            title="Test",
            series=[
                SeriesData(name="s1", x=[0.0, 1.0, 2.0], y=[0.0, 1.0, 4.0]),
            ],
        )
    )
    assert fig.axes, "render returned a figure without axes"
    assert fig.axes[0].get_title() == "Test"
    assert len(fig.axes[0].lines) >= 1

    png = renderer.to_image(
        PlotSpec(series=[SeriesData(name="s", x=[0.0, 1.0], y=[0.0, 1.0])]),
        fmt="png",
        dpi=72,
    )
    assert png[:4] == b"\\x89PNG"

    assert "matplotlib.pyplot" not in sys.modules, (
        "rendering imported matplotlib.pyplot"
    )
    assert matplotlib.get_backend() == backend_before == "svg", (
        f"renderer switched backend to {matplotlib.get_backend()!r}"
    )
    """
)

_RENDERER_TEST_MODULE_ISOLATION_SCRIPT = textwrap.dedent(
    """
    import sys

    import matplotlib

    matplotlib.rcParams["backend"] = "svg"
    backend_before = matplotlib.get_backend()

    import plot_engine.tests.test_matplotlib_renderer  # noqa: F401

    assert "matplotlib.pyplot" not in sys.modules, (
        "importing test_matplotlib_renderer imported matplotlib.pyplot"
    )
    assert matplotlib.get_backend() == backend_before == "svg", (
        "importing test_matplotlib_renderer switched the global backend to "
        f"{matplotlib.get_backend()!r}"
    )
    """
)


def _child_env() -> dict[str, str]:
    entries = [str(_SHARED_PYTHON), str(_REPO_ROOT / "src")]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        entries.append(existing)
    return {
        **os.environ,
        "MPLBACKEND": _SENTINEL_BACKEND,
        "PYTHONPATH": os.pathsep.join(entries),
    }


def _run_child(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=_child_env(),
        timeout=120,
        check=False,
    )


def test_renderer_import_and_render_do_not_touch_pyplot_or_backend() -> None:
    result = _run_child(_RENDERER_ISOLATION_SCRIPT)

    assert result.returncode == 0, result.stderr


def test_renderer_test_module_import_preserves_worker_backend() -> None:
    result = _run_child(_RENDERER_TEST_MODULE_ISOLATION_SCRIPT)

    assert result.returncode == 0, result.stderr


_CONFTEST_GUARD_SCRIPT = textwrap.dedent(
    """
    import importlib
    import importlib.util
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, "__REPO_ROOT__")

    import matplotlib

    matplotlib.rcParams["backend"] = "Agg"

    spec = importlib.util.spec_from_file_location(
        "tools_root_conftest", Path("__REPO_ROOT__") / "conftest.py"
    )
    conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conftest)
    conftest.pytest_sessionstart(None)
    assert conftest._matplotlib_backend_snapshot == "Agg"

    # Collection leak: a sidekick module ran mpl.use("QtAgg") before
    # pyplot was imported, which only rewrites rcParams["backend"].
    matplotlib.use("QtAgg")
    assert "matplotlib.pyplot" not in sys.modules

    def fake_request(file_name):
        return SimpleNamespace(
            node=SimpleNamespace(path=Path("some/tests") / file_name)
        )

    # The ODE solver test exercises real pyplot without choosing a
    # backend: the guard must present the session backend during it and
    # restore the leaked value afterwards.
    guard = conftest._restore_matplotlib_backend_around(
        fake_request("test_ode_solver.py")
    )
    next(guard)
    assert matplotlib.rcParams["backend"] == "Agg", (
        "guard did not restore session backend for pyplot test"
    )
    import matplotlib.pyplot as plt

    plt.figure()
    plt.close("all")
    try:
        next(guard)
    except StopIteration:
        pass
    assert matplotlib.rcParams["backend"] == "QtAgg", (
        "guard did not restore leaked backend after pyplot test"
    )

    # Every other test keeps the leaked rcParams value untouched: the
    # guard must not rewrite the backend for backend-switching module
    # imports/reloads (Tools #6732 CI failure).
    guard = conftest._restore_matplotlib_backend_around(
        fake_request("test_wgs_reactor_calculator.py")
    )
    next(guard)
    assert matplotlib.rcParams["backend"] == "QtAgg", (
        "guard changed backend for backend-switching module test"
    )
    try:
        next(guard)
    except StopIteration:
        pass
    """
)


def test_root_conftest_backend_guard_scopes_restore_to_pyplot_tests() -> None:
    script = _CONFTEST_GUARD_SCRIPT.replace("__REPO_ROOT__", _REPO_ROOT.as_posix())
    result = _run_child(script)

    assert result.returncode == 0, result.stderr


_WGS_RELOAD_SCRIPT = textwrap.dedent(
    """
    import importlib
    import sys

    sys.path.insert(0, "__REPO_ROOT__")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure()
    # Simulate the CI xdist worker where the wgs module's import-time
    # mpl.use("QtAgg") raised ImportError ("Cannot load backend
    # 'QtAgg' ... as 'headless' is currently running"): make the
    # backend switch fail, then reload the module.
    matplotlib.rcParams["backend"] = "Agg"

    def _fail_switch(new_backend):
        raise ImportError("Cannot load backend: headless running")

    plt.switch_backend = _fail_switch

    from sidekick.process_calculators import wgs_reactor_calculator as wgs

    importlib.reload(wgs)
    assert hasattr(wgs, "Figure"), "Figure undefined after backend failure"
    assert hasattr(wgs, "FigureCanvas"), "FigureCanvas undefined"
    wgs.Figure(figsize=(1, 1))
    """
)


def test_wgs_reactor_module_binds_figure_when_backend_switch_fails() -> None:
    script = _WGS_RELOAD_SCRIPT.replace("__REPO_ROOT__", _REPO_ROOT.as_posix())
    result = _run_child(script)

    assert result.returncode == 0, result.stderr

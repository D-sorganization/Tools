from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "benchmark-suite.yml"


def test_benchmark_suite_scheduled_cadence_is_weekly() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    on = workflow.get("on", workflow.get(True, {}))
    assert isinstance(on, dict)
    schedule = on.get("schedule", [])
    crons = [entry.get("cron") for entry in schedule if isinstance(entry, dict)]
    assert crons == ["0 6 * * 0"]


def test_benchmark_suite_uses_an_isolated_virtual_environment() -> None:
    """A damaged shared pip installation must not contaminate benchmark jobs."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["benchmark-foundation"]["steps"]
    setup_index = next(
        index
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    )

    verify_step = steps[setup_index + 1]
    assert verify_step["name"] == "Verify Python runtime"
    assert "sys.version_info" in verify_step["run"]

    venv_step = steps[setup_index + 2]
    assert venv_step["name"] == "Create isolated benchmark virtual environment"
    assert 'python -m venv "$RUNNER_TEMP/benchmark-venv"' in venv_step["run"]
    assert (
        'echo "$RUNNER_TEMP/benchmark-venv/bin" >> "$GITHUB_PATH"' in venv_step["run"]
    )
    assert (
        'echo "VIRTUAL_ENV=$RUNNER_TEMP/benchmark-venv" >> "$GITHUB_ENV"'
        in venv_step["run"]
    )
    assert (
        '"$RUNNER_TEMP/benchmark-venv/bin/python" -m pip --version' in venv_step["run"]
    )


def test_benchmark_suite_does_not_repair_the_shared_interpreter_in_place() -> None:
    workflow_text = WORKFLOW.read_text(encoding="utf-8")

    assert "python -m ensurepip --upgrade" not in workflow_text
    assert 'python -m pip install "numpy>=2.0.1"' in workflow_text


def test_benchmark_suite_pip_bootstrap_reinstalls_pip_cleanly() -> None:
    """--ignore-installed skips the uninstall and leaves a mixed pip install.

    The venv's ensurepip pip (26.3.1 on the fleet CPython) must be replaced by
    an upgrading install so no 26.3.1 modules survive beside 26.0.1 metadata;
    otherwise the next ``python -m pip`` dies importing
    ``get_runnable_pip`` from ``pip._internal.utils.misc``.
    """
    workflow_text = WORKFLOW.read_text(encoding="utf-8")

    assert '--ignore-installed "pip<26.1"' not in workflow_text
    assert (
        'python -m pip install --upgrade "pip<26.1" "setuptools>=61.0,<82" wheel'
        in workflow_text
    )


def test_benchmark_suite_seeds_python_before_setup_python() -> None:
    """Debian 12 runners have no downloadable build, so the seed is the source."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["benchmark-foundation"]["steps"]
    setup_index = next(
        index
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    )
    seed = steps[setup_index - 1]
    setup = steps[setup_index]

    assert "bash .github/scripts/seed-python-toolcache.sh" in seed["run"]
    assert f'"{setup["with"]["python-version"]}" "$RUNNER_ARCH"' in seed["run"]
    assert "if" not in seed
    assert "continue-on-error" not in seed
    assert setup["env"]["AGENT_TOOLSDIRECTORY"] == seed["env"]["SEEDED_TOOL_CACHE"]

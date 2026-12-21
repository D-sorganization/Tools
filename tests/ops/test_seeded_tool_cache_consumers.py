"""Workflow wiring for the job-local Python tool-cache seed (#6476, #6475).

Heavy, Release and Benchmark point ``actions/setup-python`` at a private
``${{ runner.temp }}/_tool_cache`` so a job cannot race the shared runner
cache. Nothing populated that tree, and setup-python cannot download a build
for Debian 12, so those jobs failed with "The version '3.11' with architecture
'x64' was not found for Debian 12" whenever the private tree happened to be
empty. Every such setup-python must therefore be preceded by the seed, asked
for the same pin.

The benchmark venv failure is pinned here too: ``pip install --ignore-installed
pip`` lays one pip release over another without removing the old files, so the
venv's pip imported modules from two releases and died on its next run.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
SEED_ACTION_DIR = REPO_ROOT / ".github" / "actions" / "seed-python-toolcache"
SEED_ACTION = "./.github/actions/seed-python-toolcache"
JOB_LOCAL_CACHE = "${{ runner.temp }}/_tool_cache"
# ``pip install ... pip<26.1``: pip itself among the requirements, not the
# ``python -m pip install`` that every install line starts with.
INSTALLS_PIP = re.compile(r"\binstall\b.*\s\"?pip(?=[<>=!~\"\s]|$)")

SEEDED_JOBS = (
    ("heavy-integration-tests.yml", "run-heavy-tests"),
    ("benchmark-suite.yml", "benchmark-foundation"),
    ("release.yml", "analyse-commits"),
    ("release.yml", "validate"),
    ("release.yml", "bump-version"),
    ("release.yml", "wheel-artifact"),
)


def _steps(workflow: str, job: str) -> list[dict[str, Any]]:
    data = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    steps: list[dict[str, Any]] = data["jobs"][job]["steps"]
    return steps


def _isolated_setups(steps: list[dict[str, Any]]) -> list[int]:
    """Indexes of setup-python steps that resolve from the job-local cache."""
    return [
        index
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/setup-python@")
        and (step.get("env") or {}).get("AGENT_TOOLSDIRECTORY") == JOB_LOCAL_CACHE
    ]


@pytest.mark.parametrize(("workflow", "job"), SEEDED_JOBS)
def test_job_local_setup_python_is_seeded_first_with_the_same_pin(
    workflow: str, job: str
) -> None:
    steps = _steps(workflow, job)
    setups = _isolated_setups(steps)
    assert setups, f"{workflow}:{job} no longer isolates setup-python"

    for setup_index in setups:
        pin = steps[setup_index]["with"]["python-version"]
        seeds = [
            step for step in steps[:setup_index] if step.get("uses") == SEED_ACTION
        ]
        assert seeds, (
            f"{workflow}:{job} resolves Python {pin} from an empty job-local "
            "cache; seed it before setup-python"
        )
        assert seeds[-1]["with"]["python-version"] == pin, (
            "the seed must be asked for the pin setup-python installs"
        )
        assert not seeds[-1].get("continue-on-error"), (
            "a failed seed must stop the job, not fall through to setup-python"
        )


def test_seed_action_fills_the_tree_setup_python_reads() -> None:
    action = yaml.safe_load(
        (SEED_ACTION_DIR / "action.yml").read_text(encoding="utf-8")
    )
    assert action["inputs"]["python-version"]["required"] is True
    (step,) = action["runs"]["steps"]
    run = step["run"]

    assert "seed-python-toolcache.sh" in run
    assert '"${RUNNER_TEMP}/_tool_cache"' in run, (
        "the seed destination must be the tree AGENT_TOOLSDIRECTORY names"
    )
    assert '"$RUNNER_ARCH"' in run, "version and architecture are bound together"
    assert "|| true" not in run
    assert "2>/dev/null" not in run


def test_benchmark_never_overlays_pip_with_ignore_installed() -> None:
    steps = _steps("benchmark-suite.yml", "benchmark-foundation")
    install = next(step for step in steps if step.get("name") == "Install dependencies")
    pip_lines = [
        line for line in install["run"].splitlines() if INSTALLS_PIP.search(line)
    ]

    assert pip_lines, "the pip pin moved; update this regression"
    for line in pip_lines:
        assert "--ignore-installed" not in line, (
            "--ignore-installed leaves the previous pip's modules behind and "
            "the mixed install fails with ImportError get_runnable_pip"
        )

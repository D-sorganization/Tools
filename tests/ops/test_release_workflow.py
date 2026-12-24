"""Contracts for bounded, file-backed release notes in release automation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "release.yml"

# The jobs that resolve an interpreter through actions/setup-python.
PYTHON_JOBS = ("analyse-commits", "validate", "bump-version", "wheel-artifact")


def _workflow() -> dict[str, Any]:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(step for step in job["steps"] if step.get("name") == name)


def test_release_notes_cross_job_boundaries_as_an_artifact() -> None:
    jobs = _workflow()["jobs"]

    assert "changelog_entry" not in jobs["analyse-commits"].get("outputs", {})
    assert _step(jobs["analyse-commits"], "Upload release notes")["with"]["path"] == (
        "release-changelog-entry.md"
    )
    for job_name in ("bump-version", "github-release"):
        download = _step(jobs[job_name], "Download release notes")
        assert download["with"]["name"] == "release-changelog-entry"


def test_release_steps_read_notes_from_a_file_not_an_environment_variable() -> None:
    jobs = _workflow()["jobs"]
    relevant_steps = (
        _step(jobs["bump-version"], "Update CHANGELOG.md"),
        _step(jobs["bump-version"], "Open version bump PR"),
        _step(jobs["github-release"], "Create GitHub Release"),
    )

    for step in relevant_steps:
        assert "CHANGELOG_ENTRY" not in step.get("env", {})
        assert "release-changelog-entry.md" in step["run"]


def test_release_analysis_selects_supported_python_before_tomllib() -> None:
    steps = _workflow()["jobs"]["analyse-commits"]["steps"]
    read_index = next(
        index
        for index, step in enumerate(steps)
        if step.get("name") == "Read current version"
    )
    setup_index, setup = next(
        (index, step)
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    )

    assert setup_index < read_index
    assert setup["uses"] == (
        "actions/setup-python@ece7cb06caefa5fff74198d8649806c4678c61a1"
    )
    assert setup["with"]["python-version"] == "3.12"


def _setup_python_indexes(steps: list[dict[str, Any]]) -> list[int]:
    return [
        index
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    ]


def test_release_python_jobs_resolve_the_persistent_tool_cache() -> None:
    """``runner.temp`` is emptied per job, so a cache there can never hit."""
    workflow = _workflow()
    scopes = [workflow, *workflow["jobs"].values()]
    scopes += [step for job in workflow["jobs"].values() for step in job["steps"]]

    for scope in scopes:
        assert "AGENT_TOOLSDIRECTORY" not in scope.get("env", {})


def test_release_python_jobs_pin_one_supported_interpreter() -> None:
    """All four jobs that set up Python keep the same pin and no redirect.

    ``setup-python`` resolves ``$RUNNER_TOOL_CACHE`` on these slots, which is
    where the seeded 3.12.16 lives; a per-step ``AGENT_TOOLSDIRECTORY`` is what
    sent it to an empty ``runner.temp`` directory in run 51637615332.
    """
    jobs = _workflow()["jobs"]

    for job_name in PYTHON_JOBS:
        steps = jobs[job_name]["steps"]
        setup_indexes = _setup_python_indexes(steps)
        assert len(setup_indexes) == 1, f"{job_name} must set up Python exactly once"
        setup = steps[setup_indexes[0]]

        assert setup["with"]["python-version"] == "3.12"
        assert "AGENT_TOOLSDIRECTORY" not in setup.get("env", {})
        assert "RUNNER_TOOL_CACHE" not in setup.get("env", {})


def test_release_installs_stay_out_of_the_persistent_interpreter() -> None:
    """Installs after setup-python go to a job-local venv (#6482)."""
    installing_jobs = []
    for name, job in _workflow()["jobs"].items():
        steps = job["steps"]
        setup = _setup_python_indexes(steps)
        installs = [
            index
            for index, step in enumerate(steps)
            if "pip install" in step.get("run", "")
        ]
        if not setup or not installs:
            continue
        installing_jobs.append(name)
        venv = next(
            index
            for index, step in enumerate(steps)
            if 'python3 -m venv "$RUNNER_TEMP/release-venv"' in step.get("run", "")
        )
        assert setup[0] < venv < installs[0], name
        assert '"$RUNNER_TEMP/release-venv/bin" >> "$GITHUB_PATH"' in steps[venv]["run"]

    assert installing_jobs == ["validate", "wheel-artifact"]

"""Contract tests gating the WSCG Explorer Vitest suite in CI (Tools#6415).

The suite in ``tests/web/wscg_explorer`` imports ``vitest``, the browser-free
TypeScript contracts in ``src/web/wscg_explorer``, and a fixture resolved from
the repository root, so it can run on the Vitest that ``src/rate_of_closure/web``
already installs during CI. These tests pin the wiring that makes CI execute it:

* ``rate-of-closure-web-distribution.yml`` triggers on every input the suite
  reads and on the static contract validator;
* its ``wheel`` job runs the validator and the suite, from the repository root
  so the root-relative fixture resolves.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "rate-of-closure-web-distribution.yml"
VALIDATOR = "scripts/ci/check_wscg_explorer_ci_contract.py"
SUITE_DIR = "tests/web/wscg_explorer"
SUITE_GLOBS = (
    "src/web/wscg_explorer/**",
    "tests/fixtures/wscg_explorer/**",
    "tests/web/wscg_explorer/**",
)
JOB_NAME = "wheel"

pytestmark = pytest.mark.unit


def _workflow() -> Mapping[Any, Any]:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{WORKFLOW} is not a YAML mapping")
    return data


def _triggers() -> Mapping[Any, Any]:
    data = _workflow()
    # PyYAML loads the bare ``on`` key as the boolean True (YAML 1.1);
    # GitHub also accepts the quoted string form.
    triggers = data.get("on", data.get(True))
    if not isinstance(triggers, dict):
        raise ValueError(f"{WORKFLOW} declares no mapping of triggers")
    return triggers


def _wheel_steps() -> Iterator[Mapping[str, Any]]:
    jobs = _workflow().get("jobs")
    if not isinstance(jobs, dict) or JOB_NAME not in jobs:
        raise ValueError(f"{WORKFLOW} has no {JOB_NAME!r} job")
    job = jobs[JOB_NAME]
    if not isinstance(job, dict):
        raise ValueError(f"{WORKFLOW}:{JOB_NAME} is not a mapping")
    steps = job.get("steps")
    if not isinstance(steps, list):
        raise ValueError(f"{WORKFLOW}:{JOB_NAME} declares no steps")
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError(f"{WORKFLOW}:{JOB_NAME} has a non-mapping step")
        yield step


def _step_running(needle: str) -> Mapping[str, Any]:
    for step in _wheel_steps():
        command = step.get("run")
        if isinstance(command, str) and needle in command:
            return step
    raise AssertionError(f"no {JOB_NAME} step runs a command containing {needle!r}")


@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_trigger_covers_every_suite_input_and_the_validator(event: str) -> None:
    trigger = _triggers()[event]
    assert isinstance(trigger, dict), f"{event} trigger must be a mapping"
    paths = trigger.get("paths")
    assert isinstance(paths, list), f"{event} trigger must declare paths"
    missing = [glob for glob in (*SUITE_GLOBS, VALIDATOR) if glob not in paths]
    assert not missing, f"{event} paths must also include {missing}"


def test_wheel_job_runs_the_static_contract_validator() -> None:
    _step_running(VALIDATOR)


def test_wheel_job_runs_the_suite_from_the_repository_root() -> None:
    step = _step_running(SUITE_DIR)
    command = step["run"]
    assert "vitest run" in command, "the suite must run under vitest"
    # The phase-1 test resolves its fixture from the working directory, so the
    # suite has to run at the repository root, not the web package root.
    assert "working-directory" not in step, (
        "the suite step must not override the repository-root working directory"
    )

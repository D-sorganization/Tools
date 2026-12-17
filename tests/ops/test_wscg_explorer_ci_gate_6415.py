"""Contract tests gating the WSCG Explorer Vitest suite in CI (Tools#6415).

The suite in ``tests/web/wscg_explorer`` imports ``vitest``, the browser-free
TypeScript contracts in ``src/web/wscg_explorer``, and a fixture resolved from
the repository root, so it can run on the Vitest that ``src/rate_of_closure/web``
already installs during CI. These tests pin the wiring that makes CI execute it:

* ``rate-of-closure-web-distribution.yml`` triggers on every input the suite
  reads and on the static contract validator;
* its ``wheel`` job runs the validator and the suite, from the repository root
  so the root-relative fixture resolves;
* the gate can fail the job: neither the gate step nor the ``wheel`` job is
  conditional or ``continue-on-error``, and the step runs exactly the two bare
  commands (no ``|| true``, ``echo`` prefix or ``--passWithNoTests``) on the
  default fail-fast shell.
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
GATE_COMMANDS = (
    f"python {VALIDATOR}",
    f"./src/rate_of_closure/web/node_modules/.bin/vitest run {SUITE_DIR}",
)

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


def _wheel_job() -> Mapping[str, Any]:
    jobs = _workflow().get("jobs")
    if not isinstance(jobs, dict) or JOB_NAME not in jobs:
        raise ValueError(f"{WORKFLOW} has no {JOB_NAME!r} job")
    job = jobs[JOB_NAME]
    if not isinstance(job, dict):
        raise ValueError(f"{WORKFLOW}:{JOB_NAME} is not a mapping")
    return job


def _wheel_steps() -> Iterator[Mapping[str, Any]]:
    job = _wheel_job()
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


def _command_lines(step: Mapping[str, Any]) -> tuple[str, ...]:
    command = step.get("run")
    if not isinstance(command, str):
        raise ValueError(f"{WORKFLOW}:{JOB_NAME} gate step has no run command")
    return tuple(line.strip() for line in command.splitlines() if line.strip())


def _run_defaults(scope: Mapping[str, Any]) -> Mapping[Any, Any]:
    defaults = scope.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError(f"{WORKFLOW} has a non-mapping defaults block")
    run = defaults.get("run", {})
    if not isinstance(run, dict):
        raise ValueError(f"{WORKFLOW} has a non-mapping defaults.run block")
    return run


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
    for scope_name, scope in (("workflow", _workflow()), (JOB_NAME, _wheel_job())):
        assert "working-directory" not in _run_defaults(scope), (
            f"{scope_name} defaults.run must not move the suite off the repository root"
        )


def test_gate_step_runs_exactly_the_bare_validator_and_suite_commands() -> None:
    # Pins the exact invocation: ``|| true``, ``; true``, an ``echo`` prefix or
    # ``--passWithNoTests`` would each let the gate pass without gating.
    assert _command_lines(_step_running(SUITE_DIR)) == GATE_COMMANDS


def test_gate_step_runs_on_the_default_fail_fast_shell() -> None:
    # The default ``bash -e`` shell stops at the first failing command; a
    # custom shell could swallow the validator's non-zero exit.
    assert "shell" not in _step_running(SUITE_DIR), "the gate step must not set shell"
    for scope_name, scope in (("workflow", _workflow()), (JOB_NAME, _wheel_job())):
        assert "shell" not in _run_defaults(scope), (
            f"{scope_name} defaults.run must not replace the fail-fast shell"
        )


@pytest.mark.parametrize("scope_name", ["gate step", f"{JOB_NAME} job"])
def test_gate_is_unconditional_and_can_fail_the_job(scope_name: str) -> None:
    scope = _step_running(SUITE_DIR) if scope_name == "gate step" else _wheel_job()
    assert "if" not in scope, f"the {scope_name} must not be conditional"
    assert scope.get("continue-on-error", False) is False, (
        f"the {scope_name} must not set continue-on-error"
    )

"""Contracts for the vendored, report-only PR body lint workflow (RM #2427)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/pr-body-lint.yml"
TEXT = WORKFLOW.read_text(encoding="utf-8")
DOC: dict[Any, Any] = yaml.safe_load(TEXT)
# YAML 1.1 parses the bare ``on`` key as boolean True.
TRIGGERS: dict[str, Any] = DOC[True] if True in DOC else DOC["on"]
MODULE_CALL = "python3 -m shared_scripts.pr_closing_ref"


def _run_step() -> dict[str, Any]:
    steps = DOC["jobs"]["lint"]["steps"]
    return next(s for s in steps if MODULE_CALL in s.get("run", ""))


def test_no_cross_visibility_call_and_no_pull_request_target() -> None:
    """Public Tools cannot call an internal reusable workflow (zero-job failure)."""
    assert not {"workflow_call", "pull_request_target"} & set(TRIGGERS)
    jobs = DOC["jobs"].values()
    assert all("uses" not in job for job in jobs)
    uses = [s.get("uses", "") for j in jobs for s in j["steps"]]
    assert not any("Repository_Management" in item for item in uses)


def test_triggers_permissions_runner_and_fork_guard() -> None:
    types = {"opened", "edited", "synchronize", "reopened"}
    types |= {"labeled", "unlabeled", "ready_for_review"}  # waiver re-lint
    assert set(TRIGGERS["pull_request"]["types"]) == types
    assert "merge_group" in TRIGGERS
    assert DOC["permissions"] == {"contents": "read"}
    assert "${{ secrets." not in TEXT
    for name, event in (("lint", "pull_request"), ("merge-group-noop", "merge_group")):
        job = DOC["jobs"][name]
        assert job["runs-on"] == "d-sorg-fleet"
        assert "head.repo.full_name == github.repository" in job["if"]
        assert event in job["if"]


def test_checkout_is_the_trusted_base() -> None:
    steps = DOC["jobs"]["lint"]["steps"]
    checkout = next(s for s in steps if "checkout@" in s.get("uses", ""))
    ref = "${{ github.event.pull_request.base.sha }}"  # trusted base, never head
    assert checkout["with"] == {"ref": ref, "persist-credentials": False}


def test_run_step_binds_no_contributor_metadata_into_the_log() -> None:
    """The step preamble echoes every ``env:`` value into the run log.

    Run 50760064859 leaked PR title, body and author that way; the event
    payload file is the only input the step may rely on.
    """
    step = _run_step()
    assert "env" not in step
    for leaked in (
        "PR_TITLE",
        "PR_BODY_JSON",
        "PR_LABELS_JSON",
        "PR_NUMBER",
        "PR_AUTHOR",
        "toJSON",
    ):
        assert leaked not in TEXT


def test_no_masking_and_module_exit_codes_propagate() -> None:
    for job in DOC["jobs"].values():
        assert "continue-on-error" not in job
        assert all("continue-on-error" not in step for step in job["steps"])
    lines = [line.strip() for line in _run_step()["run"].splitlines()]
    call_index = lines.index(MODULE_CALL)
    assert "||" not in lines[call_index]
    # After the real call nothing swallows exit 1 (policy) or 2 (tool error).
    assert not any(line in {"exit 0", "true", ": "} for line in lines[call_index:])


def test_base_contract_skip_never_echoes_probe_stdout() -> None:
    """Probe stdout is untrusted base code output; notices are fixed text."""
    run = _run_step()["run"]
    for line in run.splitlines():
        if "echo" in line or "::notice" in line or "::error" in line:
            assert "$contract" not in line
            assert "$expected" not in line
    assert "::notice::trusted base pr-body-lint contract is" not in run
    assert "older or different than 2; report-only skip" in run


def test_base_contract_failures_are_distinct_typed_outcomes() -> None:
    """An unsupported base and a broken probe must not collapse into one skip."""
    run = _run_step()["run"]
    assert "PR_BODY_LINT=SKIP reason=base_contract_absent" in run
    assert "PR_BODY_LINT=SKIP reason=base_contract_version" in run
    assert "PR_BODY_LINT=ERROR reason=base_contract_probe" in run


def test_base_contract_is_verified_not_probed() -> None:
    run = _run_step()["run"]
    assert "--contract-version" in run
    assert "PR_BODY_LINT_CONTRACT=2" in run
    # Incompatible base is a typed skip with a reason, never a silent pass.
    assert "PR_BODY_LINT=SKIP reason=base_contract" in run
    # Existence is not capability: no `[ -f ... ]` probe decides the run.
    assert "[ ! -f shared_scripts/pr_closing_ref.py ]" not in run

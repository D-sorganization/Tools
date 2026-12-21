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


def test_run_step_is_report_only_on_the_trusted_base() -> None:
    steps = DOC["jobs"]["lint"]["steps"]
    checkout = next(s for s in steps if "checkout@" in s.get("uses", ""))
    ref = "${{ github.event.pull_request.base.sha }}"  # trusted base, never head
    assert checkout["with"] == {"ref": ref, "persist-credentials": False}
    run = next(s for s in steps if "pr_closing_ref" in s.get("run", ""))
    assert "python3 -m shared_scripts.pr_closing_ref" in run["run"]
    assert "exit 0" in run["run"]  # absent-on-base skip stays report-only
    assert {"PR_TITLE", "PR_BODY_JSON", "PR_LABELS_JSON", "PR_NUMBER"} <= set(
        run["env"]
    )
    # The module writes its own summary lines; piping its stdout into the
    # summary would duplicate every finding as an unrendered ::warning:: line.
    module_line = next(
        line
        for line in run["run"].splitlines()
        if "python3 -m shared_scripts.pr_closing_ref" in line
    )
    assert "|" not in module_line
    assert DOC["jobs"]["lint"]["continue-on-error"] is True
    assert not any("setup-python" in s.get("uses", "") for s in steps)

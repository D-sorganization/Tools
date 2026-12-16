"""Contracts for the trusted Rate web Worker E2E PyQt gate (Tools #6399)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.ci.rate_web_trusted_gate import (
    FailureClass,
    TrustedGateContractError,
    WorkerE2EOutcome,
    classify_trusted_e2e_outcome,
    format_github_step_summary,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRUSTED_WORKFLOW = (
    REPO_ROOT / ".github" / "workflows" / "rate-web-playwright-trusted.yml"
)
FC = FailureClass


def _summary_payload(summary: str) -> dict[str, object]:
    payload = json.loads(summary.split("```json\n", 1)[1].split("\n```", 1)[0])
    assert isinstance(payload, dict)
    return payload


@pytest.mark.parametrize(
    ("outcome", "failure_class", "run_pyqt", "exit_code"),
    [
        # Runner lost mid-job: infra, never blame PyQt.
        (("failure", False, False, True), FC.INFRA_RUNNER_DISCONNECT, False, 2),
        (("timed_out", False, False, False), FC.INFRA_RUNNER_DISCONNECT, False, 2),
        (("cancelled", False, False, False), FC.INFRA_RUNNER_DISCONNECT, False, 2),
        # Tests ran and failed; PyQt evidence still runs when candidates exist.
        (("failure", True, False, False), FC.TEST_FAILURE, False, 1),
        (("failure", True, True, False), FC.TEST_FAILURE, True, 1),
        # Green worker that lost its candidates fails closed.
        (("success", True, False, False), FC.ARTIFACT_CONTRACT_VIOLATION, False, 1),
        (("success", True, True, False), FC.PASS, True, 0),
    ],
)
def test_classification_table(
    outcome: tuple[str, bool, bool, bool],
    failure_class: FailureClass,
    run_pyqt: bool,
    exit_code: int,
) -> None:
    decision = classify_trusted_e2e_outcome(WorkerE2EOutcome(*outcome))

    assert decision.failure_class is failure_class
    assert decision.should_run_pyqt is run_pyqt
    assert decision.exit_code == exit_code
    assert (decision.pyqt_skipped_reason is None) is run_pyqt
    assert (decision.annotation is None) is (failure_class is FC.PASS)
    if decision.annotation is not None:
        assert decision.annotation.startswith(f"::error title={failure_class}::")


def test_summary_names_infra_disconnect_as_pyqt_skip_reason() -> None:
    decision = classify_trusted_e2e_outcome(
        WorkerE2EOutcome("failure", False, False, True)
    )
    payload = _summary_payload(format_github_step_summary(decision, run_id="1"))

    assert payload["failure_class"] == "INFRA_RUNNER_DISCONNECT"
    assert payload["pyqt_skipped_reason"] == "upstream_infra_runner_disconnect"
    assert payload["run_id"] == "1"


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (WorkerE2EOutcome("bogus", True, True, False), "worker_conclusion"),
        (WorkerE2EOutcome("success", "yes", True, False), "step_outcome_reached"),  # type: ignore[arg-type]
        (WorkerE2EOutcome("success", True, 1, False), "baseline_artifact_present"),  # type: ignore[arg-type]
        ("success", "WorkerE2EOutcome"),
    ],
)
def test_contract_rejects_bad_inputs(value: object, match: str) -> None:
    with pytest.raises(TrustedGateContractError, match=match):
        classify_trusted_e2e_outcome(value)  # type: ignore[arg-type]


def test_summary_rejects_empty_run_id() -> None:
    decision = classify_trusted_e2e_outcome(
        WorkerE2EOutcome("success", True, True, False)
    )
    with pytest.raises(TrustedGateContractError, match="run_id"):
        format_github_step_summary(decision, run_id="")


def test_contract_survives_python_optimize_mode() -> None:
    code = (
        "import scripts.ci.rate_web_trusted_gate as g\n"
        "try: g.classify_trusted_e2e_outcome(g.WorkerE2EOutcome('x', 0, 0, 0))\n"
        "except g.TrustedGateContractError: raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("status", "candidates", "expected_lines", "expected_code"),
    [
        (
            "failure",
            "success",
            ["should_run_pyqt=true", "failure_class=TEST_FAILURE"],
            1,
        ),
        (
            "success",
            "skipped",
            ["should_run_pyqt=false", "failure_class=ARTIFACT_CONTRACT_VIOLATION"],
            1,
        ),
        ("success", "success", ["should_run_pyqt=true", "failure_class=PASS"], 0),
    ],
)
def test_cli_writes_outputs_and_summary(
    tmp_path: Path,
    status: str,
    candidates: str,
    expected_lines: list[str],
    expected_code: int,
) -> None:
    output, summary = tmp_path / "output", tmp_path / "summary"
    argv = ["--worker-status", status, "--candidates-outcome", candidates]
    argv += ["--run-id", "42", "--github-output", str(output)]
    argv += ["--step-summary", str(summary)]

    assert main(argv) == expected_code
    assert output.read_text(encoding="utf-8").splitlines() == expected_lines
    assert _summary_payload(summary.read_text(encoding="utf-8"))["run_id"] == "42"


def test_live_trusted_workflow_wires_gate_step_and_outputs() -> None:
    workflow = yaml.safe_load(TRUSTED_WORKFLOW.read_text(encoding="utf-8"))
    worker = workflow["jobs"]["push-production-worker-e2e"]
    (gate,) = [step for step in worker["steps"] if step.get("id") == "gate"]

    assert worker["steps"][-1] is gate
    assert gate["if"] == "${{ !cancelled() }}"
    assert "python -m scripts.ci.rate_web_trusted_gate" in gate["run"]
    assert "steps.candidates.outcome" in gate["run"]
    for key in ("should_run_pyqt", "failure_class"):
        assert worker["outputs"][key] == f"${{{{ steps.gate.outputs.{key} }}}}"
    for job in workflow["jobs"].values():
        assert "continue-on-error" not in job
        assert all("continue-on-error" not in step for step in job["steps"])

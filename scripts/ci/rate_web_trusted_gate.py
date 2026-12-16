#!/usr/bin/env python3
"""Classify the trusted Rate web Worker E2E outcome and gate PyQt (Tools #6399).

A Worker runner disconnect never uploads the baseline candidates; PyQt must be
skipped then instead of failing on the missing artifact. Contracts use explicit
``if``/``raise`` so ``python -O`` keeps them.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

__all__ = [
    "FailureClass",
    "GateDecision",
    "TrustedGateContractError",
    "WorkerE2EOutcome",
    "classify_trusted_e2e_outcome",
    "format_github_step_summary",
    "main",
]

_WORKER_CONCLUSIONS = frozenset(
    {"success", "failure", "timed_out", "cancelled", "skipped"}
)
_UNREACHED_CONCLUSIONS = frozenset({"failure", "timed_out", "cancelled"})
_FLAGS = (
    "step_outcome_reached",
    "baseline_artifact_present",
    "runner_disconnect_detected",
)


class TrustedGateContractError(ValueError):
    """Raised when a gate precondition is violated."""


class FailureClass(StrEnum):
    """Terminal classification of one trusted Worker E2E run."""

    PASS = "PASS"
    INFRA_RUNNER_DISCONNECT = "INFRA_RUNNER_DISCONNECT"
    TEST_FAILURE = "TEST_FAILURE"
    ARTIFACT_CONTRACT_VIOLATION = "ARTIFACT_CONTRACT_VIOLATION"


_INFRA_MSG = "Worker E2E runner was lost before its tests completed."
_ARTIFACT_MSG = "Worker E2E succeeded without uploading the baseline candidates."
# failure class -> (exit code, PyQt skip reason, error annotation message)
_POLICY: dict[FailureClass, tuple[int, str | None, str | None]] = {
    FailureClass.PASS: (0, None, None),
    FailureClass.TEST_FAILURE: (1, "baseline_candidates_missing", "Worker E2E failed."),
    FailureClass.ARTIFACT_CONTRACT_VIOLATION: (
        1,
        "candidates_not_uploaded",
        _ARTIFACT_MSG,
    ),
    FailureClass.INFRA_RUNNER_DISCONNECT: (
        2,
        "upstream_infra_runner_disconnect",
        _INFRA_MSG,
    ),
}


@dataclass(frozen=True)
class WorkerE2EOutcome:
    """Observed facts about one Worker E2E job run."""

    worker_conclusion: str
    step_outcome_reached: bool
    baseline_artifact_present: bool
    runner_disconnect_detected: bool


@dataclass(frozen=True)
class GateDecision:
    """Immutable gate result consumed by the workflow."""

    failure_class: FailureClass
    should_run_pyqt: bool
    exit_code: int
    pyqt_skipped_reason: str | None
    annotation: str | None


def _require_outcome(outcome: object) -> WorkerE2EOutcome:
    if not isinstance(outcome, WorkerE2EOutcome):
        raise TrustedGateContractError("outcome must be a WorkerE2EOutcome")
    if outcome.worker_conclusion not in _WORKER_CONCLUSIONS:
        raise TrustedGateContractError(
            f"worker_conclusion must be one of {sorted(_WORKER_CONCLUSIONS)}, "
            f"got {outcome.worker_conclusion!r}"
        )
    for field in _FLAGS:
        if type(getattr(outcome, field)) is not bool:
            raise TrustedGateContractError(f"{field} must be a bool")
    return outcome


def _failure_class(outcome: WorkerE2EOutcome) -> FailureClass:
    artifact = outcome.baseline_artifact_present
    if outcome.worker_conclusion == "success":
        return (
            FailureClass.PASS if artifact else FailureClass.ARTIFACT_CONTRACT_VIOLATION
        )
    lost = outcome.runner_disconnect_detected or not outcome.step_outcome_reached
    if lost and not artifact and outcome.worker_conclusion in _UNREACHED_CONCLUSIONS:
        return FailureClass.INFRA_RUNNER_DISCONNECT
    return FailureClass.TEST_FAILURE


def classify_trusted_e2e_outcome(outcome: WorkerE2EOutcome) -> GateDecision:
    """Classify a Worker E2E outcome and decide whether PyQt may run.

    Preconditions: ``outcome`` is a :class:`WorkerE2EOutcome` with a known
    ``worker_conclusion`` and strictly ``bool`` flags, else
    :class:`TrustedGateContractError`.

    Postconditions: ``should_run_pyqt`` is true only when the candidates exist
    and the class is ``PASS`` or ``TEST_FAILURE`` (PyQt evidence is still
    wanted after a web test failure); ``exit_code`` is 0 only for ``PASS`` and
    2 only for ``INFRA_RUNNER_DISCONNECT``; ``pyqt_skipped_reason`` is ``None``
    exactly when PyQt runs.
    """
    failure_class = _failure_class(_require_outcome(outcome))
    exit_code, reason, message = _POLICY[failure_class]
    should_run = outcome.baseline_artifact_present and failure_class in (
        FailureClass.PASS,
        FailureClass.TEST_FAILURE,
    )
    annotation = (
        None if message is None else f"::error title={failure_class}::{message}"
    )
    return GateDecision(
        failure_class=failure_class,
        should_run_pyqt=should_run,
        exit_code=exit_code,
        pyqt_skipped_reason=None if should_run else reason,
        annotation=annotation,
    )


def format_github_step_summary(decision: GateDecision, *, run_id: str) -> str:
    """Render a Markdown step summary embedding a machine-readable JSON block.

    Preconditions: ``decision`` is a :class:`GateDecision` and ``run_id`` is a
    non-empty string.
    """
    if not isinstance(decision, GateDecision):
        raise TrustedGateContractError("decision must be a GateDecision")
    if not isinstance(run_id, str) or not run_id:
        raise TrustedGateContractError("run_id must be a non-empty string")
    payload = {
        "run_id": run_id,
        "failure_class": str(decision.failure_class),
        "should_run_pyqt": decision.should_run_pyqt,
        "pyqt_skipped_reason": decision.pyqt_skipped_reason,
        "exit_code": decision.exit_code,
    }
    body = json.dumps(payload, indent=2, sort_keys=True)
    return f"### Rate web trusted Worker E2E gate\n\n```json\n{body}\n```\n"


def _append(path: str, text: str) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    """Gate step entry point; a hard disconnect never reaches it (outputs empty)."""
    parser = argparse.ArgumentParser(description="Trusted Rate web PyQt gate")
    parser.add_argument("--worker-status", required=True)
    parser.add_argument("--candidates-outcome", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    parser.add_argument("--step-summary", default=os.environ.get("GITHUB_STEP_SUMMARY"))
    args = parser.parse_args(argv)
    if not args.github_output or not args.step_summary:
        raise TrustedGateContractError("GITHUB_OUTPUT and step summary are required")
    artifact = args.candidates_outcome == "success"
    decision = classify_trusted_e2e_outcome(
        WorkerE2EOutcome(args.worker_status, True, artifact, False)
    )
    run_pyqt = "true" if decision.should_run_pyqt else "false"
    _append(
        args.github_output,
        f"should_run_pyqt={run_pyqt}\nfailure_class={decision.failure_class}\n",
    )
    _append(args.step_summary, format_github_step_summary(decision, run_id=args.run_id))
    if decision.annotation is not None:
        print(decision.annotation)  # noqa: T201 - Actions workflow command
    return decision.exit_code


if __name__ == "__main__":
    raise SystemExit(main())

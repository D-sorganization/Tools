"""Summarize exported CI Standard wheel advisory observations (#6555).

Read one JSON object per line with run and job REST metadata and timestamped
summary lines from that job. No network access or automatic promotion.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

_EVENTS = ("pull_request", "merge_group")
_STEP = "Check shared wheel imports (advisory)"
_SUMMARY = re.compile(
    r"(\S+) wheel_import_advisory scanned=(\d+) warnings=(\d+) "
    r"skipped=(\d+) seconds=\d+\.\d{6}"
)
_P95 = 95
_PERCENT = 100
_Record = dict[str, Any]


def _timestamp(value: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("expected a UTC Actions timestamp")
    return datetime.fromisoformat(value)


def _positive_id(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("expected positive integer identifier")
    return value


def _check_pair(run: _Record, job: _Record) -> float:
    """Validate provenance and measure the quality job's queue wait."""
    if (
        run["repository"]["full_name"] != "D-sorganization/Tools"
        or run["path"] != ".github/workflows/ci-standard.yml"
        or run["event"] not in _EVENTS
        or job["name"] != "quality-gate"
        or _positive_id(job["run_id"]) != _positive_id(run["id"])
        or _positive_id(job["run_attempt"]) != _positive_id(run["run_attempt"])
        or not re.fullmatch("[0-9a-f]{40}", run["head_sha"])
        or job["head_sha"] != run["head_sha"]
    ):
        raise ValueError("unmatched CI Standard run and quality job")
    elapsed = _timestamp(job["started_at"]) - _timestamp(job["created_at"])
    if elapsed.total_seconds() < 0:
        raise ValueError("negative queue duration")
    return elapsed.total_seconds()


def _scan(job: _Record, summaries: list[str]) -> tuple[int, int] | None:
    steps = [step for step in job["steps"] if step["name"] == _STEP]
    if len(steps) != 1 or len(summaries) != 1:
        return None
    step = steps[0]
    match = _SUMMARY.fullmatch(summaries[0])
    if not match or step["conclusion"] != "success" or not job.get("completed_at"):
        return None
    # Actions step metadata has whole seconds while log lines have fractions.
    logged = _timestamp(match[1]).replace(microsecond=0)
    if not (
        _timestamp(job["started_at"])
        <= _timestamp(step["started_at"])
        <= logged
        <= _timestamp(step["completed_at"])
        <= _timestamp(job["completed_at"])
    ):
        return None
    scanned, warnings, skipped = map(int, match.groups()[1:])
    if skipped or (warnings and not scanned):
        return None
    return scanned, warnings


@dataclass
class _Cohort:
    clean: list[int] = field(default_factory=list)
    empty: list[int] = field(default_factory=list)
    flagged: list[int] = field(default_factory=list)
    incomplete: list[int] = field(default_factory=list)
    warnings: int = 0
    waits: list[float] = field(default_factory=list)

    def record(self, run_id: int, scan: tuple[int, int] | None) -> None:
        """Keep all run IDs, even when a scan supplied no usable evidence."""
        if scan is None:
            self.incomplete.append(run_id)
            return
        scanned, warnings = scan
        self.warnings += warnings
        if warnings:
            self.flagged.append(run_id)
        elif scanned:
            self.clean.append(run_id)
        else:
            self.empty.append(run_id)

    def report(self) -> _Record:
        """Compute nearest-rank p95 across all observed job starts."""
        result = asdict(self)
        waits = sorted(result.pop("waits"))
        rank = (len(waits) * _P95 + _PERCENT - 1) // _PERCENT
        result["queue_p95_seconds"] = waits[rank - 1] if waits else None
        return result


def summarize(rows: Iterable[_Record]) -> dict[str, _Record]:
    """Separate PR and merge-group observations without counting retries.

    Raises:
        ValueError: Duplicated or mismatched run and job evidence.
    """
    cohorts = {event: _Cohort() for event in _EVENTS}
    runs: set[int] = set()
    jobs: set[int] = set()
    for row in rows:
        run, job = row["run"], row["job"]
        wait = _check_pair(run, job)
        run_id, job_id = run["id"], _positive_id(job["id"])
        if run_id in runs or job_id in jobs:
            raise ValueError("duplicate workflow run or job")
        runs.add(run_id)
        jobs.add(job_id)
        cohort = cohorts[run["event"]]
        cohort.waits.append(wait)
        cohort.record(run_id, _scan(job, row["summaries"]))
    return {event: cohort.report() for event, cohort in cohorts.items()}


if __name__ == "__main__":
    try:
        json.dump(
            summarize(json.loads(line) for line in sys.stdin), sys.stdout, indent=2
        )
        sys.stdout.write("\n")
    except (ValueError, TypeError, KeyError) as error:
        logging.error("Invalid observation batch (%s)", type(error).__name__)
        sys.exit(1)

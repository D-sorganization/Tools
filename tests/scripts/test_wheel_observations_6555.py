"""Evidence boundaries for the Tools advisory rollout."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest

from scripts.ci import wheel_observations as observations

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_SAMPLE = (
    "2026-12-29T09:24:51.9342829Z wheel_import_advisory "
    "scanned=2 warnings=0 skipped=0 seconds=0.004891"
)


def _record(number: int = 1, event: str = "pull_request") -> dict[str, Any]:
    run = {
        "id": number,
        "repository": {"full_name": "D-sorganization/Tools"},
        "path": ".github/workflows/ci-standard.yml",
        "event": event,
        "run_attempt": 1,
        "head_sha": "a" * 40,
    }
    step = {
        "name": "Check shared wheel imports (advisory)",
        "conclusion": "success",
        "started_at": "2026-12-29T09:24:51Z",
        "completed_at": "2026-12-29T09:24:51Z",
    }
    job = {
        "name": "quality-gate",
        "id": 1000 + number,
        "run_id": number,
        "run_attempt": 1,
        "head_sha": run["head_sha"],
        "created_at": "2026-12-29T09:23:13Z",
        "started_at": "2026-12-29T09:23:16Z",
        "completed_at": "2026-12-29T09:25:59Z",
        "steps": [step],
    }
    return {"run": run, "job": job, "summaries": [_SAMPLE]}


def test_cli_separates_events_and_empty_scans() -> None:
    """Replay both live shapes without retaining runner logs."""
    empty = _record(2, "merge_group")
    empty["summaries"] = [_SAMPLE.replace("scanned=2", "scanned=0")]
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ci.wheel_observations"],
        input="\n".join(map(json.dumps, [_record(), empty])),
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["pull_request"]["clean"] == [1]
    assert report["merge_group"]["empty"] == [2]
    assert report["merge_group"]["clean"] == []
    assert report["merge_group"]["queue_p95_seconds"] == 3


@pytest.mark.parametrize("reason", ["missing", "duplicate", "late", "skips", "failed"])
def test_incomplete_evidence_cannot_count_as_clean(reason: str) -> None:
    """A successful job alone cannot establish a complete advisory scan."""
    row = _record()
    if reason == "failed":
        row["job"]["steps"][0]["conclusion"] = "failure"
    else:
        row["summaries"] = {
            "missing": [],
            "duplicate": [_SAMPLE, _SAMPLE],
            "late": [_SAMPLE.replace("51.", "52.")],
            "skips": [_SAMPLE.replace("skipped=0", "skipped=1")],
        }[reason]
    result = observations.summarize([row])["pull_request"]
    assert result["incomplete"] == [1]
    assert not result["clean"]


@pytest.mark.parametrize(
    ("key", "timestamp"),
    [
        ("started_at", "2026-12-29T09:24:52Z"),
        ("completed_at", "2026-12-29T09:24:50Z"),
        ("completed_at", None),
    ],
)
def test_scan_requires_a_matching_job_window(key: str, timestamp: str | None) -> None:
    """A valid summary cannot certify an unfinished or unrelated job."""
    row = _record()
    row["job"][key] = timestamp
    result = observations.summarize([row])["pull_request"]
    assert result["incomplete"] == [1]
    assert result["clean"] == []


def test_nearest_rank_retains_warnings_and_slow_jobs() -> None:
    """At 20 samples p95 is the second largest wait, including warning runs."""
    rows = [_record(index) for index in range(1, 21)]
    for row in rows[-2:]:
        row["job"]["started_at"] = "2026-12-29T09:25:13Z"
        row["job"]["completed_at"] = None
        row["job"]["steps"] = []
    rows[-1]["job"]["started_at"] = "2026-12-29T09:26:13Z"
    rows[0]["summaries"] = [_SAMPLE.replace("warnings=0", "warnings=3")]
    result = observations.summarize(rows)["pull_request"]
    assert result["queue_p95_seconds"] == 120
    assert result["flagged"] == [1]
    assert result["warnings"] == 3
    assert result["incomplete"] == [19, 20]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("job", "run_id", 2),
        ("job", "id", True),
        ("job", "run_attempt", 2),
        ("job", "head_sha", "b" * 40),
        ("job", "name", "tests"),
        ("job", "started_at", "2026-12-29T09:23:12Z"),
        ("run", "event", "push"),
        ("run", "repository", {"full_name": "other/Tools"}),
        ("run", "path", "other.yml"),
    ],
)
def test_refuse_unrelated_or_invalid_inputs(section: str, key: str, value: Any) -> None:
    """A job must identify the measured run, head, workflow and attempt."""
    row = _record()
    row[section][key] = value
    with pytest.raises(ValueError):
        observations.summarize([row])


def test_retries_do_not_inflate_the_sample() -> None:
    """A repeated run ID invalidates the batch even across attempts."""
    retry = _record()
    retry["run"]["run_attempt"] = retry["job"]["run_attempt"] = 2
    retry["job"]["id"] += 1
    with pytest.raises(ValueError, match="duplicate"):
        observations.summarize([_record(), retry])


def test_duplicate_job_cannot_count_toward_another_event() -> None:
    """Run IDs and job IDs each have to be unique across the whole sample."""
    first = _record()
    other = _record(2, "merge_group")
    other["job"]["id"] = first["job"]["id"]
    with pytest.raises(ValueError, match="duplicate"):
        observations.summarize([first, other])


def test_missing_event_has_no_latency_estimate() -> None:
    """Missing measurements cannot be interpreted as zero wait time."""
    assert (
        observations.summarize([_record()])["merge_group"]["queue_p95_seconds"] is None
    )


def test_malformed_stream_returns_no_partial_evidence() -> None:
    """Malformed later input invalidates the batch without echoing log data."""
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ci.wheel_observations"],
        input=json.dumps(_record()) + "\ninvalid evidence",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert not result.stdout
    assert "invalid evidence" not in result.stderr

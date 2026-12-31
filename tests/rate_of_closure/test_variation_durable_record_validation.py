"""Read failures must distinguish the manifest, archive, array and trial record."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from rate_of_closure.variation import _durable_ensemble_io as durable
from rate_of_closure.variation.ensemble_chunks import SimulationResultChunk
from rate_of_closure.variation.simulation_types import (
    ALL_OUTPUT_NAMES,
    NUMERICAL_FAILURE,
)
from shared.python.contracts import ContractViolationError

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"chunks":', "valid JSON"),
        ('{"header":{"n":1,"n":2}}', "duplicate durable manifest field"),
        ('{"elapsed_s":NaN}', "numbers must be finite"),
    ],
)
def test_manifest_read_reports_invalid_json_before_schema_checks(
    tmp_path: Path, text: str, message: str
) -> None:
    """Reject malformed JSON even inside the nested scientific header."""
    path = tmp_path / durable.MANIFEST_NAME
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ContractViolationError, match=message):
        durable.read_manifest(path)


def _read_v2(path: Path) -> SimulationResultChunk:
    """Bind the file's actual bytes so each test exercises the intended layer."""
    record = durable.chunk_record(
        {
            "file": path.name,
            "start_index": 0,
            "stop_index": 1,
            "failed_count": 1,
            "sha256": durable.file_sha256(path),
        },
        expected_start=0,
        trial_count=1,
        schema_version=2,
    )
    return durable.read_chunk(path.parent, record, schema_version=2)


@pytest.fixture
def failed_trial(tmp_path: Path) -> Path:
    """A single legacy numerical failure with every output unavailable."""
    path = tmp_path / "chunk-00000000-00000001.npz"
    np.savez(
        path,
        sampled_inputs=np.array([[0.25]]),
        positions_m=np.full((1, 1, 1, 3), np.nan),
        sample_valid=np.array([[False]]),
        impact_sample_indices=np.array([-1]),
        trial_indices=np.array([0]),
        statuses=np.array([NUMERICAL_FAILURE.value]),
        output_values=np.full((1, len(ALL_OUTPUT_NAMES)), np.nan),
        failure_types=np.array(["ArithmeticError"]),
        failure_messages=np.array(["synthetic failure"]),
    )
    return path


def test_unavailable_trial_preserves_failure_but_rejects_unknown_status(
    failed_trial: Path,
) -> None:
    """Only a declared failure can represent this all-null row."""
    (outcome,) = _read_v2(failed_trial).outcomes
    assert outcome.status is NUMERICAL_FAILURE
    assert outcome.failure_message == "synthetic failure"
    assert outcome.value("carry_m") is None

    with np.load(failed_trial, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["statuses"] = np.array(["unrecognized"])
    np.savez(failed_trial, **arrays)
    with pytest.raises(ContractViolationError, match="chunk trial status is invalid"):
        _read_v2(failed_trial)


def test_incomplete_chunk_reports_archive_or_array_error(failed_trial: Path) -> None:
    """An incomplete numerical array differs from an incomplete container."""
    with ZipFile(failed_trial) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["trial_indices.npy"] = members["trial_indices.npy"][:-1]
    with ZipFile(failed_trial, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(ContractViolationError, match="chunk arrays are invalid"):
        _read_v2(failed_trial)

    failed_trial.write_bytes(b"incomplete")
    with pytest.raises(ContractViolationError, match="not a valid NPZ archive"):
        _read_v2(failed_trial)

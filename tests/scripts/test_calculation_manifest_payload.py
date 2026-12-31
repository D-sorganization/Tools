"""Exercise calculation-manifest assembly without running any calculations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call

import pytest

from scripts import generate_tools_calculations as generator
from scripts.tools_calculation_freshness_contract import CalculationFreshnessError

_FIXTURE = Path("manuals/tools/fixtures/dplane-calculation-fixtures.json")
_FIGURE = Path("manuals/tools/figures/render-pipeline.png")
_INPUTS = {"travel_vector": [1, 0, 0], "face_normal": [0, 1, 0]}
_FRAME = "synthetic-frame"


def _write_cases(root: Path) -> None:
    base = {**_INPUTS, "description": "Synthetic example"}
    failure = {**base, "expected_error": {"message": "no frame"}}
    cases = {
        "frame_id": _FRAME,
        "nominal_cases": [{**base, "id": "a", "expected": {"status": "ready"}}],
        "boundary_cases": [
            {**base, "id": "b", "travel_vector": [0, 0, 0], "expected": {"angle": None}}
        ],
        "failure_cases": [
            {**failure, "id": "c", "target": [0, 0, 1], "up": [0, 0, 1]},
            {**failure, "id": "d"},
        ],
    }
    path = root / _FIXTURE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(cases), encoding="utf-8")


@pytest.fixture
def result_stub(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Use distinct records so expected values cannot stand in for observed ones."""
    stub = Mock(side_effect=[{"y": 2, "x": 1}, {"status": "zero"}])
    monkeypatch.setattr(generator, "execute_dplane_calculation", stub)
    return stub


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("has_figure", [False, True])
def test_fixture_examples_and_link_targets(
    tmp_path: Path, result_stub: Mock, monkeypatch: pytest.MonkeyPatch, has_figure: bool
) -> None:
    """Preserve fixtures, associate the correct digests and order the dependencies."""
    _write_cases(tmp_path)
    if has_figure:
        (tmp_path / _FIGURE).parent.mkdir(parents=True)
        (tmp_path / _FIGURE).write_bytes(b"synthetic")

    def digest_for_link(path: Path) -> str:
        return _digest(path.relative_to(tmp_path).as_posix())

    monkeypatch.setattr(generator, "sha256_file_lf", digest_for_link)
    manifest = generator.build_freshness_manifest(tmp_path)
    entries = manifest["calculations"]
    assert isinstance(entries, list) and len(entries) == 1
    entry = entries[0]
    assert result_stub.call_args_list == [
        call(_INPUTS, _FRAME),
        call({**_INPUTS, "travel_vector": [0, 0, 0]}, _FRAME),
    ]
    _check_examples(entry["executable_examples"])
    figure = entry["documented_figures"][0]
    assert figure["sha256"] == (_digest(_FIGURE.as_posix()) if has_figure else "0" * 64)
    dependencies = entry["transitive_dependencies"]
    assert dependencies == sorted(set(dependencies))
    for section in ("source_links", "schema_links", "test_links"):
        assert entry[section]
        for link in entry[section]:
            relative = link["path"].partition("::")[0]
            assert relative in dependencies
            assert link["sha256_lf"] == _digest(relative)
    assert not (tmp_path / generator.FRESHNESS_PATH).exists()


def _check_examples(examples: list[dict[str, Any]]) -> None:
    for example in examples:
        assert example["fixture_path"] == _FIXTURE.as_posix()
        assert example["fixture_case_id"] == example["example_id"]
    assert [(e["example_id"], e["category"]) for e in examples] == [
        ("a", "nominal"),
        ("b", "boundary"),
        ("c", "failure"),
        ("d", "failure"),
    ]
    assert [e["expected_outcome"] for e in examples] == [
        {"status": "ready"},
        {"angle": None},
        {"message": "no frame"},
        {"message": "no frame"},
    ]
    assert [e["execution_digest"] for e in examples] == [
        _digest('{"x":1,"y":2}'),
        _digest('{"status":"zero"}'),
        _digest('{"message":"no frame"}'),
        _digest('{"message":"no frame"}'),
    ]
    assert examples[2]["inputs"] == {**_INPUTS, "target": [0, 0, 1], "up": [0, 0, 1]}
    assert examples[3]["inputs"] == _INPUTS


def test_missing_or_malformed_fixture_stops_before_calculations(
    tmp_path: Path, result_stub: Mock
) -> None:
    """Distinguish a missing file, invalid JSON and a missing case list."""
    path = tmp_path / _FIXTURE
    with pytest.raises(FileNotFoundError):
        generator.build_freshness_manifest(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        generator.build_freshness_manifest(tmp_path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(KeyError, match="nominal_cases"):
        generator.build_freshness_manifest(tmp_path)
    result_stub.assert_not_called()


def test_missing_local_link_identifies_the_file(
    tmp_path: Path, result_stub: Mock
) -> None:
    """Keep the failing relative path and the underlying local read error."""
    _write_cases(tmp_path)
    with pytest.raises(
        CalculationFreshnessError, match=r"impact_kinematics\.py"
    ) as err:
        generator.build_freshness_manifest(tmp_path)
    assert isinstance(err.value.__cause__, FileNotFoundError)
    assert result_stub.call_count == 2

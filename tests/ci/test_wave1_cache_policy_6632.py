"""Wave 1 cache policy contract for Tools#6632 (spec section 3).

The verifier recomputes violations from the parsed workflow document on
every call, so a forged/mutated document cannot smuggle a save past it.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.cache_policy import (
    MAIN_REF,
    CachePolicyError,
    find_cache_save_violations,
    load_workflow_document,
    save_allowed,
    validate_threshold_gib,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
TARGETS = ("ci-standard.yml", "maturin-ai-backend.yml")


def _load(name: str) -> dict[str, Any]:
    doc = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


@pytest.mark.parametrize("wf_name", TARGETS)
def test_no_pr_or_merge_group_job_saves_caches(wf_name: str) -> None:
    assert find_cache_save_violations(_load(wf_name), wf_name) == []


def test_tests_shard_remains_uncached() -> None:
    doc = _load("ci-standard.yml")
    shard_job = doc["jobs"]["tests"]
    for step in shard_job["steps"]:
        if "setup-python" in str(step.get("uses", "")):
            assert not (step.get("with") or {}).get("cache")


def test_verifier_recomputes_verdict_for_forged_save_step() -> None:
    forged = copy.deepcopy(_load("ci-standard.yml"))
    forged["jobs"]["quality-gate"]["steps"].append(
        {
            "name": "forged",
            "uses": "actions/cache/save@v6",
            "with": {"path": "x", "key": "k"},
        }
    )
    violations = find_cache_save_violations(forged, "ci-standard.yml")
    assert any("cache/save" in v for v in violations)


def test_verifier_rejects_forged_rust_cache_and_combined_cache() -> None:
    forged = copy.deepcopy(_load("ci-standard.yml"))
    steps = forged["jobs"]["rust-quality-gate"]["steps"]
    for step in steps:
        if "rust-cache" in str(step.get("uses", "")):
            step["with"]["save-if"] = "true"
    steps.append({"uses": "actions/cache@v6", "with": {"path": "x", "key": "k"}})
    violations = find_cache_save_violations(forged, "ci-standard.yml")
    assert any("rust-cache" in v for v in violations)
    assert any("actions/cache" in v for v in violations)


@pytest.mark.parametrize(
    "bad_ref", [None, "", "refs/heads/feat/x", "refs/pull/6632/merge"]
)
def test_non_main_or_missing_ref_denies_save(bad_ref: object) -> None:
    assert save_allowed(bad_ref, "push") is False


def test_save_allowed_only_for_main_push_like_events() -> None:
    assert save_allowed(MAIN_REF, "push") is True
    assert save_allowed(MAIN_REF, "workflow_dispatch") is True
    assert save_allowed(MAIN_REF, "pull_request") is False
    assert save_allowed(MAIN_REF, "merge_group") is False


@pytest.mark.parametrize("bad_ref", [True, 1, ["refs/heads/main"]])
def test_save_allowed_rejects_wrong_type_ref(bad_ref: object) -> None:
    with pytest.raises(CachePolicyError):
        save_allowed(bad_ref, "push")


@pytest.mark.parametrize(
    "bad_val",
    [True, False, "8.5", None, math.nan, math.inf, -math.inf, 10**400, 0, -1.0],
)
def test_threshold_validator_rejects_bool_non_finite_and_out_of_range(
    bad_val: object,
) -> None:
    with pytest.raises(CachePolicyError):
        validate_threshold_gib(bad_val)


def test_threshold_validator_accepts_in_range_number() -> None:
    assert validate_threshold_gib(8.5) == pytest.approx(8.5)


def test_loader_rejects_deep_yaml(tmp_path: Path) -> None:
    deep = "a:\n" + "".join(" " * i + "b:\n" for i in range(2, 80, 2))
    path = tmp_path / "deep.yml"
    path.write_text(deep, encoding="utf-8")
    with pytest.raises(CachePolicyError) as excinfo:
        load_workflow_document(path)
    assert excinfo.value.code == "YAML_CYCLE_OR_DEPTH"


def test_loader_rejects_cyclic_yaml(tmp_path: Path) -> None:
    path = tmp_path / "cyclic.yml"
    path.write_text("x: &a [*a]\n", encoding="utf-8")
    with pytest.raises(CachePolicyError) as excinfo:
        load_workflow_document(path)
    assert excinfo.value.code == "YAML_CYCLE_OR_DEPTH"


def test_loader_rejects_oversized_file(tmp_path: Path) -> None:
    path = tmp_path / "big.yml"
    path.write_text("x: 1\n" * 10, encoding="utf-8")
    with pytest.raises(CachePolicyError):
        load_workflow_document(path, max_bytes=8)

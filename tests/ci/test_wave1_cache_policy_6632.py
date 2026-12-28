"""Wave 1 cache policy contract for Tools#6632 (spec section 3).

The verifier recomputes violations from the parsed workflow document on
every call, so a forged/mutated document cannot smuggle a save past it.
"""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

# Fail-closed verifier (spec section 2); explicit raises, no bare assert.
MAIN_REF = "refs/heads/main"
DENIED_SAVE_EVENTS = frozenset({"pull_request", "merge_group"})
MAX_YAML_DEPTH = 32
DEFAULT_MAX_BYTES = 2_000_000
MAX_THRESHOLD_GIB = 1e12
_COMBINED_CACHE_RE = re.compile(r"^actions/cache@[^/]+$")


class CachePolicyError(ValueError):
    """Deterministic, sanitized policy failure with a stable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message[:200]}")


def validate_threshold_gib(value: object) -> float:
    """Return ``value`` as a finite GiB threshold in ``(0, 1e12)``."""
    if isinstance(value, bool):
        raise CachePolicyError("BOOL_AS_INT", "boolean is not a numeric threshold")
    if not isinstance(value, (int, float)):
        raise CachePolicyError(
            "WRONG_TYPE", f"expected int/float, got {type(value).__name__}"
        )
    try:
        numeric = float(value)
    except OverflowError:
        raise CachePolicyError(
            "NON_FINITE_OR_BOUNDS_ERROR", "threshold overflows float"
        ) from None
    if not math.isfinite(numeric) or not 0.0 < numeric < MAX_THRESHOLD_GIB:
        raise CachePolicyError(
            "NON_FINITE_OR_BOUNDS_ERROR", "threshold must be finite and in (0, 1e12)"
        )
    return numeric


def save_allowed(ref: object, event_name: object = None) -> bool:
    """Fail-closed main-only save decision; PR/merge_group always deny."""
    if ref is not None and not isinstance(ref, str):
        raise CachePolicyError(
            "WRONG_TYPE", f"ref must be str or None, got {type(ref).__name__}"
        )
    if event_name is not None and not isinstance(event_name, str):
        raise CachePolicyError(
            "WRONG_TYPE",
            f"event_name must be str or None, got {type(event_name).__name__}",
        )
    if not ref or ref != MAIN_REF:
        return False
    return event_name not in DENIED_SAVE_EVENTS


def _check_depth_and_cycles(node: Any, max_depth: int) -> None:
    # Iterative enter/exit walk over ancestors only, so shared (non-cyclic)
    # anchors referenced by siblings stay legal while cycles fail closed.
    stack: list[tuple[Any, int, bool]] = [(node, 0, False)]
    ancestors: set[int] = set()
    while stack:
        current, depth, exiting = stack.pop()
        if exiting:
            ancestors.discard(id(current))
            continue
        if depth > max_depth:
            raise CachePolicyError("YAML_CYCLE_OR_DEPTH", f"depth exceeds {max_depth}")
        if isinstance(current, (dict, list)):
            if id(current) in ancestors:
                raise CachePolicyError("YAML_CYCLE_OR_DEPTH", "cyclic YAML structure")
            ancestors.add(id(current))
            stack.append((current, depth, True))
            children = current.values() if isinstance(current, dict) else current
            for child in children:
                stack.append((child, depth + 1, False))


def load_workflow_document(
    path: Path, *, max_bytes: int = DEFAULT_MAX_BYTES, max_depth: int = MAX_YAML_DEPTH
) -> dict[str, Any]:
    """Load a workflow YAML under byte/depth/cycle caps."""
    raw = path.read_bytes()
    if len(raw) > max_bytes:
        raise CachePolicyError(
            "YAML_TOO_LARGE", f"{path.name} exceeds {max_bytes} bytes"
        )
    try:
        doc = yaml.safe_load(raw.decode("utf-8"))
    except RecursionError:
        raise CachePolicyError("YAML_CYCLE_OR_DEPTH", "YAML recursion limit") from None
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise CachePolicyError(
            "YAML_CYCLE_OR_DEPTH", f"unparsable YAML: {exc}"
        ) from None
    _check_depth_and_cycles(doc, max_depth)
    if not isinstance(doc, dict):
        raise CachePolicyError(
            "INVALID_WORKFLOW", "workflow document must be a mapping"
        )
    return doc


def _main_only_guard(text: str) -> bool:
    return MAIN_REF in text and "merge_group" in text and "pull_request" in text


def _step_violations(
    workflow_name: str, job_id: str, step: dict[str, Any]
) -> list[str]:
    prefix = f"{workflow_name}:{job_id}:{step.get('name', step.get('uses', ''))}"
    uses = str(step.get("uses", ""))
    raw_with: Any = step.get("with")
    with_block: dict[str, Any] = raw_with if isinstance(raw_with, dict) else {}
    violations: list[str] = []
    if "actions/cache/save" in uses:
        if not _main_only_guard(str(step.get("if", ""))):
            violations.append(f"{prefix}: cache/save missing main-only guard")
    elif _COMBINED_CACHE_RE.match(uses):
        violations.append(
            f"{prefix}: combined actions/cache saves implicitly; split restore/save"
        )
    if "Swatinem/rust-cache" in uses:
        if not _main_only_guard(str(with_block.get("save-if", ""))):
            violations.append(f"{prefix}: rust-cache save-if missing main-only guard")
        if with_block.get("cache-on-failure") in (True, "true"):
            violations.append(f"{prefix}: rust-cache cache-on-failure must be false")
    if "setup-python" in uses:
        cache_value = with_block.get("cache")
        if cache_value:
            if job_id == "tests":
                violations.append(f"{prefix}: tests-shard must not cache pip")
            elif not (isinstance(cache_value, str) and MAIN_REF in cache_value):
                violations.append(
                    f"{prefix}: setup-python pip cache must be main-gated"
                )
    return violations


def find_cache_save_violations(
    doc: dict[str, Any], workflow_name: str = ""
) -> list[str]:
    """Recompute save violations from a parsed workflow document."""
    if not isinstance(doc, dict):
        raise CachePolicyError("WRONG_TYPE", "workflow document must be a mapping")
    violations: list[str] = []
    raw_jobs: Any = doc.get("jobs")
    jobs: dict[str, Any] = raw_jobs if isinstance(raw_jobs, dict) else {}
    for job_id, job in jobs.items():
        if not isinstance(job, dict):
            continue
        for step in job.get("steps") or []:
            if isinstance(step, dict):
                violations.extend(_step_violations(workflow_name, str(job_id), step))
    return violations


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

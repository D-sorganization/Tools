"""Fail-closed cache-save policy for GitHub Actions workflows (Tools#6632).

Restores may run on every event; saves are restricted to ``main`` push-like
events. All guards raise :class:`CachePolicyError` explicitly (no bare
``assert``) so behaviour is identical under ``python -O``.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import yaml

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
    """Return ``value`` as a finite GiB threshold in ``(0, 1e12)``.

    Raises:
        CachePolicyError: ``BOOL_AS_INT`` for booleans, ``WRONG_TYPE`` for
            non-numbers, ``NON_FINITE_OR_BOUNDS_ERROR`` otherwise.
    """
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
    """Fail-closed main-only save decision.

    Missing/null/empty refs deny. ``pull_request``/``merge_group`` deny even
    on ``main`` (a ``merge_group`` ref can read as the base branch).
    """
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
    # Iterative enter/exit walk: ancestors only, so shared (non-cyclic)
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

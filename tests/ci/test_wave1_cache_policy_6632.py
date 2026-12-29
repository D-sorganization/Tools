"""Wave 1 cache policy contract for Tools#6632 (spec section 3).

The verifier recomputes violations from the parsed workflow document on
every call, so a forged/mutated document cannot smuggle a save past it.
"""

from __future__ import annotations

import copy
import math
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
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
_COMPARISON_RE = re.compile(
    r"^(github\.(?:ref|event_name)|'[^']*')\s*(==|!=)\s*"
    r"(github\.(?:ref|event_name)|'[^']*')$"
)
_REQUIRED_GUARD_CLAUSES = frozenset(
    {
        ("github.ref", "==", f"'{MAIN_REF}'"),
        ("github.event_name", "!=", "'pull_request'"),
        ("github.event_name", "!=", "'merge_group'"),
    }
)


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


def _unwrap_expr(text: str) -> str | None:
    expr = text.strip()
    if not expr:
        return None
    if expr.startswith("${{"):
        if not expr.endswith("}}"):
            return None
        expr = expr[3:-2].strip()
    if not expr or "${{" in expr or "}}" in expr:
        return None
    return expr


def _scan_expr(expr: str, operator: str | None = None) -> tuple[bool, list[int]] | None:
    """Validate quote/paren balance and collect top-level ``operator`` indices."""
    depth, in_quote, encloses, positions, idx = 0, False, True, [], 0
    while idx < len(expr):
        ch = expr[idx]
        if ch == "'":
            if in_quote and idx + 1 < len(expr) and expr[idx + 1] == "'":
                idx += 2
                continue
            in_quote = not in_quote
        elif not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return None
                if depth == 0 and idx < len(expr) - 1:
                    encloses = False
            elif operator and depth == 0 and expr.startswith(operator, idx):
                positions.append(idx)
                idx += len(operator)
                continue
        idx += 1
    if in_quote or depth != 0:
        return None
    return (encloses, positions)


def _strip_outer_parens(expr: str) -> str | None:
    expr = expr.strip()
    while expr.startswith("(") and expr.endswith(")"):
        scanned = _scan_expr(expr)
        if scanned is None:
            return None
        if not scanned[0]:
            break
        expr = expr[1:-1].strip()
    return expr or None


def _split_top_level(expr: str, operator: str) -> list[str] | None:
    scanned = _scan_expr(expr, operator)
    if scanned is None:
        return None
    parts: list[str] = []
    start = 0
    for pos in scanned[1]:
        segment = expr[start:pos].strip()
        if not segment:
            return None
        parts.append(segment)
        start = pos + len(operator)
    tail = expr[start:].strip()
    return [*parts, tail] if tail else None


def _flatten_conjuncts(expr: str) -> list[str] | None:
    inner = _strip_outer_parens(expr)
    if inner is None:
        return None
    or_parts = _split_top_level(inner, "||")
    if or_parts is None or len(or_parts) > 1:
        return None
    and_parts = _split_top_level(inner, "&&")
    if and_parts is None:
        return None
    conjuncts: list[str] = []
    for part in and_parts:
        unwrapped = _strip_outer_parens(part)
        if unwrapped is None:
            return None
        sub_or = _split_top_level(unwrapped, "||")
        if sub_or is None:
            return None
        if len(sub_or) == 1:
            sub_and = _split_top_level(unwrapped, "&&")
            if sub_and is None:
                return None
            if len(sub_and) > 1:
                nested = _flatten_conjuncts(unwrapped)
                if nested is None:
                    return None
                conjuncts.extend(nested)
                continue
        conjuncts.append(unwrapped)
    return conjuncts


def _parse_comparison(clause: str) -> tuple[str, str, str] | None:
    match = _COMPARISON_RE.match(clause.strip())
    if not match:
        return None
    lhs, op, rhs = match.groups()
    if lhs.startswith("'") and not rhs.startswith("'"):
        lhs, rhs = rhs, lhs
    return (lhs, op, rhs)


def _main_only_guard(text: object) -> bool:
    if not isinstance(text, str):
        return False
    expr = _unwrap_expr(text)
    if expr is None:
        return False
    conjuncts = _flatten_conjuncts(expr)
    if conjuncts is None:
        return False
    comparisons = {
        parsed for clause in conjuncts if (parsed := _parse_comparison(clause))
    }
    return _REQUIRED_GUARD_CLAUSES.issubset(comparisons)


def _main_gated_pip_cache_expr(value: object) -> bool:
    if not isinstance(value, str):
        return False
    expr = _unwrap_expr(value)
    if expr is None:
        return False
    branches = _split_top_level(expr, "||")
    if branches is None or len(branches) != 2 or branches[1] != "''":
        return False
    conjuncts = _flatten_conjuncts(branches[0])
    if conjuncts is None or "'pip'" not in conjuncts:
        return False
    guard_parts = [part for part in conjuncts if part != "'pip'"]
    return bool(guard_parts) and _main_only_guard(" && ".join(guard_parts))


def _is_shard_job(job_id: str, job: dict[str, Any] | None = None) -> bool:
    normalized = job_id.strip().lower()
    if normalized in {"tests", "tests-shard"} or normalized.startswith(
        ("tests-shard-", "tests-shard_")
    ):
        return True
    if not isinstance(job, dict):
        return False
    if "tests-shard" in str(job.get("name", "")).lower():
        return True
    strategy = job.get("strategy")
    matrix = strategy.get("matrix") if isinstance(strategy, dict) else None
    return isinstance(matrix, dict) and "shard" in matrix


def _is_truthy_cache_value(value: object) -> bool:
    return bool(value.strip()) if isinstance(value, str) else bool(value)


def _step_violations(
    workflow_name: str,
    job_id: str,
    step: dict[str, Any],
    job: dict[str, Any] | None = None,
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
        if _is_truthy_cache_value(cache_value):
            if _is_shard_job(job_id, job):
                violations.append(f"{prefix}: tests-shard must not cache pip")
            elif not _main_gated_pip_cache_expr(cache_value):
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
                violations.extend(
                    _step_violations(workflow_name, str(job_id), step, job=job)
                )
    return violations


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
TARGETS = ("ci-standard.yml", "maturin-ai-backend.yml")


def _load(name: str) -> dict[str, Any]:
    return load_workflow_document(WORKFLOWS / name)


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


_MAIN_EQ = "github.ref == 'refs/heads/main'"
_NO_PR = "github.event_name != 'pull_request'"
_NO_MG = "github.event_name != 'merge_group'"
_VALID_GUARD = f"{_MAIN_EQ} && {_NO_PR} && {_NO_MG}"


@pytest.mark.parametrize(
    "bad_guard",
    [
        f"{_MAIN_EQ} || github.event_name == 'pull_request'",
        f"${{{{ {_MAIN_EQ} || {_NO_PR} && {_NO_MG} }}}}",
        f"${{{{ {_VALID_GUARD} || true }}}}",
        f"${{{{ ({_MAIN_EQ} || github.event_name == 'pull_request')"
        f" && {_NO_PR} && {_NO_MG} }}}}",
        f"${{{{ github.ref != 'refs/heads/main' && {_NO_PR} && {_NO_MG} }}}}",
        f"${{{{ {_MAIN_EQ} && github.event_name == 'pull_request' && {_NO_MG} }}}}",
        f"${{{{ !({_MAIN_EQ}) && {_NO_PR} && {_NO_MG} }}}}",
        f"${{{{ ({_VALID_GUARD} }}}}",
    ],
)
def test_main_only_guard_rejects_disjunction_and_negated_bypasses(
    bad_guard: str,
) -> None:
    assert _main_only_guard(bad_guard) is False
    forged_doc = {
        "jobs": {
            "build": {
                "steps": [
                    {
                        "name": "save",
                        "if": bad_guard,
                        "uses": "actions/cache/save@v6",
                        "with": {"path": "x", "key": "k"},
                    }
                ]
            }
        }
    }
    assert any("cache/save" in v for v in find_cache_save_violations(forged_doc, "x"))


@pytest.mark.parametrize(
    "good_guard",
    [
        f"${{{{ {_VALID_GUARD} }}}}",
        "${{ (github.event_name == 'push' || github.event_name == 'workflow_dispatch')"
        f" && {_VALID_GUARD} }}}}",
    ],
)
def test_main_only_guard_accepts_strict_conjunction_and_safe_parens(
    good_guard: str,
) -> None:
    assert _main_only_guard(good_guard) is True


@pytest.mark.parametrize(
    ("job_id", "job_meta", "cache_val"),
    [
        ("tests-shard", {}, "pip"),
        ("tests-shard-unit", {}, "pip"),
        ("tests-shard", {}, f"${{{{ {_VALID_GUARD} && 'pip' || '' }}}}"),
        (
            "matrix-runner",
            {"strategy": {"matrix": {"shard": ["unit", "rest"]}}},
            "pip",
        ),
        ("custom", {"name": "tests-shard (${{ matrix.python-version }})"}, "pip"),
    ],
)
def test_step_violations_rejects_pip_cache_in_all_shard_job_shapes(
    job_id: str, job_meta: dict[str, Any], cache_val: str
) -> None:
    forged_doc = {
        "jobs": {
            job_id: {
                **job_meta,
                "steps": [
                    {
                        "name": "setup",
                        "uses": "actions/setup-python@v6",
                        "with": {"python-version": "3.12", "cache": cache_val},
                    }
                ],
            }
        }
    }
    violations = find_cache_save_violations(forged_doc, "ci-standard.yml")
    assert any("tests-shard must not cache pip" in v for v in violations)


@pytest.mark.parametrize(
    ("raw_yaml", "expected_code"),
    [
        ("x: &a [*a]\n", "YAML_CYCLE_OR_DEPTH"),
        ("x: &a\n  self: *a\n", "YAML_CYCLE_OR_DEPTH"),
        ("jobs: [unclosed\n", "YAML_CYCLE_OR_DEPTH"),
        ("- not-a-mapping\n", "INVALID_WORKFLOW"),
    ],
)
def test_load_routes_through_load_workflow_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_yaml: str,
    expected_code: str,
) -> None:
    (tmp_path / "bad.yml").write_text(raw_yaml, encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "WORKFLOWS", tmp_path)
    with pytest.raises(CachePolicyError) as excinfo:
        _load("bad.yml")
    assert excinfo.value.code == expected_code


def _hash_files_patterns(key: str) -> list[str]:
    """Return quoted file patterns passed to ``hashFiles(...)`` in ``key``."""
    match = re.search(r"hashFiles\(([^)]*)\)", key)
    if match is None:
        return []
    return [
        part.strip().strip("'\"") for part in match.group(1).split(",") if part.strip()
    ]


def _tracked_files(pattern: str) -> list[str]:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not available")
    listing = subprocess.run(
        [git, "ls-files", "--", f":(glob){pattern}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return [line for line in listing.stdout.splitlines() if line]


def _maturin_cargo_key_violations(
    doc: dict[str, Any],
    *,
    is_tracked: Callable[[str], Sequence[str]] | None = None,
) -> list[str]:
    """Recompute restore/save Cargo key parity and tracked-input violations."""
    steps = doc["jobs"]["build-wheels"]["steps"]
    restore = next(
        s for s in steps if "actions/cache/restore" in str(s.get("uses", ""))
    )
    save = next(s for s in steps if "actions/cache/save" in str(s.get("uses", "")))
    restore_key = str((restore.get("with") or {}).get("key", ""))
    save_key = str((save.get("with") or {}).get("key", ""))
    violations: list[str] = []
    if not restore_key or restore_key != save_key:
        violations.append("maturin Cargo restore/save keys must be identical")
    tracker = _tracked_files if is_tracked is None else is_tracked
    for label, key in (("restore", restore_key), ("save", save_key)):
        patterns = _hash_files_patterns(key)
        if not patterns:
            violations.append(f"maturin Cargo {label} key must use hashFiles(...)")
        for pattern in patterns:
            if pattern == "Cargo.lock" or not tracker(pattern):
                violations.append(
                    f"maturin Cargo {label} key must not hash untracked input: "
                    f"{pattern}"
                )
    return violations


def test_maturin_cargo_restore_and_save_keys_match_and_hash_tracked_files() -> None:
    doc = _load("maturin-ai-backend.yml")
    assert _maturin_cargo_key_violations(doc) == []

    forged_untracked = copy.deepcopy(doc)
    for step in forged_untracked["jobs"]["build-wheels"]["steps"]:
        if "actions/cache/" in str(step.get("uses", "")):
            step["with"]["key"] = (
                "maturin-k-${{ hashFiles('Cargo.toml', 'Cargo.lock') }}"
            )
    assert any(
        "Cargo.lock" in v for v in _maturin_cargo_key_violations(forged_untracked)
    )

    forged_mismatch = copy.deepcopy(doc)
    for step in forged_mismatch["jobs"]["build-wheels"]["steps"]:
        if "actions/cache/save" in str(step.get("uses", "")):
            step["with"]["key"] = "maturin-different-${{ hashFiles('Cargo.toml') }}"
    assert any("identical" in v for v in _maturin_cargo_key_violations(forged_mismatch))


@pytest.mark.parametrize(
    "forged_cache",
    [
        f"${{{{ {_MAIN_EQ} || github.event_name == 'pull_request' && 'pip' || '' }}}}",
        f"${{{{ {_VALID_GUARD} && 'pip' || 'pip' }}}}",
    ],
)
def test_quality_gate_setup_python_disables_pip_cache_on_pr_and_merge_group(
    forged_cache: str,
) -> None:
    raw_text = (WORKFLOWS / "ci-standard.yml").read_text(encoding="utf-8")
    assert "no restore-only mode" in raw_text
    doc = _load("ci-standard.yml")
    setup_step = next(
        s
        for s in doc["jobs"]["quality-gate"]["steps"]
        if "setup-python" in str(s.get("uses", ""))
    )
    cache_expr = str(setup_step["with"]["cache"])
    assert cache_expr.rstrip(" }").endswith("|| ''")

    forged = copy.deepcopy(doc)
    for step in forged["jobs"]["quality-gate"]["steps"]:
        if "setup-python" in str(step.get("uses", "")):
            step["with"]["cache"] = forged_cache
    assert any(
        "setup-python pip cache" in v
        for v in find_cache_save_violations(forged, "ci-standard.yml")
    )

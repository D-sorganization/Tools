"""Contract: probe tests must outlive the child processes they launch.

``pyproject.toml`` runs pytest with ``timeout_method = "thread"``. When a
per-test timeout fires under that method pytest-timeout calls ``os._exit`` on
the xdist worker, which surfaces as ``worker 'gwN' crashed ... node down`` and
aborts the whole shard (see PR #6297's merge-queue eviction). A probe test
whose child process may legitimately run longer than the pytest deadline
therefore turns a slow-but-correct run into a worker crash. Every test that
delegates to a bounded child must declare a pytest deadline strictly greater
than that child's own timeout, so the child fails first and the worker lives.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPOSITORY = Path(__file__).resolve().parents[2]
PROBE_MODULES = tuple(sorted(Path(__file__).parent.glob("test_pyqt_*.py")))


def _ini_timeout() -> float:
    with (REPOSITORY / "pyproject.toml").open("rb") as handle:
        options = tomllib.load(handle)["tool"]["pytest"]["ini_options"]
    return float(options["timeout"])


def _timeout_marker_value(decorators: list[ast.expr]) -> float | None:
    values: list[float] = []
    for decorator in decorators:
        if not isinstance(decorator, ast.Call):
            continue
        target = decorator.func
        if not isinstance(target, ast.Attribute) or target.attr != "timeout":
            continue
        values.extend(
            float(argument.value)
            for argument in decorator.args
            if isinstance(argument, ast.Constant)
            and isinstance(argument.value, int | float)
        )
    return max(values) if values else None


def _module_tree_timeout(tree: ast.Module) -> float | None:
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in node.targets
        ):
            continue
        if isinstance(node.value, ast.List):
            return _timeout_marker_value([element for element in node.value.elts])
    return None


def _child_timeout_bound(node: ast.AST) -> float | None:
    bounds: list[float] = []
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        target = call.func
        if not isinstance(target, ast.Attribute) or target.attr != "run":
            continue
        for keyword in call.keywords:
            if (
                keyword.arg == "timeout"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, int | float)
            ):
                bounds.append(float(keyword.value.value))
    return max(bounds) if bounds else None


def test_probe_tests_declare_a_deadline_above_their_child_process() -> None:
    ini_timeout = _ini_timeout()
    violations: list[str] = []
    for path in PROBE_MODULES:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        child_bound = _child_timeout_bound(tree)
        if child_bound is None:
            continue
        module_timeout = _module_tree_timeout(tree)
        default_timeout = max(ini_timeout, module_timeout or ini_timeout)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not node.name.startswith("test_"):
                continue
            marker_timeout = _timeout_marker_value(node.decorator_list)
            effective = max(default_timeout, marker_timeout or default_timeout)
            if effective <= child_bound:
                violations.append(
                    f"{path.name}::{node.name} declares {effective:g}s but may run a "
                    f"{child_bound:g}s child process"
                )
    assert not violations, (
        "pytest-timeout's thread method kills the xdist worker when a test "
        "outlives its deadline; these tests must declare a timeout marker "
        "strictly above their child process timeout:\n  " + "\n  ".join(violations)
    )

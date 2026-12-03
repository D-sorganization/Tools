"""Benchmark CI must run the native kernels it reports on (#6206).

Benchmark CI hardening, the prerequisite gate for new Rust kernels: both
benchmark workflows build and install ``tools_core``, run the benchmarks with
``TOOLS_CORE_REQUIRED=1`` so a missing wheel fails instead of skipping, and do
not mask correctness or native-execution failures with ``continue-on-error``
or ``|| true``. Timing thresholds are deliberately not gated here: they are set
only after runner variance has been measured on live native baselines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
BILATERAL_BENCHMARK = REPO_ROOT / "tests" / "benchmarks" / "test_bilateral_rust_perf.py"

# (workflow file, job id, name of the step that runs the benchmarks)
BENCHMARK_JOBS = [
    ("benchmark-suite.yml", "benchmark-foundation", "Run benchmark suite"),
    ("perf-regression.yml", "benchmark", "Run benchmarks"),
]


def _steps(workflow: str, job: str) -> list[dict[str, Any]]:
    loaded = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    return cast(list[dict[str, Any]], loaded["jobs"][job]["steps"])


def _step(steps: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(step for step in steps if step.get("name") == name)


@pytest.mark.parametrize(("workflow", "job", "run_step"), BENCHMARK_JOBS)
def test_benchmark_job_builds_installs_and_verifies_tools_core(
    workflow: str, job: str, run_step: str
) -> None:
    steps = _steps(workflow, job)
    names = [step.get("name") for step in steps]

    build = _step(steps, "Build tools_core wheel")
    verify = _step(steps, "Install and verify tools_core wheel")
    assert "maturin build" in build["run"]
    assert "rust_core/tools-core/Cargo.toml" in build["run"]
    assert "pip install" in verify["run"]
    assert "import tools_core" in verify["run"]
    assert names.index("Build tools_core wheel") < names.index(run_step)
    assert names.index("Install and verify tools_core wheel") < names.index(run_step)


@pytest.mark.parametrize(("workflow", "job", "run_step"), BENCHMARK_JOBS)
def test_benchmark_run_requires_native_and_is_not_masked(
    workflow: str, job: str, run_step: str
) -> None:
    steps = _steps(workflow, job)
    run = _step(steps, run_step)

    executed = _step(steps, "Assert native benchmarks executed")
    assert run.get("env", {}).get("TOOLS_CORE_REQUIRED") == "1"
    assert "test_bilateral_rust_perf" in executed["run"]
    gated = [
        run,
        executed,
        _step(steps, "Build tools_core wheel"),
        _step(steps, "Install and verify tools_core wheel"),
    ]
    for step in gated:
        assert "continue-on-error" not in step, step["name"]
        assert "|| true" not in step["run"], step["name"]


def test_perf_regression_runs_collectable_benchmarks_without_timing_gate() -> None:
    run = _step(_steps("perf-regression.yml", "benchmark"), "Run benchmarks")

    assert "tests/benchmarks/" in run["run"]
    assert "performance_benchmark.py" not in run["run"]
    assert "--benchmark-compare-fail" not in run["run"]


def test_bilateral_benchmark_hard_fails_when_tools_core_is_required() -> None:
    source = BILATERAL_BENCHMARK.read_text(encoding="utf-8")

    assert "import_required_tools_core()" in source
    assert 'importorskip(\n    "tools_core"' not in source

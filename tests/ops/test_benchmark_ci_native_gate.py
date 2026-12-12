"""Benchmark CI must run the native kernels it reports on (#6206).

Benchmark CI hardening, the prerequisite gate for new Rust kernels: both
benchmark workflows build and install ``tools_core``, run the benchmarks with
``TOOLS_CORE_REQUIRED=1`` so a missing wheel fails instead of skipping, and do
not mask correctness or native-execution failures with ``continue-on-error``
or ``|| true``. Timing thresholds are deliberately not gated here: they are set
only after runner variance has been measured on live native baselines.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
BILATERAL_BENCHMARK = REPO_ROOT / "tests" / "benchmarks" / "test_bilateral_rust_perf.py"
GATE_SCRIPT = REPO_ROOT / "scripts" / "benchmark_timing_gate.py"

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


def test_benchmark_suite_timing_gate_is_calibrated_and_not_masked() -> None:
    steps = _steps("benchmark-suite.yml", "benchmark-foundation")
    names = [step.get("name") for step in steps]
    gate = _step(steps, "Calibrate runner variance and gate benchmark timing")

    assert "scripts/benchmark_timing_gate.py" in gate["run"]
    assert "--results .benchmarks/results.json" in gate["run"]
    assert "--baseline .benchmarks/baseline.json" in gate["run"]
    assert "continue-on-error" not in gate
    assert "if" not in gate
    assert names.index("Assert native benchmarks executed") < names.index(
        "Calibrate runner variance and gate benchmark timing"
    )
    assert "Compare against baseline" not in names


def test_benchmark_sla_validation_fails_closed() -> None:
    steps = _steps("benchmark-suite.yml", "benchmark-validation")
    download = _step(steps, "Download benchmark results")
    validate = _step(steps, "Validate SLAs")

    assert "continue-on-error" not in download
    assert "continue-on-error" not in validate
    assert "skipping validation" not in validate["run"]
    assert "failing closed" in validate["run"]


def _load_gate_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "benchmark_timing_gate", GATE_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _benchmark(
    name: str, mean: float, stddev: float, rounds: int = 100
) -> dict[str, Any]:
    return {
        "name": name,
        "fullname": name,
        "stats": {
            "mean": mean,
            "min": mean,
            "max": mean,
            "stddev": stddev,
            "rounds": rounds,
            "iterations": 1,
        },
    }


def _payload(path: Path, *benchmarks: dict[str, Any]) -> Path:
    path.write_text(
        json.dumps({"version": "5.2.3", "benchmarks": list(benchmarks)}),
        encoding="utf-8",
    )
    return path


def test_calibration_uses_median_absolute_deviation() -> None:
    module = _load_gate_module()
    durations = [0.010, 0.012, 0.014, 0.016, 0.030]
    ticks = iter(
        tick for duration in durations for tick in (0.0, duration)
    )

    calibration = module.measure_runner_noise(
        repeats=len(durations),
        clock=lambda: next(ticks),
        workload=lambda: None,
        max_relative_noise=0.5,
    )

    assert calibration.samples == len(durations)
    assert calibration.relative_noise == pytest.approx(0.002 / 0.014)


def test_calibration_fails_closed_with_too_few_repeats() -> None:
    module = _load_gate_module()
    ticks = iter([0.0, 0.010, 0.0, 0.011])

    with pytest.raises(module.GateError, match="repeat"):
        module.measure_runner_noise(
            repeats=2,
            clock=lambda: next(ticks),
            workload=lambda: None,
            max_relative_noise=0.5,
        )


def test_calibration_fails_closed_when_runner_noise_exceeds_ceiling() -> None:
    module = _load_gate_module()
    durations = [0.010, 0.020, 0.030, 0.040, 0.050]
    ticks = iter(
        tick for duration in durations for tick in (0.0, duration)
    )

    with pytest.raises(module.GateError, match="noise"):
        module.measure_runner_noise(
            repeats=len(durations),
            clock=lambda: next(ticks),
            workload=lambda: None,
            max_relative_noise=0.1,
        )


def test_gate_flags_regression_beyond_calibrated_threshold(
    tmp_path: Path,
) -> None:
    module = _load_gate_module()
    current = module.load_samples(
        _payload(
            tmp_path / "results.json",
            _benchmark("a", 1.5, 0.01),
            _benchmark("b", 1.01, 0.01),
            _benchmark("c", 1.0, 0.01),
        )
    )
    baseline = module.load_samples(
        _payload(
            tmp_path / "baseline.json",
            _benchmark("a", 1.0, 0.01),
            _benchmark("b", 1.0, 0.01),
            _benchmark("c", 1.0, 0.01),
        )
    )
    calibration = module.Calibration(relative_noise=0.01, samples=5)

    comparisons = module.evaluate(
        current, baseline, calibration, floor_pct=10.0, z=3.0
    )

    flagged = {item.name: item for item in comparisons}
    assert flagged["a"].regressed
    assert flagged["a"].regression_pct == pytest.approx(50.0)
    assert not flagged["b"].regressed


def test_gate_normalizes_the_runner_speed_shift(tmp_path: Path) -> None:
    module = _load_gate_module()
    current = module.load_samples(
        _payload(
            tmp_path / "results.json",
            _benchmark("a", 3.4, 0.1),
            _benchmark("b", 3.4, 0.1),
            _benchmark("c", 3.4, 0.1),
        )
    )
    baseline = module.load_samples(
        _payload(
            tmp_path / "baseline.json",
            _benchmark("a", 1.0, 0.01),
            _benchmark("b", 1.0, 0.01),
            _benchmark("c", 1.0, 0.01),
        )
    )
    calibration = module.Calibration(relative_noise=0.01, samples=5)

    comparisons = module.evaluate(
        current, baseline, calibration, floor_pct=10.0, z=3.0
    )

    assert all(item.runner_shift_pct == pytest.approx(240.0) for item in comparisons)
    assert not any(item.regressed for item in comparisons)


def test_gate_keeps_regression_within_measured_noise(tmp_path: Path) -> None:
    module = _load_gate_module()
    current = module.load_samples(
        _payload(
            tmp_path / "results.json",
            _benchmark("a", 1.15, 0.2),
            _benchmark("b", 1.0, 0.2),
            _benchmark("c", 1.0, 0.2),
        )
    )
    baseline = module.load_samples(
        _payload(
            tmp_path / "baseline.json",
            _benchmark("a", 1.0, 0.2),
            _benchmark("b", 1.0, 0.2),
            _benchmark("c", 1.0, 0.2),
        )
    )
    calibration = module.Calibration(relative_noise=0.05, samples=5)

    comparisons = module.evaluate(
        current, baseline, calibration, floor_pct=10.0, z=3.0
    )

    flagged = {item.name: item for item in comparisons}
    assert not flagged["a"].regressed
    assert flagged["a"].threshold_pct > 15.0


def test_gate_fails_closed_without_comparable_benchmarks(
    tmp_path: Path,
) -> None:
    module = _load_gate_module()
    current = module.load_samples(
        _payload(tmp_path / "results.json", _benchmark("a", 1.0, 0.01))
    )
    baseline = module.load_samples(
        _payload(tmp_path / "baseline.json", _benchmark("b", 1.0, 0.01))
    )
    calibration = module.Calibration(relative_noise=0.01, samples=5)

    with pytest.raises(module.GateError, match="comparable"):
        module.evaluate(current, baseline, calibration, floor_pct=10.0, z=3.0)


def test_gate_fails_closed_with_too_few_comparable_benchmarks(
    tmp_path: Path,
) -> None:
    module = _load_gate_module()
    current = module.load_samples(
        _payload(
            tmp_path / "results.json",
            _benchmark("a", 1.0, 0.01),
            _benchmark("b", 1.0, 0.01),
        )
    )
    baseline = module.load_samples(
        _payload(
            tmp_path / "baseline.json",
            _benchmark("a", 1.0, 0.01),
            _benchmark("b", 1.0, 0.01),
        )
    )
    calibration = module.Calibration(relative_noise=0.01, samples=5)

    with pytest.raises(module.GateError, match="comparable"):
        module.evaluate(current, baseline, calibration, floor_pct=10.0, z=3.0)


@pytest.mark.parametrize(
    ("mean", "stddev"),
    [
        (0.0, 0.01),
        (-1.0, 0.01),
        (1.0, -0.01),
        (float("nan"), 0.01),
        (1.0, float("inf")),
    ],
)
def test_load_samples_rejects_invalid_stats(
    tmp_path: Path, mean: float, stddev: float
) -> None:
    module = _load_gate_module()

    with pytest.raises(module.GateError, match="stats"):
        module.load_samples(
            _payload(
                tmp_path / "results.json", _benchmark("a", mean, stddev)
            )
        )


def test_main_fails_closed_when_results_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_gate_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_timing_gate.py",
            "--results",
            str(tmp_path / "missing.json"),
            "--baseline",
            str(tmp_path / "baseline.json"),
        ],
    )

    assert module.main() == 2


def test_main_returns_one_for_a_calibrated_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_gate_module()
    names = ("a", "b", "c")
    results = _payload(
        tmp_path / "results.json",
        _benchmark("a", 1.5, 0.01),
        _benchmark("b", 1.0, 0.01),
        _benchmark("c", 1.0, 0.01),
    )
    baseline = _payload(
        tmp_path / "baseline.json",
        *(_benchmark(name, 1.0, 0.01) for name in names),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_timing_gate.py",
            "--results",
            str(results),
            "--baseline",
            str(baseline),
        ],
    )

    assert module.main() == 1


def test_main_returns_zero_when_within_calibrated_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_gate_module()
    names = ("a", "b", "c")
    results = _payload(
        tmp_path / "results.json",
        *(_benchmark(name, 1.01, 0.01) for name in names),
    )
    baseline = _payload(
        tmp_path / "baseline.json",
        *(_benchmark(name, 1.0, 0.01) for name in names),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_timing_gate.py",
            "--results",
            str(results),
            "--baseline",
            str(baseline),
        ],
    )

    assert module.main() == 0

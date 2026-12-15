"""Benchmark CI must run the native kernels it reports on (#6206).

Benchmark CI hardening, the prerequisite gate for new Rust kernels: both
benchmark workflows build and install ``tools_core``, run the benchmarks with
``TOOLS_CORE_REQUIRED=1`` so a missing wheel fails instead of skipping, and do
not mask correctness or native-execution failures with ``continue-on-error``
or ``|| true``. Timing is gated only through a calibrated, fail-closed gate:
the runner's noise comes from a repeatable probe, the runner's speed shift is
normalized away, and an uncalibrated run is an error, never a pass.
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
# Well below the gate's 25% ceiling: at this noise the 3-sigma tolerance stays
# under the synthetic 50% regression the exit-code test injects.
STUB_PROBE_NOISE = 0.01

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

    assert "continue-on-error" not in _step(steps, "Download benchmark results")
    validate = _step(steps, "Validate SLAs")
    assert "continue-on-error" not in validate
    assert "skipping validation" not in validate["run"]
    assert "failing closed" in validate["run"]


def _load_gate_module() -> Any:
    spec = importlib.util.spec_from_file_location("benchmark_timing_gate", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _benchmark(name: str, mean: float, stddev: float) -> dict[str, Any]:
    stats = {"mean": mean, "min": mean, "max": mean, "stddev": stddev, "rounds": 100}
    return {"name": name, "fullname": name, "stats": stats}


def _payload_path(
    tmp_path: Path, filename: str, *specs: tuple[str, float, float]
) -> Path:
    path = tmp_path / filename
    payload = {"version": "5.2.3", "benchmarks": [_benchmark(*spec) for spec in specs]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _evaluate(
    tmp_path: Path,
    module: Any,
    current: list[tuple[str, float, float]],
    baseline: list[tuple[str, float, float]],
) -> dict[str, Any]:
    samples = module.load_samples(_payload_path(tmp_path, "results.json", *current))
    reference = module.load_samples(_payload_path(tmp_path, "baseline.json", *baseline))
    return {item.name: item for item in module.evaluate(samples, reference, 0.01)}


def _ticks(durations: list[float]) -> Any:
    ticks = iter(tick for duration in durations for tick in (0.0, duration))
    return lambda: next(ticks)


def test_calibration_uses_median_absolute_deviation() -> None:
    module = _load_gate_module()
    durations = [0.010, 0.012, 0.014, 0.016, 0.030]

    calibration = module.measure_noise(
        repeats=len(durations),
        clock=_ticks(durations),
        workload=lambda: None,
        ceiling=0.5,
    )

    assert calibration == pytest.approx(0.002 / 0.014)


def test_calibration_fails_closed_when_runner_noise_exceeds_ceiling() -> None:
    module = _load_gate_module()
    durations = [0.010, 0.020, 0.030, 0.040, 0.050]

    with pytest.raises(module.GateError, match="noise"):
        module.measure_noise(
            repeats=len(durations),
            clock=_ticks(durations),
            workload=lambda: None,
            ceiling=0.1,
        )


def test_gate_flags_regression_beyond_calibrated_threshold(tmp_path: Path) -> None:
    module = _load_gate_module()

    flagged = _evaluate(
        tmp_path,
        module,
        [("a", 1.5, 0.01), ("b", 1.01, 0.01), ("c", 1.0, 0.01)],
        [("a", 1.0, 0.01), ("b", 1.0, 0.01), ("c", 1.0, 0.01)],
    )

    assert flagged["a"].regressed
    assert flagged["a"].regression_pct == pytest.approx(50.0)
    assert flagged["a"].runner_shift_pct == pytest.approx(1.0)
    assert not flagged["b"].regressed


@pytest.mark.parametrize("overlap", [0, 2])
def test_gate_fails_closed_without_enough_comparable_benchmarks(
    tmp_path: Path, overlap: int
) -> None:
    module = _load_gate_module()
    current = [("a", 1.0, 0.01), ("b", 1.0, 0.01)]
    baseline = [("a", 1.0, 0.01), ("b", 1.0, 0.01)][:overlap] or [("x", 1.0, 0.01)]

    with pytest.raises(module.GateError, match="comparable"):
        _evaluate(tmp_path, module, current, baseline)


def _run_main(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    module = _load_gate_module()
    # The calibration probe is wall-clock based, so a noisy shared runner can
    # widen the 3-sigma tolerance past the synthetic 50% regression and flip
    # the expected exit code. Calibration is covered by the injected-clock
    # tests above; pin the noise here so exit codes are deterministic.
    monkeypatch.setattr(module, "measure_noise", lambda: STUB_PROBE_NOISE)
    monkeypatch.setattr(sys, "argv", ["benchmark_timing_gate.py", *args])
    return int(module.main())


@pytest.mark.parametrize(("mean", "expected"), [(1.5, 1), (1.01, 0)])
def test_main_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mean: float, expected: int
) -> None:
    baseline = _payload_path(
        tmp_path,
        "baseline.json",
        ("a", 1.0, 0.01),
        ("b", 1.0, 0.01),
        ("c", 1.0, 0.01),
    )
    results = _payload_path(
        tmp_path,
        "results.json",
        ("a", mean, 0.01),
        ("b", 1.0, 0.01),
        ("c", 1.0, 0.01),
    )

    exit_code = _run_main(
        monkeypatch, "--results", str(results), "--baseline", str(baseline)
    )
    missing = _run_main(
        monkeypatch,
        "--results",
        str(tmp_path / "missing.json"),
        "--baseline",
        str(baseline),
    )

    assert (exit_code, missing) == (expected, 2)

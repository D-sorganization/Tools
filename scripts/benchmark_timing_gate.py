#!/usr/bin/env python3
"""Calibrated, fail-closed timing gate for the benchmark suite (Tools #6206).

Runner noise is measured with a repeatable CPU probe. Each benchmark's allowed
regression is the larger of a floor percentage and ``z`` standard deviations of
the combined noise (current, baseline, probe), after removing the median
regression because the committed baseline was recorded on different hardware.
Missing or malformed payloads, too few comparable benchmarks, excessive noise,
or an invalid probe exit 2, never 0. Exit 1 is a regression, exit 0 a pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

DEFAULT_FLOOR_PCT = 10.0
DEFAULT_Z = 3.0
DEFAULT_MAX_NOISE = 0.25
CALIBRATION_REPEATS = 5
CALIBRATION_HASH_ROUNDS = 2000
MIN_COMPARABLE = 3
PERCENT = 100.0


class GateError(RuntimeError):
    """The gate cannot reach a calibrated verdict and must fail closed."""


class Sample(NamedTuple):
    """One benchmark's mean and spread from a pytest-benchmark payload."""

    name: str
    mean: float
    stddev: float


class Comparison(NamedTuple):
    """A benchmark in both runs with its calibrated tolerance and verdict."""

    name: str
    baseline_mean: float
    current_mean: float
    regression_pct: float
    adjusted_pct: float
    threshold_pct: float
    runner_shift_pct: float

    @property
    def regressed(self) -> bool:
        """Return whether the runner-adjusted regression exceeds tolerance."""
        return self.adjusted_pct > self.threshold_pct


def load_samples(path: Path) -> list[Sample]:
    """Load and validate a pytest-benchmark payload, failing closed."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise GateError(f"cannot read {path}: {error}") from error
    entries = payload.get("benchmarks") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        raise GateError(f"{path}: no benchmarks found")
    samples = []
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        stats = entry.get("stats") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name or not isinstance(stats, dict):
            raise GateError(f"{path}: benchmark entry needs a name and stats")
        values = {}
        for field in ("mean", "stddev"):
            raw = stats.get(field)
            if isinstance(raw, bool) or not isinstance(raw, int | float):
                raise GateError(f"benchmark {name!r}: {field} must be numeric")
            values[field] = float(raw)
            if not math.isfinite(values[field]):
                raise GateError(f"benchmark {name!r}: {field} must be finite")
        if values["mean"] <= 0 or values["stddev"] < 0:
            raise GateError(f"benchmark {name!r}: mean must be > 0 and stddev >= 0")
        samples.append(Sample(name, values["mean"], values["stddev"]))
    if len({sample.name for sample in samples}) != len(samples):
        raise GateError(f"{path}: duplicate benchmark names")
    return samples


def _probe() -> None:
    """Burn a fixed amount of deterministic CPU for the noise probe."""
    digest = b"benchmark-timing-gate"
    for _ in range(CALIBRATION_HASH_ROUNDS):
        digest = hashlib.sha256(digest).digest()


def measure_noise(
    *,
    repeats: int = CALIBRATION_REPEATS,
    clock: Callable[[], float] = time.perf_counter,
    workload: Callable[[], None] = _probe,
    ceiling: float = DEFAULT_MAX_NOISE,
) -> float:
    """Measure runner timing noise, failing closed above ``ceiling``."""
    durations = []
    for _ in range(repeats):
        start = clock()
        workload()
        elapsed = clock() - start
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise GateError(f"probe returned an invalid duration: {elapsed}")
        durations.append(elapsed)
    median = statistics.median(durations)
    noise = statistics.median(abs(item - median) for item in durations) / median
    if noise > ceiling:
        raise GateError(
            f"runner timing noise {noise:.1%} exceeds {ceiling:.1%}; cannot certify"
        )
    return noise


def evaluate(
    current: Sequence[Sample],
    baseline: Sequence[Sample],
    noise: float,
    *,
    floor_pct: float = DEFAULT_FLOOR_PCT,
    z: float = DEFAULT_Z,
) -> list[Comparison]:
    """Compare runs with a calibrated tolerance, normalizing runner speed.

    The median regression estimates how much slower this runner is than the
    baseline machine and is subtracted per benchmark, so only benchmark-specific
    regressions are judged. Fewer than ``MIN_COMPARABLE`` matches cannot support
    that estimate and fail closed.
    """
    baseline_by_name = {sample.name: sample for sample in baseline}
    pairs = [
        (sample, baseline_by_name[sample.name])
        for sample in current
        if sample.name in baseline_by_name
    ]
    if len(pairs) < MIN_COMPARABLE:
        raise GateError(
            f"need {MIN_COMPARABLE}+ comparable benchmarks, got {len(pairs)}; "
            "cannot certify timing"
        )
    regressions = [
        (sample.mean - reference.mean) / reference.mean * PERCENT
        for sample, reference in pairs
    ]
    shift = statistics.median(regressions)
    comparisons = []
    for (sample, reference), regression in zip(pairs, regressions, strict=True):
        combined = math.hypot(
            sample.stddev / sample.mean, reference.stddev / reference.mean, noise
        )
        comparisons.append(
            Comparison(
                sample.name,
                reference.mean,
                sample.mean,
                regression,
                regression - shift,
                max(floor_pct, z * combined * PERCENT),
                shift,
            )
        )
    return comparisons


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate; return 0 pass, 1 regression, 2 uncalibrated."""
    args = _parse_args(argv)
    try:
        noise = measure_noise()
        comparisons = evaluate(
            load_samples(args.results), load_samples(args.baseline), noise
        )
    except GateError as error:
        print(f"timing gate failed closed: {error}", file=sys.stderr)
        return 2
    print(f"runner noise {noise:.2%}; shift {comparisons[0].runner_shift_pct:+.1f}%")
    for item in comparisons:
        verdict = "REGRESSION" if item.regressed else "ok"
        print(
            f"{item.name}: {item.adjusted_pct:+.1f}% adjusted vs "
            f"{item.threshold_pct:.1f}% -> {verdict}"
        )
    if any(item.regressed for item in comparisons):
        print("calibrated regression detected", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

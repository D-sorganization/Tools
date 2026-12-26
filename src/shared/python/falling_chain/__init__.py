# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Canonical Falling-Chain / Whip physics core (issue #6559).

The package ships the panel-specified planar bilateral-link RATTLE solver
(:mod:`~shared.python.falling_chain.rattle_chain`) and the three acceptance
benchmarks (:mod:`~shared.python.falling_chain.benchmarks`) that gate whip
sign-off on measured amplification and convergence.

The parameter record in ``FIXTURE_RELATIVE_PATH`` is the single source of truth
shared with the browser JavaScript mirror, so both implementations are driven by
identical geometry, timestep, launch work and velocity-tangency normalisation.
"""

from __future__ import annotations

import json
import pkgutil
from pathlib import Path
from typing import Any, Final

from .benchmarks import (
    DEFAULT_LAUNCH_WORK_J,
    DEFAULT_TAPER_RATIO,
    STANDARD_GRAVITY_M_S2,
    FreeFallBenchmarkReport,
    SupportedDropBenchmarkReport,
    WhipBenchmarkReport,
    run_free_fall_benchmark,
    run_supported_u_drop_benchmark,
    run_tapered_whip_benchmark,
)
from .rattle_chain import (
    ChainState,
    ChainTopology,
    ConstraintSolverError,
    RattleSolver,
    StepResult,
)

# Preserve sibling top-level ``src/falling_chain`` modules when
# ``src/shared/python`` precedes ``src`` on ``PYTHONPATH``.
__path__ = pkgutil.extend_path(__path__, __name__)

__all__ = [
    "FIXTURE_RELATIVE_PATH",
    "ChainState",
    "ChainTopology",
    "ConstraintSolverError",
    "FreeFallBenchmarkReport",
    "RattleSolver",
    "StepResult",
    "SupportedDropBenchmarkReport",
    "WhipBenchmarkReport",
    "benchmark_fixture_parameters",
    "load_benchmark_fixture",
    "run_free_fall_benchmark",
    "run_supported_u_drop_benchmark",
    "run_tapered_whip_benchmark",
]

FIXTURE_RELATIVE_PATH: Final[str] = (
    "src/rate_of_closure/web/src/model/__fixtures__/falling_chain_rattle_parity_v1.json"
)
"""Repository-relative location of the Python/JavaScript parity fixture."""

_REPOSITORY_ROOT: Final[Path] = Path(__file__).resolve().parents[4]


def benchmark_fixture_parameters() -> dict[str, Any]:
    """Return the canonical benchmark parameters shared with the JS mirror.

    Returns:
        Nested parameter record used by both implementations.
    """

    return {
        "free_fall": {
            "timestep_s": 2e-4,
            "links": 8,
            "length_m": 1.0,
            "total_mass_kg": 1.0,
            "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        },
        "supported_drop": {
            "timestep_s": 1e-4,
            "chords": 8,
            "leg_segments": 3,
            "length_m": 1.0,
            "total_mass_kg": 1.0,
            "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        },
        "whip": {
            "timestep_s": 2e-4,
            "links": 24,
            "length_m": 1.0,
            "total_mass_kg": 1.0,
            "taper_ratio": DEFAULT_TAPER_RATIO,
            "launch_work_j": DEFAULT_LAUNCH_WORK_J,
            "velocity_norm": {
                "profile": "(1 - 4*s/L)_+^2",
                "tangency": "J v = 0 at t = 0",
            },
        },
    }


def load_benchmark_fixture() -> dict[str, Any]:
    """Load the shared parity fixture from the browser tree.

    Raises:
        FileNotFoundError: When the shared fixture is missing from the tree.
    """

    path = _REPOSITORY_ROOT / FIXTURE_RELATIVE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"shared falling-chain fixture is missing: {path}")
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return payload

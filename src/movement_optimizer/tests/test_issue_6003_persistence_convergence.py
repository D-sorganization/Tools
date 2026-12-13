# Copyright (c) 2026 D-Sorganization. All rights reserved.
"""Persistence must round-trip convergence provenance (#6003/#6005).

Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from movement_optimizer.persistence import (
    InvalidStateFileError,
    load_solution,
    save_solution,
    solution_data_to_result,
)
from movement_optimizer.trajectory import OptimizationStatus

from .conftest import make_test_result

pytestmark = pytest.mark.unit


def _iteration_limit_result():
    return dataclasses.replace(
        make_test_result(),
        success=False,
        status=OptimizationStatus.ITERATION_LIMIT,
        is_feasible=True,
        solver_message="Iteration limit reached",
        n_iterations=7,
        best_start_seed=2,
        n_starts_feasible=1,
        n_joint_limit_violations=3,
    )


def test_round_trip_preserves_joint_violations_and_convergence(tmp_path):
    result = _iteration_limit_result()
    path = tmp_path / "limit.json"
    save_solution(str(path), result, {"body_mass": 80.0}, "squat", 60.0)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["metadata"]["n_joint_limit_violations"] == 3

    loaded = solution_data_to_result(load_solution(str(path)))
    assert loaded.n_joint_limit_violations == 3
    assert loaded.status is OptimizationStatus.ITERATION_LIMIT
    assert loaded.success is False
    assert loaded.is_feasible is True
    assert loaded.solver_message == "Iteration limit reached"
    assert loaded.n_iterations == 7
    assert loaded.best_start_seed == 2
    assert loaded.n_starts_feasible == 1


@pytest.mark.parametrize(
    ("success", "status"),
    [(True, "ITERATION_LIMIT"), (False, "CONVERGED")],
)
def test_load_rejects_success_status_mismatch(tmp_path, success, status):
    result = _iteration_limit_result()
    path = tmp_path / "bad.json"
    save_solution(str(path), result, {"body_mass": 80.0}, "squat", 60.0)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["metadata"]["success"] = success
    raw["metadata"]["status"] = status
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(InvalidStateFileError, match=r"success.*status|status.*success"):
        load_solution(str(path))


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_load_rejects_invalid_joint_violation_count(tmp_path, bad):
    result = _iteration_limit_result()
    path = tmp_path / "bad2.json"
    save_solution(str(path), result, {"body_mass": 80.0}, "squat", 60.0)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["metadata"]["n_joint_limit_violations"] = bad
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(InvalidStateFileError, match="n_joint_limit_violations"):
        load_solution(str(path))

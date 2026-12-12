"""Fail-closed contract for non-finite ``sidekick run`` calculator outputs (#6206).

A finite input can still overflow inside a calculator. ``json.dumps`` then
writes the non-standard ``NaN``/``Infinity`` tokens (and CSV writes them
verbatim), so the CLI would report success with output no strict JSON reader
accepts. The runner must refuse such a result instead.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_NON_FINITE_VALUES = [float("inf"), float("-inf"), float("nan")]


def _isolated_runner(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import the runner with an empty registry so the test registers its own."""
    runner = importlib.import_module("sidekick.standalone.runner")
    monkeypatch.setattr(runner, "_REGISTRY", {})
    monkeypatch.setattr(runner, "_REGISTERED", True)
    return runner


def _inputs_file(tmp_path: Path) -> Path:
    inputs_path = tmp_path / "inputs.json"
    inputs_path.write_text("{}", encoding="utf-8")
    return inputs_path


@pytest.mark.parametrize("bad_value", _NON_FINITE_VALUES)
def test_runner_fails_closed_on_non_finite_json_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    bad_value: float,
) -> None:
    """Every NaN/Infinity variant exits 3, names the field, and writes nothing."""
    runner = _isolated_runner(monkeypatch)

    @runner.register("overflow")
    def _overflow(_inputs: dict[str, Any]) -> dict[str, Any]:
        return {"value": bad_value, "nested": {"steady": 1.0}}

    assert runner.run_calculator("overflow", str(_inputs_file(tmp_path))) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err)
    assert payload["non_finite_fields"] == ["value"]
    assert "Non-finite" in payload["errors"][0]


def test_runner_fails_closed_on_non_finite_nested_csv_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nested non-finite values are found by path and no CSV file is written."""
    runner = _isolated_runner(monkeypatch)

    @runner.register("nested-overflow")
    def _nested_overflow(_inputs: dict[str, Any]) -> dict[str, Any]:
        return {"outer": [1.0, float("nan")]}

    csv_path = tmp_path / "results.csv"
    exit_code = runner.run_calculator(
        "nested-overflow", str(_inputs_file(tmp_path)), str(csv_path), "csv"
    )
    assert exit_code == 3
    assert not csv_path.exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    payload = json.loads(captured.err)
    assert payload["non_finite_fields"] == ["outer[1]"]

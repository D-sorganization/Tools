"""Worked examples must reproduce what their calculator returns (Refs #6023).

Every ``describe_calculator`` payload publishes a ``worked_example`` whose
``response_summary`` tells an agent what the request produces. A summary that
no longer matches the calculator (a stale value, a renamed output key, a
request that cannot compute) teaches agents a wrong answer, so each summary is
executed through the MCP run path and checked against the real outputs.
"""

from __future__ import annotations

import enum
from typing import Any

import pytest

from shared.python.calc_backend import mcp_server
from shared.python.calc_backend.registry.spec import WorkedExample
from shared.python.calc_backend.registry.store import registered_calculators


def _example(summary: dict[str, Any] | None) -> WorkedExample:
    return WorkedExample(request={"x": 1.0}, response_summary=summary)


class _Status(enum.StrEnum):
    SUCCEEDED = "SUCCEEDED"


@pytest.mark.parametrize(
    ("summary", "outputs"),
    [
        ({"result": 0.1 + 0.2}, {"result": 0.3}),
        ({"ok": True}, {"ok": True}),
        ({"a.b": "> 0"}, {"a": {"b": 2.5}}),
        ({"t": "> 25"}, {"t": 188.9}),
        ({"p": "~2339 (steam tables)"}, {"p": 2339.19}),
        ({"k": "present"}, {"k": [1, 2]}),
        ({"op": "so3_so3_maps"}, {"op": "so3_so3_maps"}),
        ({"status": "SUCCEEDED"}, {"status": _Status.SUCCEEDED}),
        ({"result": "273.15"}, {"result": 273.15}),
        ({"solutions": ["-2", "2"]}, {"solutions": ["-2", "2"]}),
    ],
)
def test_matching_summary_has_no_mismatches(
    summary: dict[str, Any], outputs: dict[str, Any]
) -> None:
    assert _example(summary).mismatches(outputs) == []


@pytest.mark.parametrize(
    ("summary", "outputs"),
    [
        ({"result": 0.5}, {"result": 0.6}),
        ({"success": False}, {"success": True}),
        ({"flag": 1}, {"flag": True}),
        ({"risk": "Low"}, {"risk": "Unknown"}),
        ({"k": "present"}, {"k": None}),
        ({"k": "present"}, {}),
        ({"a.b": "> 0"}, {"a": {"c": 1.0}}),
        ({"t": "> 25"}, {"t": 20.0}),
        ({"t": "> 0"}, {"t": "high"}),
        ({"p": "~79.5"}, {"p": 81.0}),
        ({"q": "334400 W"}, {"q": {"value": 334400.0, "unit": "W"}}),
    ],
)
def test_drifted_summary_is_reported(
    summary: dict[str, Any], outputs: dict[str, Any]
) -> None:
    assert len(_example(summary).mismatches(outputs)) == 1


def test_missing_summary_fails_closed() -> None:
    assert _example(None).mismatches({"result": 1.0}) != []
    assert _example({}).mismatches({"result": 1.0}) != []


def test_mismatches_rejects_non_mapping_outputs() -> None:
    not_a_mapping: Any = [1.0]
    with pytest.raises(TypeError):
        _example({"result": 1.0}).mismatches(not_a_mapping)


def test_every_registered_worked_example_reproduces_its_summary() -> None:
    mcp_server._ensure_registry()
    drift: dict[str, Any] = {}
    for spec in registered_calculators():
        example = spec.worked_example
        result = mcp_server._run_calculation_tool(spec.id, dict(example.request))
        if result["status"] != "SUCCEEDED":
            drift[spec.id] = result.get("errors")
            continue
        problems = example.mismatches(result["outputs"])
        if problems:
            drift[spec.id] = problems
    assert drift == {}

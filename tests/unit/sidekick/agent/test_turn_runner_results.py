"""Result serialization in the bounded turn runner (#6664).

A tool that already ran must always leave one ``executed`` audit record and a
tool message, whatever it returned.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest
from sidekick.agent.planner import ToolCall
from sidekick.agent.turn_runner import (
    ModelTurn,
    TurnAuditRecord,
    TurnOutcome,
    TurnToolSpec,
    run_bounded_turn,
)
from sidekick.agent.turn_runner_adapters import specs_from_action_service

pytestmark = pytest.mark.unit


class _OneCallModel:
    """Requests one tool call, then completes."""

    def __init__(self, tool_name: str) -> None:
        self._turns = [ModelTurn(tool_calls=(ToolCall(tool_name, {}),))]

    def complete(self, _messages: Any, _tools: Any) -> ModelTurn:
        return self._turns.pop() if self._turns else ModelTurn(content="done")


class _Unprintable:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


def _cycle() -> dict[str, Any]:
    value: dict[str, Any] = {}
    value["self"] = value
    return value


async def _run(spec: TurnToolSpec) -> tuple[TurnOutcome, list[TurnAuditRecord]]:
    audit: list[TurnAuditRecord] = []
    outcome = await run_bounded_turn(
        "goal", model=_OneCallModel(spec.name), tools=(spec,), audit=audit.append
    )
    return outcome, audit


def _tool_content(outcome: TurnOutcome) -> str:
    (content,) = [m.content for m in outcome.messages if m.role == "tool"]
    return content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [{1: "a", "b": 2}, {(1, 2): "tuple-key"}, _cycle(), {"x": _Unprintable()}],
    ids=["mixed-keys", "tuple-key", "cycle", "unprintable"],
)
async def test_unserializable_result_is_audited_and_turn_continues(
    result: Any,
) -> None:
    calls: list[Mapping[str, Any]] = []

    def _execute(params: Mapping[str, Any]) -> Any:
        calls.append(params)
        return result

    outcome, audit = await _run(TurnToolSpec("probe", "probe", executor=_execute))

    assert len(calls) == 1
    assert [r.decision for r in audit] == ["executed"]
    assert (outcome.status, outcome.final_text) == ("completed", "done")
    assert _tool_content(outcome)


@pytest.mark.asyncio
async def test_mixed_key_result_stays_valid_json() -> None:
    spec = TurnToolSpec("probe", "probe", executor=lambda _p: {1: "a", "b": 2})
    outcome, _audit = await _run(spec)
    assert json.loads(_tool_content(outcome)) == {"1": "a", "b": 2}


@pytest.mark.asyncio
async def test_successful_action_with_unserializable_value_is_executed() -> None:
    service = SimpleNamespace(
        list_actions=lambda: (
            SimpleNamespace(
                action_id="probe.read",
                summary="probe",
                params_schema={"type": "object", "properties": {}},
                side_effects="read",
            ),
        ),
        invoke=lambda _action_id, _params: SimpleNamespace(
            ok=True, value={1: "a", "b": 2}, error=None
        ),
    )
    (spec,) = specs_from_action_service(service)

    outcome, audit = await _run(spec)

    assert [r.decision for r in audit] == ["executed"]
    assert json.loads(_tool_content(outcome)) == {
        "ok": True,
        "value": {"1": "a", "b": 2},
        "error": None,
    }

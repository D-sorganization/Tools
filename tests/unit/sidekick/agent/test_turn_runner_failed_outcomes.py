"""Tool-level failures must not be recorded as successes (#6666).

MCP reports a failed tool as a normal result carrying ``isError: true``, and
``SidekickActionService`` reports one as ``ActionResult(ok=False)``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sidekick.agent.planner import ToolCall
from sidekick.agent.turn_runner import (
    ModelTurn,
    TurnAuditRecord,
    TurnToolSpec,
    run_bounded_turn,
)
from sidekick.agent.turn_runner_adapters import (
    specs_from_action_service,
    specs_from_registry,
)

from shared.python.ai.tool_bridge import ChatToolBridge
from shared.python.ai.tool_registry import ToolRegistry

pytestmark = pytest.mark.unit

_TOOL = "srv:remote"
_FAILED = {"content": [{"type": "text", "text": "disk full"}], "isError": True}


class _Pool:
    """MCP pool stub returning one canned ``tools/call`` result."""

    def __init__(self, result: dict[str, Any]) -> None:
        self._result = result

    async def refresh_all(self) -> list[dict[str, Any]]:
        return [{"namespaced_name": _TOOL, "input_schema": {}, "source": "mcp:srv"}]

    async def call_tool(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return self._result


class _OneCallModel:
    def __init__(self, tool_name: str) -> None:
        self._turns = [ModelTurn(tool_calls=(ToolCall(tool_name, {}),))]

    def complete(self, _messages: Any, _tools: Any) -> ModelTurn:
        return self._turns.pop() if self._turns else ModelTurn(content="done")


async def _registry(pool: _Pool) -> ToolRegistry:
    registry = ToolRegistry()
    await registry.refresh(pool)
    return registry


async def _run(spec: TurnToolSpec) -> tuple[TurnAuditRecord, str]:
    outcome = await run_bounded_turn(
        "goal",
        model=_OneCallModel(spec.name),
        tools=(spec,),
        confirm=lambda _name, _params: True,
    )
    (record,) = outcome.trace
    (content,) = [m.content for m in outcome.messages if m.role == "tool"]
    return record, content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "decision", "text"),
    [
        (_FAILED, "execution_failed", "disk full"),
        ({"isError": True}, "execution_failed", _TOOL),
        ({"content": [], "isError": False}, "executed", "content"),
    ],
    ids=["error-text", "error-without-text", "success"],
)
async def test_runner_records_mcp_tool_outcome(
    result: dict[str, Any], decision: str, text: str
) -> None:
    pool = _Pool(result)
    (spec,) = specs_from_registry(await _registry(pool), mcp_pool=pool)
    record, content = await _run(spec)
    assert record.decision == decision
    assert text in content


@pytest.mark.asyncio
async def test_bridge_reports_mcp_tool_error() -> None:
    async def _approve(*_args: Any) -> bool:
        return True

    pool = _Pool(_FAILED)
    bridge = ChatToolBridge(await _registry(pool), _approve, pool)
    result = await bridge.handle_tool_call("s1", _TOOL, {})
    assert result["success"] is False
    assert "disk full" in result["error"]


@pytest.mark.asyncio
async def test_runner_records_refused_action_as_failed() -> None:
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
            ok=False, value=None, error="forbidden by policy: locked"
        ),
    )
    (spec,) = specs_from_action_service(service)
    record, content = await _run(spec)
    assert record.decision == "execution_failed"
    assert "forbidden by policy: locked" in record.detail
    assert "forbidden by policy: locked" in content

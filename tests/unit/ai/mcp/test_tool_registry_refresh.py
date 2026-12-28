"""Tests for ``ToolRegistry.refresh`` — MCP-pool merge.

Verifies that:
- Calling ``refresh`` on an empty registry with a pool merges all MCP tools
  under their namespaced names with the ``mcp:<server>`` source tag.
- Re-running ``refresh`` is idempotent: previously merged MCP tools are
  dropped and re-added so stale tools cannot linger.
- ``refresh(None)`` clears previously merged MCP tools without contacting
  any pool.
- Locally registered (non-MCP) tools are left untouched by refresh.
- Attempting to dispatch an MCP-sourced tool through the local
  ``ToolRegistry`` path raises (these tools must go through the pool).
"""

from __future__ import annotations

from typing import Any

import pytest

from src.shared.python.ai.exceptions import ToolExecutionError
from src.shared.python.ai.tool_registry import Tool, ToolRegistry
from src.shared.python.ai.types import ToolResult


class FakePool:
    """In-memory ``McpClientPool`` stand-in for refresh tests."""

    def __init__(self, tools: list[dict[str, Any]]) -> None:
        self._tools = tools
        self.calls = 0
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []

    async def refresh_all(self) -> list[dict[str, Any]]:
        self.calls += 1
        return list(self._tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.tool_calls.append((name, dict(arguments)))
        return {"ok": True}


def _mcp_entry(server: str, tool: str, description: str = "") -> dict[str, Any]:
    return {
        "name": tool,
        "namespaced_name": f"{server}:{tool}",
        "description": description,
        "input_schema": {"type": "object", "properties": {}},
        "source": f"mcp:{server}",
        "server": server,
    }


def _local_handler(**_: Any) -> ToolResult:
    return ToolResult(tool_call_id="", success=True, result={"ok": True})


@pytest.mark.asyncio
async def test_refresh_merges_mcp_tools() -> None:
    registry = ToolRegistry()
    pool = FakePool([_mcp_entry("nb", "search", "search a notebook")])
    count = await registry.refresh(pool)
    assert count == 1
    assert "nb:search" in registry
    tool = registry.get_tool("nb:search")
    assert tool is not None
    assert getattr(tool, "_mcp_source", None) == "mcp:nb"
    assert pool.calls == 1


@pytest.mark.asyncio
async def test_refresh_is_idempotent() -> None:
    registry = ToolRegistry()
    pool = FakePool(
        [
            _mcp_entry("nb", "search"),
            _mcp_entry("nb", "summarize"),
        ]
    )
    await registry.refresh(pool)
    # Second call must drop & re-add — no duplicates, no stale ghosts.
    await registry.refresh(pool)
    assert "nb:search" in registry
    assert "nb:summarize" in registry
    assert pool.calls == 2
    # Only the two MCP tools should be present.
    assert len(registry) == 2


@pytest.mark.asyncio
async def test_refresh_none_clears_mcp_tools() -> None:
    registry = ToolRegistry()
    pool = FakePool([_mcp_entry("nb", "search")])
    await registry.refresh(pool)
    assert "nb:search" in registry
    cleared = await registry.refresh(None)
    assert cleared == 0
    assert "nb:search" not in registry


@pytest.mark.asyncio
async def test_refresh_preserves_local_tools() -> None:
    registry = ToolRegistry()
    registry.register_tool(
        Tool(name="local_tool", description="local", handler=_local_handler)
    )
    pool = FakePool([_mcp_entry("nb", "search")])
    await registry.refresh(pool)
    assert "local_tool" in registry
    assert "nb:search" in registry
    # And clearing MCP tools leaves the local one intact.
    await registry.refresh(None)
    assert "local_tool" in registry
    assert "nb:search" not in registry


@pytest.mark.asyncio
async def test_executing_mcp_tool_locally_raises() -> None:
    registry = ToolRegistry()
    pool = FakePool([_mcp_entry("nb", "search")])
    await registry.refresh(pool)
    tool = registry.get_tool("nb:search")
    assert tool is not None
    with pytest.raises(ToolExecutionError):
        tool.handler()


@pytest.mark.asyncio
async def test_refresh_preserves_composed_and_rich_mcp_input_schema() -> None:
    rich_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "name": {"type": ["string", "null"], "description": "Optional name"},
            "payload": {"$ref": "#/$defs/Payload"},
            "mode": {"type": "string", "enum": ["fast", "safe"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "nested": {
                "type": "object",
                "properties": {"flag": {"type": "boolean"}},
                "required": ["flag"],
            },
        },
        "required": ["payload"],
        "additionalProperties": False,
        "$defs": {
            "Payload": {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "required": ["a"],
            }
        },
    }
    entry = _mcp_entry("srv", "complex", "Complex MCP tool")
    entry["input_schema"] = rich_schema

    registry = ToolRegistry()
    await registry.refresh(FakePool([entry]))
    tool = registry.get_tool("srv:complex")
    assert tool is not None

    declared = tool.to_json_schema()["parameters"]
    assert declared == rich_schema
    assert tool.to_openai_format()["function"]["parameters"] == rich_schema
    assert tool.to_anthropic_format()["input_schema"] == rich_schema

    # ToolParameter projection also avoids stringifying lists or inventing "string".
    by_name = {p.name: p for p in tool.parameters}
    assert by_name["limit"].type is None
    assert by_name["name"].type == ["string", "null"]
    assert by_name["payload"].type is None
    assert by_name["mode"].enum == ["fast", "safe"]


def _rich_entry() -> dict[str, Any]:
    entry = _mcp_entry("srv", "complex", "Complex MCP tool")
    entry["input_schema"] = {
        "type": "object",
        "properties": {
            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "name": {"type": ["string", "null"]},
            "payload": {"$ref": "#/$defs/Payload"},
            "mode": {"type": "string", "enum": ["fast", "safe"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["payload"],
        "$defs": {
            "Payload": {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "required": ["a"],
            }
        },
    }
    return entry


@pytest.mark.asyncio
async def test_refreshed_mcp_tool_validate_arguments_enforces_full_schema() -> None:
    """``Tool.validate_arguments`` must type-check composed/$ref/rich MCP schemas.

    The bridge path delegates only to ``validate_arguments``, so a refreshed
    MCP tool must reject bool-for-number, NaN/inf, out-of-range, and wrongly
    typed values here too — not just in the turn runner.
    """
    registry = ToolRegistry()
    await registry.refresh(FakePool([_rich_entry()]))
    tool = registry.get_tool("srv:complex")
    assert tool is not None

    valid = tool.validate_arguments(
        {
            "payload": {"a": 1},
            "limit": 5,
            "name": None,
            "mode": "fast",
            "tags": ["x"],
            "score": 0.5,
        }
    )
    assert valid == []
    assert tool.validate_arguments({"payload": {"a": 1}, "limit": None}) == []

    invalid_calls: list[dict[str, Any]] = [
        {"payload": {"a": 1}, "limit": "five"},
        {"payload": {"a": 1}, "limit": True},
        {"payload": {"a": 1}, "name": 123},
        {"payload": {"a": "not-an-int"}},
        {"payload": "not-an-object"},
        {"payload": {"a": 1}, "mode": "turbo"},
        {"payload": {"a": 1}, "tags": ["ok", 42]},
        {"payload": {"a": 1}, "score": float("nan")},
        {"payload": {"a": 1}, "score": float("inf")},
        {"payload": {"a": 1}, "score": -0.5},
        {"payload": {"a": 1}, "score": 1.5},
        {"payload": {"a": 1}, "score": True},
    ]
    for call in invalid_calls:
        assert tool.validate_arguments(call) != [], call


@pytest.mark.asyncio
async def test_bridge_rejects_invalid_mcp_arguments_without_calling_pool() -> None:
    """The chat bridge must not dispatch invalid MCP calls to the pool."""
    from src.shared.python.ai.tool_bridge import ChatToolBridge

    async def _confirm(*_args: Any) -> bool:
        return True

    pool = FakePool([_rich_entry()])
    registry = ToolRegistry()
    await registry.refresh(pool)
    bridge = ChatToolBridge(
        registry=registry,
        require_confirmation_callback=_confirm,
        mcp_pool=pool,
    )

    rejected = await bridge.handle_tool_call(
        "session-1",
        "srv:complex",
        {"payload": {"a": 1}, "limit": "five", "score": 99.0},
    )
    assert rejected["success"] is False
    assert pool.tool_calls == []

    accepted = await bridge.handle_tool_call(
        "session-1",
        "srv:complex",
        {"payload": {"a": 1}, "limit": 5, "score": 0.5},
    )
    assert accepted["success"] is True
    assert pool.tool_calls == [
        ("srv:complex", {"payload": {"a": 1}, "limit": 5, "score": 0.5})
    ]

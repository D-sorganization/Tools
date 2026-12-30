"""Tool-spec adapters feeding the bounded turn runner (#6522).

Builds :class:`TurnToolSpec` sequences from the existing dispatch
paths — ``SidekickActionService`` actions and ``ToolRegistry`` tools
(with MCP-sourced tools routed to ``McpClientPool.call_tool``) — so
every surface shares the runner's validate/policy/approval/audit loop
instead of growing its own.
"""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Mapping
from typing import Any

from .turn_runner import (
    AccessTier,
    ToolExecutor,
    TurnMessage,
    TurnOutcome,
    TurnToolSpec,
    run_bounded_turn,
)

__all__ = [
    "run_session_turn",
    "specs_from_action_service",
    "specs_from_registry",
]


def specs_from_action_service(service: Any) -> tuple[TurnToolSpec, ...]:
    """Build runner specs backed by a ``SidekickActionService``."""

    def _make_executor(action_id: str) -> ToolExecutor:
        def _execute(params: Mapping[str, Any]) -> str:
            result = service.invoke(action_id, dict(params))
            if not result.ok:
                raise RuntimeError(result.error or f"action '{action_id}' failed")
            return json.dumps(
                {
                    "ok": bool(result.ok),
                    "value": result.value,
                    "error": result.error,
                },
                default=str,
                sort_keys=True,
            )

        return _execute

    return tuple(
        TurnToolSpec(
            name=desc.action_id,
            description=desc.summary,
            parameters_schema=dict(desc.params_schema),
            tier=AccessTier(str(desc.side_effects)),
            requires_confirmation=str(desc.side_effects) == "destructive",
            executor=_make_executor(desc.action_id),
        )
        for desc in service.list_actions()
    )


def specs_from_registry(
    registry: Any,
    *,
    mcp_pool: Any | None = None,
    access_mode: Any = None,
    allow_unconfirmed_mcp: Collection[str] = (),
) -> tuple[TurnToolSpec, ...]:
    """Build runner specs from a ``ToolRegistry``, MCP tools included.

    MCP-sourced tools (``_mcp_source`` set by ``ToolRegistry.refresh``)
    execute through ``mcp_pool.call_tool`` — the same validate/policy/
    approval/audit path as local tools in :func:`run_bounded_turn`.
    External MCP tools require confirmation by default unless their name
    is explicitly listed in ``allow_unconfirmed_mcp``. Without a pool
    they fail closed at execution time. When ``access_mode`` is given,
    tools are first filtered with ``allowed_tools_for_access_mode``.
    """
    if isinstance(allow_unconfirmed_mcp, (str, bytes)):
        raise TypeError(
            "allow_unconfirmed_mcp must be a collection of tool names, not str/bytes"
        )
    allowlisted = frozenset(allow_unconfirmed_mcp)
    if access_mode is not None:
        from shared.python.ai.access_policy import allowed_tools_for_access_mode

        selected = allowed_tools_for_access_mode(registry, access_mode)
    else:
        selected = registry.list_tools()

    async def _call_mcp(tool_name: str, params: dict[str, Any]) -> Any:
        from shared.python.ai.mcp.contracts import require_mcp_success

        if mcp_pool is None:
            raise RuntimeError(
                f"MCP tool '{tool_name}' requires an McpClientPool; "
                "refusing to execute without one"
            )
        return require_mcp_success(
            tool_name, await mcp_pool.call_tool(tool_name, params)
        )

    def _make_executor(tool_name: str, is_mcp: bool) -> ToolExecutor:
        def _execute(params: Mapping[str, Any]) -> Any:
            if is_mcp:
                return _call_mcp(tool_name, dict(params))
            result = registry.execute(tool_name, dict(params))
            if not result.success:
                raise RuntimeError(result.error or f"tool '{tool_name}' failed")
            return result.result

        return _execute

    specs: list[TurnToolSpec] = []
    for tool in selected:
        is_mcp = "_mcp_source" in getattr(tool, "__dict__", {})
        requires_confirmation = (
            tool.name not in allowlisted if is_mcp else bool(tool.requires_confirmation)
        )
        tier = (
            AccessTier.WRITE if (is_mcp or requires_confirmation) else AccessTier.READ
        )
        specs.append(
            TurnToolSpec(
                name=tool.name,
                description=tool.description,
                parameters_schema=tool.to_json_schema().get("parameters", {}),
                tier=tier,
                requires_confirmation=requires_confirmation,
                executor=_make_executor(tool.name, is_mcp),
            )
        )
    return tuple(specs)


async def run_session_turn(
    service: Any,
    session_id: str,
    goal: str,
    *,
    model: Any,
    tools: Any,
    max_turns: int = 5,
    max_tier: Any = "destructive",
    confirm: Any = None,
    audit: Any = None,
) -> TurnOutcome:
    """Run one bounded turn against a ``ChatServiceBase`` session (#6522)."""
    if not session_id or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    with service._lock:
        session = service._sessions.get(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found")
        initial = tuple(TurnMessage(msg.role, msg.content) for msg in session.messages)

    outcome = await run_bounded_turn(
        goal,
        model=model,
        tools=tools,
        max_turns=max_turns,
        max_tier=max_tier,
        confirm=confirm,
        audit=audit,
        initial_messages=initial,
    )
    with service._lock:
        session.add_message("user", goal)
        for msg in outcome.messages[len(initial) + 1 :]:
            if msg.role == "tool":
                session.add_message(
                    "tool", msg.content, metadata={"tool_name": msg.name or ""}
                )
        session.add_message("assistant", outcome.final_text)
        while len(session.messages) > service.MAX_MESSAGES_PER_SESSION:
            session.messages.pop(0)
        service._timestamps[session_id] = time.monotonic()
        service._persist_session(session_id)
    return outcome

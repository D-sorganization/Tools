"""Tool-spec adapters feeding the bounded turn runner (#6522).

Builds :class:`TurnToolSpec` sequences from the existing dispatch
paths — ``SidekickActionService`` actions and ``ToolRegistry`` tools
(with MCP-sourced tools routed to ``McpClientPool.call_tool``) — so
every surface shares the runner's validate/policy/approval/audit loop
instead of growing its own.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .turn_runner import AccessTier, ToolExecutor, TurnToolSpec

__all__ = [
    "specs_from_action_service",
    "specs_from_registry",
]


def specs_from_action_service(service: Any) -> tuple[TurnToolSpec, ...]:
    """Build runner specs backed by a ``SidekickActionService``."""

    def _make_executor(action_id: str) -> ToolExecutor:
        def _execute(params: Mapping[str, Any]) -> str:
            result = service.invoke(action_id, dict(params))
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
) -> tuple[TurnToolSpec, ...]:
    """Build runner specs from a ``ToolRegistry``, MCP tools included.

    MCP-sourced tools (``_mcp_source`` set by ``ToolRegistry.refresh``)
    execute through ``mcp_pool.call_tool`` — the same validate/policy/
    approval/audit path as local tools in :func:`run_bounded_turn`.
    Without a pool they fail closed at execution time. When
    ``access_mode`` is given, tools are first filtered with the existing
    ``allowed_tools_for_access_mode`` policy.
    """
    if access_mode is not None:
        from shared.python.ai.access_policy import allowed_tools_for_access_mode

        selected = allowed_tools_for_access_mode(registry, access_mode)
    else:
        selected = registry.list_tools()

    def _make_executor(tool_name: str, is_mcp: bool) -> ToolExecutor:
        def _execute(params: Mapping[str, Any]) -> Any:
            if is_mcp:
                if mcp_pool is None:
                    raise RuntimeError(
                        f"MCP tool '{tool_name}' requires an McpClientPool; "
                        "refusing to execute without one"
                    )
                return mcp_pool.call_tool(tool_name, dict(params))
            result = registry.execute(tool_name, dict(params))
            if not result.success:
                raise RuntimeError(result.error or f"tool '{tool_name}' failed")
            return result.result

        return _execute

    specs: list[TurnToolSpec] = []
    for tool in selected:
        is_mcp = "_mcp_source" in getattr(tool, "__dict__", {})
        tier = (
            AccessTier.WRITE
            if (is_mcp or tool.requires_confirmation)
            else AccessTier.READ
        )
        specs.append(
            TurnToolSpec(
                name=tool.name,
                description=tool.description,
                parameters_schema=tool.to_json_schema().get("parameters", {}),
                tier=tier,
                requires_confirmation=bool(tool.requires_confirmation),
                executor=_make_executor(tool.name, is_mcp),
            )
        )
    return tuple(specs)

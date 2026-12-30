"""One bounded, provider-agnostic turn runner (#6522).

Every chat surface used to grow its own model/tool loop (or none):
``AIAssistantPanel`` declared tools and relayed text only, consumers
looped without a cap or a confirmation check, and MCP tools were merged
as declarations whose handler raised. This module is the single loop:

    model -> validate -> access-tier policy -> approval -> execute ->
    result back to the model, with an audit record per tool call.

Adapters in ``turn_runner_adapters`` build specs from the existing
dispatch paths (Sidekick actions; registry tools with MCP routed to
``McpClientPool.call_tool``), so policy/audit live in one place.

Design contracts: **DbC** — ``max_turns`` hard-bounded; destructive or
confirmation-flagged tools never run without an approving ``confirm``
(fail closed). **LOD** — specs and a model callable only, no registry,
service, or Qt reach. **DRY** — reuses ``redact_secrets`` and the
``ChatAccessMode`` values. **Headless-safe** — no Qt imports; the sync
wrapper serves thread-based hosts with no event loop.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from shared.python.compatibility import StrEnum

from .action_audit import redact_secrets
from .planner import ToolCall
from .turn_schema_validation import validate_tool_params

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MAX_TURNS",
    "MAX_TURNS_HARD_CAP",
    "AccessTier",
    "ModelTurn",
    "ToolExecutor",
    "TurnAuditRecord",
    "TurnMessage",
    "TurnModel",
    "TurnOutcome",
    "TurnToolSpec",
    "run_bounded_turn",
    "run_bounded_turn_sync",
    "tier_ceiling_for_access_mode",
    "visible_tools",
]

DEFAULT_MAX_TURNS = 5
MAX_TURNS_HARD_CAP = 20

_TIER_ORDER: tuple[str, ...] = ("read", "write", "destructive")

# Decisions recorded on every audit trace entry.
DECISION_EXECUTED = "executed"
DECISION_EXECUTION_FAILED = "execution_failed"
DECISION_DENIED_ACCESS = "denied_access"
DECISION_DENIED_CONFIRMATION = "denied_confirmation"
DECISION_VALIDATION_FAILED = "validation_failed"
DECISION_UNKNOWN_TOOL = "unknown_tool"


class AccessTier(StrEnum):
    """Side-effect tier a tool may run at under a given access mode."""

    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"


def tier_ceiling_for_access_mode(
    access_mode: str | Enum | None,
) -> AccessTier | None:
    """Map a ``ChatAccessMode`` value (or tier name) to a tier ceiling.

    ``None`` is fail-closed: no tools are visible or executable. Unknown
    modes also fail closed rather than silently widening access.
    """
    if isinstance(access_mode, Enum):
        raw = str(access_mode.value)
    elif access_mode is None:
        return None
    else:
        raw = str(access_mode)
    normalized = raw.strip().lower()
    if normalized in _TIER_ORDER:
        return AccessTier(normalized)
    tier_name = {
        "read_only_diagnostics": "read",
        "agent_tools": "destructive",
    }.get(normalized)
    return AccessTier(tier_name) if tier_name is not None else None


@dataclass(frozen=True, slots=True)
class TurnMessage:
    """One message in the runner's provider-neutral transcript."""

    role: str
    content: str
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class ModelTurn:
    """One model response: optional text plus requested tool calls."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


ToolExecutor = Callable[[Mapping[str, Any]], Any]
"""Sync or async executor; awaitable results are awaited by the runner."""

ConfirmCallback = Callable[[str, Mapping[str, Any]], Any]
"""Approval gate: sync or async, returns truthy to allow execution."""


class TurnModel(Protocol):
    """Provider-agnostic model surface the runner drives."""

    def complete(
        self,
        messages: tuple[TurnMessage, ...],
        tools: tuple[TurnToolSpec, ...],
    ) -> ModelTurn | Awaitable[ModelTurn]: ...


@dataclass(frozen=True, slots=True)
class TurnToolSpec:
    """One executable tool declaration handed to the model."""

    name: str
    description: str
    parameters_schema: Mapping[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    tier: AccessTier | str = AccessTier.READ
    requires_confirmation: bool = False
    executor: ToolExecutor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("TurnToolSpec.name must be a non-empty string")
        object.__setattr__(self, "tier", AccessTier(str(self.tier)))
        if self.executor is None or not callable(self.executor):
            raise ValueError(f"TurnToolSpec {self.name!r} requires a callable executor")

    @property
    def tier_name(self) -> str:
        """Tier as its plain string value ("read"/"write"/"destructive")."""
        return self.tier.value if isinstance(self.tier, AccessTier) else str(self.tier)

    @property
    def needs_approval(self) -> bool:
        """Destructive tools always need approval; others opt in."""
        return self.tier_name == "destructive" or self.requires_confirmation


@dataclass(frozen=True, slots=True)
class TurnAuditRecord:
    """One audited tool-call decision (params already redacted)."""

    turn_index: int
    tool_name: str
    tier: str | None
    decision: str
    params: Mapping[str, Any] = field(default_factory=dict)
    detail: str = ""


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    """Final result of a bounded turn run."""

    status: str  # "completed" | "budget_exhausted"
    final_text: str
    turns_used: int
    trace: tuple[TurnAuditRecord, ...] = ()
    messages: tuple[TurnMessage, ...] = ()


def visible_tools(
    tools: Sequence[TurnToolSpec], max_tier: AccessTier | None
) -> tuple[TurnToolSpec, ...]:
    """Tools the model may see and call under ``max_tier`` (None = none)."""
    if max_tier is None:
        return ()
    ceiling = _TIER_ORDER.index(max_tier.value)
    return tuple(t for t in tools if _TIER_ORDER.index(t.tier_name) <= ceiling)


def _redact_detail(text: str) -> str:
    """Mask credential-shaped substrings in audit details and log lines."""
    return str(redact_secrets({"detail": text})["detail"])


def _validate_call(spec: TurnToolSpec, params: Any) -> str | None:
    return validate_tool_params(spec.name, params, spec.parameters_schema)


def _serialize_result(value: Any) -> str:
    """Render a tool result for the model without ever raising.

    The tool has already run here, so an unserializable result must not
    abort the turn and lose the audit record.
    """
    if isinstance(value, str):
        return value
    # Mixed key types cannot be sorted but are still valid JSON unsorted.
    for sort_keys in (True, False):
        try:
            return json.dumps(value, default=str, sort_keys=sort_keys)
        except Exception as exc:  # noqa: BLE001 - arbitrary __str__/__repr__
            logger.debug("tool result not JSON-serializable: %s", type(exc).__name__)
    try:
        return repr(value)
    except Exception:  # noqa: BLE001 - arbitrary __repr__
        return f"<unserializable {type(value).__name__} result>"


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _outcome_pair(
    turn_index: int,
    name: str,
    tier: str | None,
    decision: str,
    redacted: Mapping[str, Any],
    detail: str,
    tool_content: str,
) -> tuple[TurnAuditRecord, TurnMessage]:
    return (
        TurnAuditRecord(turn_index, name, tier, decision, redacted, detail),
        TurnMessage("tool", tool_content, name=name),
    )


async def _check_approval(
    spec: TurnToolSpec, params: dict[str, Any], confirm: ConfirmCallback | None
) -> tuple[bool, str]:
    if confirm is None:
        return False, f"tool '{spec.name}' requires confirmation"
    try:
        approved = bool(await _maybe_await(confirm(spec.name, params)))
    except Exception as exc:  # noqa: BLE001 - fail closed, audited
        safe_err = _redact_detail(str(exc))
        logger.warning("confirmation for %s failed closed: %s", spec.name, safe_err)
        return False, f"tool '{spec.name}' confirmation failed: {safe_err}"
    return (
        (True, "") if approved else (False, f"tool '{spec.name}' requires confirmation")
    )


async def _execute_spec(
    turn_index: int,
    spec: TurnToolSpec,
    params: dict[str, Any],
    redacted: Mapping[str, Any],
) -> tuple[TurnAuditRecord, TurnMessage]:
    try:
        result = await _maybe_await(spec.executor(params))  # type: ignore[misc]
    except Exception as exc:  # noqa: BLE001 - surfaced to model + audit
        safe_err = _redact_detail(str(exc))
        logger.warning("turn tool %s failed: %s", spec.name, safe_err)
        return _outcome_pair(
            turn_index,
            spec.name,
            spec.tier_name,
            DECISION_EXECUTION_FAILED,
            redacted,
            safe_err,
            f"Error: tool '{spec.name}' failed: {safe_err}",
        )
    return _outcome_pair(
        turn_index,
        spec.name,
        spec.tier_name,
        DECISION_EXECUTED,
        redacted,
        "",
        _serialize_result(result),
    )


async def _dispatch_call(
    turn_index: int,
    call: ToolCall,
    *,
    specs: Mapping[str, TurnToolSpec],
    visible: tuple[TurnToolSpec, ...],
    ceiling: AccessTier | None,
    confirm: ConfirmCallback | None,
) -> tuple[TurnAuditRecord, TurnMessage]:
    spec = specs.get(call.action_id)
    params = dict(call.params) if isinstance(call.params, Mapping) else {}
    redacted = redact_secrets(params)
    if spec is None:
        detail = f"unknown tool '{call.action_id}'"
        return _outcome_pair(
            turn_index,
            call.action_id,
            None,
            DECISION_UNKNOWN_TOOL,
            redacted,
            detail,
            f"Error: {detail}",
        )
    if spec not in visible:
        detail = (
            f"tool '{spec.name}' tier {spec.tier_name} exceeds access ceiling {ceiling}"
        )
        return _outcome_pair(
            turn_index,
            spec.name,
            spec.tier_name,
            DECISION_DENIED_ACCESS,
            redacted,
            detail,
            f"Error: access denied for tool '{spec.name}'",
        )
    if error := _validate_call(spec, call.params):
        safe_err = _redact_detail(error)
        return _outcome_pair(
            turn_index,
            spec.name,
            spec.tier_name,
            DECISION_VALIDATION_FAILED,
            redacted,
            safe_err,
            f"Error: {safe_err}",
        )
    if spec.needs_approval:
        approved, detail = await _check_approval(spec, params, confirm)
        if not approved:
            return _outcome_pair(
                turn_index,
                spec.name,
                spec.tier_name,
                DECISION_DENIED_CONFIRMATION,
                redacted,
                detail,
                f"Error: confirmation denied for '{spec.name}'",
            )
    return await _execute_spec(turn_index, spec, params, redacted)


async def run_bounded_turn(
    goal: str,
    *,
    model: TurnModel,
    tools: Sequence[TurnToolSpec],
    max_turns: int = DEFAULT_MAX_TURNS,
    max_tier: AccessTier | str | None = AccessTier.DESTRUCTIVE,
    confirm: ConfirmCallback | None = None,
    audit: Callable[[TurnAuditRecord], None] | None = None,
    initial_messages: Sequence[TurnMessage] = (),
) -> TurnOutcome:
    """Run model->validate->policy->approval->execute->result, capped.

    Preconditions: ``goal`` is a non-empty string, ``model`` implements
    :class:`TurnModel`, ``1 <= max_turns <= MAX_TURNS_HARD_CAP``.
    Postconditions: no tool executes above ``max_tier``, without passing
    validation, or (when approval is required) without ``confirm``
    approving it; every requested call produces exactly one audit record.
    """
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("goal must be a non-empty string")
    if isinstance(max_turns, bool) or not isinstance(max_turns, int):
        raise TypeError("max_turns must be an int")
    if not 1 <= max_turns <= MAX_TURNS_HARD_CAP:
        raise ValueError(f"max_turns must be between 1 and {MAX_TURNS_HARD_CAP}")
    # Fail closed: ``None``/unknown/no-repo modes yield no visible tools.
    ceiling = None if max_tier is None else tier_ceiling_for_access_mode(max_tier)
    specs = {t.name: t for t in tools}
    visible = visible_tools(tools, ceiling)
    trace: list[TurnAuditRecord] = []
    messages: list[TurnMessage] = [*initial_messages, TurnMessage("user", goal)]
    for turn_index in range(1, max_turns + 1):
        model_turn = await _maybe_await(model.complete(tuple(messages), visible))
        if not model_turn.tool_calls:
            messages.append(TurnMessage("assistant", model_turn.content))
            return TurnOutcome(
                "completed",
                model_turn.content,
                turn_index,
                tuple(trace),
                tuple(messages),
            )
        messages.append(TurnMessage("assistant", model_turn.content or ""))
        for call in model_turn.tool_calls:
            record, tool_msg = await _dispatch_call(
                turn_index,
                call,
                specs=specs,
                visible=visible,
                ceiling=ceiling,
                confirm=confirm,
            )
            trace.append(record)
            if audit is not None:
                audit(record)
            messages.append(tool_msg)
    return TurnOutcome(
        "budget_exhausted",
        "Turn budget exhausted.",
        max_turns,
        tuple(trace),
        tuple(messages),
    )


def run_bounded_turn_sync(goal: str, **kwargs: Any) -> TurnOutcome:
    """Synchronous wrapper for hosts without a running event loop.

    Raises ``RuntimeError`` if called from a thread with a running loop;
    async hosts must call :func:`run_bounded_turn` directly.
    """
    return asyncio.run(run_bounded_turn(goal, **kwargs))

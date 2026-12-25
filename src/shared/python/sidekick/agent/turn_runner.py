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


_INF = float("inf")


def _is_finite_float(value: float) -> bool:
    return abs(value) < _INF


_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: (
        not isinstance(v, bool)
        and (isinstance(v, int) or (isinstance(v, float) and _is_finite_float(v)))
    ),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, Mapping),
    "null": lambda v: v is None,
}


def _resolve_json_pointer(
    ref: str, root_schema: Mapping[str, Any]
) -> Mapping[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    node: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, Mapping) else None


def _validate_composed(
    tool_name: str,
    key: str,
    value: Any,
    prop: Mapping[str, Any],
    *,
    root_schema: Mapping[str, Any],
    seen_refs: frozenset[str],
) -> str | None:
    def _matches(branch: Mapping[str, Any]) -> bool:
        return (
            _validate_param(
                tool_name,
                key,
                value,
                branch,
                root_schema=root_schema,
                seen_refs=seen_refs,
            )
            is None
        )

    any_of = prop.get("anyOf")
    if isinstance(any_of, (list, tuple)):
        branches = [b for b in any_of if isinstance(b, Mapping)]
        if branches and not any(_matches(b) for b in branches):
            return f"tool '{tool_name}' param '{key}' does not match any allowed schema"
    one_of = prop.get("oneOf")
    if isinstance(one_of, (list, tuple)):
        branches = [b for b in one_of if isinstance(b, Mapping)]
        if branches and sum(_matches(b) for b in branches) != 1:
            return f"tool '{tool_name}' param '{key}' does not match exactly one schema"
    all_of = prop.get("allOf")
    if isinstance(all_of, (list, tuple)):
        for branch in all_of:
            if isinstance(branch, Mapping):
                if err := _validate_param(
                    tool_name,
                    key,
                    value,
                    branch,
                    root_schema=root_schema,
                    seen_refs=seen_refs,
                ):
                    return err
    return None


def _validate_scalar(
    tool_name: str, key: str, value: Any, prop: Mapping[str, Any]
) -> str | None:
    declared = prop.get("type")
    if declared is not None:
        allowed = (declared,) if isinstance(declared, str) else tuple(declared)
        if allowed and not any(
            (check := _TYPE_CHECKS.get(str(t))) is not None and check(value)
            for t in allowed
        ):
            if (
                "number" in allowed
                and isinstance(value, float)
                and not _is_finite_float(value)
            ):
                return f"tool '{tool_name}' param '{key}' must be finite"
            expected = "|".join(str(t) for t in allowed)
            return (
                f"tool '{tool_name}' param '{key}' expected {expected}, "
                f"got {type(value).__name__}"
            )
    enum_vals = prop.get("enum")
    if isinstance(enum_vals, (list, tuple)) and not any(
        type(value) is type(opt) and value == opt for opt in enum_vals
    ):
        return f"tool '{tool_name}' param '{key}' is not an allowed value"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        lo, hi = prop.get("minimum"), prop.get("maximum")
        ex_lo, ex_hi = prop.get("exclusiveMinimum"), prop.get("exclusiveMaximum")
        if (
            (lo is not None and value < lo)
            or (hi is not None and value > hi)
            or (ex_lo is not None and value <= ex_lo)
            or (ex_hi is not None and value >= ex_hi)
        ):
            return f"tool '{tool_name}' param '{key}' out of allowed range"
    return None


def _validate_param(
    tool_name: str,
    key: str,
    value: Any,
    prop: Mapping[str, Any],
    *,
    root_schema: Mapping[str, Any],
    seen_refs: frozenset[str] = frozenset(),
) -> str | None:
    ref = prop.get("$ref")
    if isinstance(ref, str) and ref not in seen_refs:
        target = _resolve_json_pointer(ref, root_schema)
        if target is not None:
            if err := _validate_param(
                tool_name,
                key,
                value,
                target,
                root_schema=root_schema,
                seen_refs=seen_refs | {ref},
            ):
                return err
    if err := _validate_composed(
        tool_name, key, value, prop, root_schema=root_schema, seen_refs=seen_refs
    ):
        return err
    if err := _validate_scalar(tool_name, key, value, prop):
        return err
    items_schema = prop.get("items")
    if isinstance(value, list) and isinstance(items_schema, Mapping):
        for idx, item in enumerate(value):
            if err := _validate_param(
                tool_name,
                f"{key}[{idx}]",
                item,
                items_schema,
                root_schema=root_schema,
            ):
                return err
    if isinstance(value, Mapping) and (
        isinstance(prop.get("properties"), Mapping) or prop.get("required")
    ):
        return _validate_object(
            tool_name,
            value,
            prop,
            root_schema=root_schema,
            prefix=f"{key}.",
        )
    return None


def _validate_object(
    tool_name: str,
    params: Mapping[str, Any],
    schema: Mapping[str, Any],
    *,
    root_schema: Mapping[str, Any],
    seen_refs: frozenset[str] = frozenset(),
    prefix: str = "",
) -> str | None:
    missing = sorted(set(schema.get("required") or ()) - set(params.keys()))
    if missing:
        names = ", ".join(f"{prefix}{m}" for m in missing)
        return f"tool '{tool_name}' missing required params: {names}"
    properties = schema.get("properties")
    if isinstance(properties, Mapping):
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(params.keys()) - set(properties.keys()))
            if unknown:
                names = ", ".join(f"{prefix}{u}" for u in unknown)
                return f"tool '{tool_name}' unexpected params: {names}"
        for key, value in params.items():
            prop = properties.get(key)
            if isinstance(prop, Mapping):
                if err := _validate_param(
                    tool_name,
                    f"{prefix}{key}",
                    value,
                    prop,
                    root_schema=root_schema,
                    seen_refs=seen_refs,
                ):
                    return err
    return None


def _validate_call(spec: TurnToolSpec, params: Any) -> str | None:
    if not isinstance(params, Mapping):
        return f"params for '{spec.name}' must be a mapping"
    schema = spec.parameters_schema
    return _validate_object(spec.name, params, schema, root_schema=schema)


def _serialize_result(value: Any) -> str:
    return (
        value
        if isinstance(value, str)
        else json.dumps(value, default=str, sort_keys=True)
    )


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

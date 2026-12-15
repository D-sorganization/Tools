"""Authorization-free CLI tool-call protocol & loop orchestrator (#5728, Epic #5727).

Reviewed by 4-Seat Expert Panel ``th_8820201930a3`` (Astra, Argon, Fable, Barb):
per-turn CSPRNG nonce envelope ``<sidekick_tool_call nonce="<hex>">{...}``, assistant-
only channel check, reflected tag neutralization + 2KB truncation, minified TS stubs,
bounded loop (``max_steps <= 5``) with 1 repair turn, capability probe, & secret scrub.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from shared.python.compatibility import StrEnum

from .planner import ToolCall

DEFAULT_MAX_GOAL_STEPS = 5
MAX_GOAL_REPAIRS = 1
MAX_TOOL_OUTPUT_BYTES = 2048
_NONCE_BYTES = 8
_LOOKALIKE_TAG_RE = re.compile(r"<\s*(/?)\s*sidekick_tool_call\b", re.IGNORECASE)
_VAULT_HANDLE_RE = re.compile(r"\$vault:([A-Za-z0-9_.-]{1,64})")
_SENSITIVE_ENV_MARKERS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PRIVATE_KEY",
    "CREDENTIAL",
)


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


_PINNED_CLI_VERSION_PREFIXES: dict[str, tuple[str, ...]] = {
    "claude": ("1.", "2.", "claude-code/"),
    "claude_code": ("1.", "2.", "claude-code/"),
    "codex": ("0.", "1.", "codex-cli/"),
    "codex_cli": ("0.", "1.", "codex-cli/"),
    "agy": ("0.", "1.", "2.", "antigravity/"),
    "gemini_cli": ("0.", "1.", "2.", "gemini-cli/", "antigravity/"),
}


class CliBridgeLoopStatus(StrEnum):
    COMPLETED = "completed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    REPAIR_EXHAUSTED = "repair_exhausted"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"


@dataclass(frozen=True, slots=True)
class ToolStubSpec:
    """Compact, authorization-free tool declaration for CLI prompt injection."""

    name: str
    description: str
    parameters_schema: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ToolStubSpec.name must be a non-empty string")
        if not isinstance(self.description, str):
            raise TypeError("ToolStubSpec.description must be a string")
        if not isinstance(self.parameters_schema, Mapping):
            raise TypeError("ToolStubSpec.parameters_schema must be a mapping")


@dataclass(frozen=True, slots=True)
class ParsedEnvelopeBatch:
    calls: tuple[ToolCall, ...]
    errors: tuple[str, ...]
    rejected_nonce_count: int = 0


@dataclass(frozen=True, slots=True)
class NeutralizedToolOutput:
    content: str
    truncated_bytes: int
    neutralized_tag_count: int


@dataclass(frozen=True, slots=True)
class CliCapabilityReport:
    provider: str
    version_string: str
    tools_supported: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class CliTurnResponse:
    assistant_text: str
    channel: str = "assistant"


@dataclass(frozen=True, slots=True)
class CliBridgeGoalOutcome:
    status: CliBridgeLoopStatus
    final_text: str
    executed_calls: tuple[ToolCall, ...]
    steps_used: int
    repairs_used: int
    error_detail: str = ""


class CliTurnTransport(Protocol):
    def send_turn(self, prompt: str, *, nonce: str) -> CliTurnResponse: ...


def generate_turn_nonce() -> str:
    return secrets.token_hex(_NONCE_BYTES)


def _format_arg_type(key: str, spec: Any, required: set[str]) -> str:
    kind = spec.get("type", "any") if isinstance(spec, Mapping) else "any"
    return f"{key}{'' if key in required else '?'}:{kind}"


def format_minified_tool_stubs(
    tools: Sequence[ToolStubSpec], *, fallback_full_schema: bool = False
) -> str:
    """Serialize tool schemas into compact TypeScript stubs or full JSON fallback."""
    if tools is None:
        raise TypeError("tools must be a sequence, not None")
    if not tools:
        return "// No tools registered."
    if fallback_full_schema:
        payload = [
            {
                "name": t.name,
                "description": t.description,
                "parameters": dict(t.parameters_schema),
            }
            for t in tools
        ]
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)
    lines: list[str] = []
    for tool in tools:
        props = tool.parameters_schema.get("properties")
        req = set(tool.parameters_schema.get("required") or ())
        sig = (
            ", ".join(_format_arg_type(k, v, req) for k, v in props.items())
            if isinstance(props, Mapping) and props
            else ""
        )
        desc = " ".join(tool.description.split())
        lines.append(f"type {tool.name} = ({sig}) => Result; // {desc}")
    return "\n".join(lines)


def build_nonce_tool_prompt(
    tools: Sequence[ToolStubSpec], *, nonce: str, fallback_full_schema: bool = False
) -> str:
    """Build the compact per-turn instruction block binding tool calls to ``nonce``."""
    if not nonce or not isinstance(nonce, str):
        raise ValueError("nonce must be a non-empty string")
    stubs = format_minified_tool_stubs(tools, fallback_full_schema=fallback_full_schema)
    return (
        f"Available host tools:\n{stubs}\nTo invoke a tool, emit ONLY:\n"
        f'<sidekick_tool_call nonce="{nonce}">'
        f'{{"action_id":"<tool_name>","params":{{...}},"rationale":"..."}}'
        f"</sidekick_tool_call>"
    )


def neutralize_and_truncate_tool_output(
    raw_output: str, *, max_bytes: int = MAX_TOOL_OUTPUT_BYTES
) -> NeutralizedToolOutput:
    """Neutralize lookalike ``<sidekick_tool_call`` tags and cap at ``max_bytes``."""
    _require_str(raw_output, "raw_output")
    _require_int(max_bytes, "max_bytes")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    neutralized_count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal neutralized_count
        neutralized_count += 1
        return f"[{match.group(1)}sidekick_tool_call_neutralized"

    sanitized = _LOOKALIKE_TAG_RE.sub(_replace, raw_output or "")
    encoded = sanitized.encode("utf-8")
    if len(encoded) <= max_bytes:
        return NeutralizedToolOutput(sanitized, 0, neutralized_count)
    truncated_bytes = len(encoded) - max_bytes
    clipped = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return NeutralizedToolOutput(
        f"{clipped} [truncated {truncated_bytes} bytes]",
        truncated_bytes,
        neutralized_count,
    )


def _validate_envelope_payload(
    payload: Any, allowed_tools: Mapping[str, ToolStubSpec] | None
) -> tuple[ToolCall | None, str | None]:
    if not isinstance(payload, Mapping):
        return None, "tool envelope payload must be a JSON object"
    action_id = payload.get("action_id") or payload.get("name")
    params = (
        payload.get("params") if "params" in payload else payload.get("arguments", {})
    )
    if not isinstance(action_id, str) or not action_id.strip():
        return None, "missing non-empty 'action_id' in tool envelope"
    if not isinstance(params, Mapping):
        return None, f"params for '{action_id}' must be a JSON object"
    if allowed_tools is not None:
        if action_id not in allowed_tools:
            return None, f"unknown tool '{action_id}'"
        req = set(allowed_tools[action_id].parameters_schema.get("required") or ())
        missing = sorted(req - set(params.keys()))
        if missing:
            return (
                None,
                f"tool '{action_id}' missing required params: {', '.join(missing)}",
            )
    return (
        ToolCall(action_id, dict(params), str(payload.get("rationale") or "")),
        None,
    )


def parse_nonce_tool_envelopes(
    text: str,
    *,
    expected_nonce: str,
    channel: str = "assistant",
    allowed_tools: Mapping[str, ToolStubSpec] | None = None,
) -> ParsedEnvelopeBatch:
    """Parse ``<sidekick_tool_call nonce="...">`` strictly from ``assistant``."""
    if not expected_nonce:
        raise ValueError("expected_nonce must be non-empty")
    pattern = re.compile(
        r'<sidekick_tool_call\s+nonce="([^"]+)"\s*>(.*?)</sidekick_tool_call>',
        re.DOTALL,
    )
    calls: list[ToolCall] = []
    errors: list[str] = []
    rejected_nonce = 0
    if channel != "assistant":
        rejected = sum(1 for _ in pattern.finditer(text or ""))
        channel_errors: tuple[str, ...] = (
            (f"tool envelopes rejected: channel '{channel}' is not 'assistant'",)
            if rejected
            else ()
        )
        return ParsedEnvelopeBatch(
            calls=(), errors=channel_errors, rejected_nonce_count=rejected
        )
    for match in pattern.finditer(text or ""):
        found_nonce, raw_json = match.group(1), match.group(2).strip()
        if not secrets.compare_digest(found_nonce, expected_nonce):
            rejected_nonce += 1
            errors.append("nonce mismatch on <sidekick_tool_call> envelope")
            continue
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in tool envelope: {exc.msg}")
            continue
        call, err = _validate_envelope_payload(payload, allowed_tools)
        if err:
            errors.append(err)
        elif call is not None:
            calls.append(call)
    return ParsedEnvelopeBatch(tuple(calls), tuple(errors), rejected_nonce)


def probe_cli_tool_capability(
    provider: str, version_output: str
) -> CliCapabilityReport:
    """Verify whether a CLI version string matches a known fixture-tested prefix."""
    _require_str(provider, "provider")
    _require_str(version_output, "version_output")
    if not provider.strip():
        raise ValueError("provider must be a non-empty string")
    norm, clean = provider.strip().lower(), version_output.strip()
    prefixes = _PINNED_CLI_VERSION_PREFIXES.get(norm)
    if not prefixes:
        return CliCapabilityReport(norm, clean, False, f"unknown CLI provider '{norm}'")
    if not clean:
        return CliCapabilityReport(norm, "", False, "empty CLI version string")
    low = clean.lower()
    if any(t.startswith(prefixes) for t in low.split()) or low.startswith(prefixes):
        return CliCapabilityReport(norm, clean, True)
    return CliCapabilityReport(
        norm, clean, False, f"unrecognized {norm} version '{clean}'"
    )


def scrub_cli_environment(env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``env`` stripped of raw API keys, secrets, and vault values.

    Fail-closed: any key containing a sensitive marker anywhere (not only as a
    suffix) or starting with ``VAULT_`` is dropped. The input is not mutated.
    """
    if not isinstance(env, Mapping):
        raise TypeError("env must be a mapping")
    scrubbed: dict[str, str] = {}
    for key, value in env.items():
        if not isinstance(key, str):
            raise TypeError("env keys must be strings")
        upper = key.upper()
        if upper.startswith("VAULT_"):
            continue
        if any(marker in upper for marker in _SENSITIVE_ENV_MARKERS):
            continue
        scrubbed[key] = value
    return scrubbed


def extract_vault_key_names(text: str) -> tuple[str, ...]:
    """Return deduplicated ``$vault:<KEY>`` key names for audit logs (never values)."""
    _require_str(text, "text")
    return tuple(dict.fromkeys(m.group(1) for m in _VAULT_HANDLE_RE.finditer(text)))


class FakeCliAdapter:
    """Deterministic fake CLI transport for contract and failure-mode testing."""

    def __init__(
        self,
        scripted_builders: Sequence[Callable[[str, str], CliTurnResponse]],
        *,
        provider: str = "claude",
        version_string: str = "claude-code/1.0.0",
    ) -> None:
        self._builders = list(scripted_builders)
        self.provider = provider
        self.version_string = version_string
        self.prompts_received: list[str] = []

    def send_turn(self, prompt: str, *, nonce: str) -> CliTurnResponse:
        self.prompts_received.append(prompt)
        if not self._builders:
            return CliTurnResponse(assistant_text="Done.", channel="assistant")
        return self._builders.pop(0)(prompt, nonce)


def validate_cli_goal_loop_bounds(max_steps: int, max_repairs: int) -> None:
    """Validate bounded CLI goal-loop step and repair limits."""
    _require_int(max_steps, "max_steps")
    _require_int(max_repairs, "max_repairs")
    if not 1 <= max_steps <= DEFAULT_MAX_GOAL_STEPS:
        raise ValueError(f"max_steps must be between 1 and {DEFAULT_MAX_GOAL_STEPS}")
    if not 0 <= max_repairs <= MAX_GOAL_REPAIRS:
        raise ValueError(f"max_repairs must be between 0 and {MAX_GOAL_REPAIRS}")


def run_bounded_cli_goal_loop(
    goal_prompt: str,
    *,
    transport: CliTurnTransport,
    tools: Sequence[ToolStubSpec],
    executor: Callable[[ToolCall], str],
    max_steps: int = DEFAULT_MAX_GOAL_STEPS,
    max_repairs: int = MAX_GOAL_REPAIRS,
) -> CliBridgeGoalOutcome:
    """Execute a host-orchestrated CLI goal loop with ``max_steps`` & 1 repair turn."""
    validate_cli_goal_loop_bounds(max_steps, max_repairs)
    tool_map = {t.name: t for t in tools}
    executed: list[ToolCall] = []
    repairs_used, rolling = 0, goal_prompt
    for step in range(1, max_steps + 1):
        nonce = generate_turn_nonce()
        hdr = build_nonce_tool_prompt(
            tools, nonce=nonce, fallback_full_schema=repairs_used > 0
        )
        turn = transport.send_turn(f"{hdr}\n\n{rolling}", nonce=nonce)
        batch = parse_nonce_tool_envelopes(
            turn.assistant_text,
            expected_nonce=nonce,
            channel=turn.channel,
            allowed_tools=tool_map,
        )
        if batch.errors:
            if repairs_used < max_repairs:
                repairs_used += 1
                err_str = "; ".join(batch.errors)
                rolling = f"{rolling}\n[Validation error: {err_str}. Repair once.]"
                continue
            return CliBridgeGoalOutcome(
                CliBridgeLoopStatus.REPAIR_EXHAUSTED,
                turn.assistant_text,
                tuple(executed),
                step,
                repairs_used,
                "; ".join(batch.errors),
            )
        if not batch.calls:
            return CliBridgeGoalOutcome(
                CliBridgeLoopStatus.COMPLETED,
                turn.assistant_text,
                tuple(executed),
                step,
                repairs_used,
            )
        obs = [
            f"Tool {c.action_id} result: "
            f"{neutralize_and_truncate_tool_output(executor(c)).content}"
            for c in batch.calls
        ]
        executed.extend(batch.calls)
        rolling = f"{rolling}\n" + "\n".join(obs)
    return CliBridgeGoalOutcome(
        CliBridgeLoopStatus.BUDGET_EXHAUSTED,
        "Goal step budget exhausted.",
        tuple(executed),
        max_steps,
        repairs_used,
        f"Exceeded max_steps={max_steps}",
    )


class AgenticAppHost(Protocol):
    """Authorization-free host control interface for simulation state and solvers."""

    def read_simulation_state(self, section: str = "all") -> Mapping[str, Any]: ...
    def mutate_parameter(self, name: str, value: Any) -> Mapping[str, Any]: ...
    def trigger_solver(self, mode: str = "steady") -> Mapping[str, Any]: ...
    def inspect_results(self, metric: str = "summary") -> Mapping[str, Any]: ...


def build_app_host_tool_stubs() -> tuple[ToolStubSpec, ...]:
    """Return canonical tool declarations for an ``AgenticAppHost``."""
    _str = {"type": "string"}
    return (
        ToolStubSpec(
            "read_simulation_state", "Read state.", {"properties": {"section": _str}}
        ),
        ToolStubSpec(
            "mutate_parameter",
            "Update parameter.",
            {
                "properties": {"name": _str, "value": {"type": "any"}},
                "required": ["name", "value"],
            },
        ),
        ToolStubSpec("trigger_solver", "Run solver.", {"properties": {"mode": _str}}),
        ToolStubSpec(
            "inspect_results", "Inspect metrics.", {"properties": {"metric": _str}}
        ),
    )


def dispatch_app_host_tool_call(host: AgenticAppHost, call: ToolCall) -> str:
    """Dispatch a validated ``ToolCall`` against ``host`` and serialize JSON."""
    p = call.params
    if call.action_id == "read_simulation_state":
        out = host.read_simulation_state(str(p.get("section", "all")))
    elif call.action_id == "mutate_parameter":
        if "name" not in p or not str(p["name"]).strip():
            raise ValueError("mutate_parameter requires a non-empty 'name' param")
        out = host.mutate_parameter(str(p["name"]), p.get("value"))
    elif call.action_id == "trigger_solver":
        out = host.trigger_solver(str(p.get("mode", "steady")))
    elif call.action_id == "inspect_results":
        out = host.inspect_results(str(p.get("metric", "summary")))
    else:
        raise ValueError(f"Unsupported AgenticAppHost action '{call.action_id}'")
    return json.dumps(dict(out), sort_keys=True)

"""Bounded provider-agnostic turn runner (#6522).

Scripted fake-model transcripts with golden tool traces. The runner is the
single model -> validate -> policy -> approval -> execute -> result-back
loop shared by ``AIAssistantPanel`` (via Sidekick action specs) and
``ChatServiceBase`` (via registry/MCP specs).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from sidekick.agent.action_service import (
    ActionDescriptor,
    ActionResult,
    SidekickActionService,
)
from sidekick.agent.planner import ToolCall
from sidekick.agent.turn_runner import (
    AccessTier,
    ModelTurn,
    TurnAuditRecord,
    TurnToolSpec,
    run_bounded_turn,
    tier_ceiling_for_access_mode,
)
from sidekick.agent.turn_runner_adapters import (
    specs_from_action_service,
    specs_from_registry,
)

pytestmark = pytest.mark.unit

_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
}


class _ScriptedModel:
    """Fake model: pops one scripted ModelTurn per call, records inputs."""

    def __init__(self, turns: Sequence[ModelTurn]) -> None:
        self._turns = list(turns)
        self.seen_tools: list[tuple[str, ...]] = []
        self.seen_messages: list[tuple[str, ...]] = []

    async def complete(self, messages: Any, tools: Any) -> ModelTurn:
        self.seen_tools.append(tuple(t.name for t in tools))
        self.seen_messages.append(tuple(f"{m.role}:{m.content}" for m in messages))
        if not self._turns:
            return ModelTurn(content="done")
        return self._turns.pop(0)


def _spec(
    name: str,
    *,
    tier: str = "read",
    requires_confirmation: bool = False,
    result: str = "ok-result",
    calls: list[dict[str, Any]] | None = None,
) -> TurnToolSpec:
    def _execute(params: Mapping[str, Any]) -> str:
        if calls is not None:
            calls.append(dict(params))
        return result

    return TurnToolSpec(
        name=name,
        description=f"tool {name}",
        parameters_schema=_SCHEMA,
        tier=tier,
        requires_confirmation=requires_confirmation,
        executor=_execute,
    )


def _trace(records: Sequence[TurnAuditRecord]) -> list[tuple[str, str]]:
    return [(r.tool_name, r.decision) for r in records]


@pytest.mark.asyncio
async def test_happy_path_executes_and_feeds_result_back() -> None:
    calls: list[dict[str, Any]] = []
    audit: list[TurnAuditRecord] = []
    model = _ScriptedModel(
        [
            ModelTurn(
                content="",
                tool_calls=(ToolCall("echo", {"value": 7}, "check"),),
            ),
            ModelTurn(content="final answer"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal",
        model=model,
        tools=(_spec("echo", calls=calls),),
        audit=audit.append,
    )
    assert outcome.status == "completed"
    assert outcome.final_text == "final answer"
    assert calls == [{"value": 7}]
    assert _trace(outcome.trace) == [("echo", "executed")]
    assert _trace(audit) == [("echo", "executed")]
    # The tool result was fed back to the model on the second turn.
    assert any("ok-result" in msg for msg in model.seen_messages[1])


@pytest.mark.asyncio
async def test_iteration_cap_bounds_the_loop() -> None:
    calls: list[dict[str, Any]] = []
    model = _ScriptedModel(
        [ModelTurn(tool_calls=(ToolCall("echo", {"value": 1}),))] * 50
    )
    outcome = await run_bounded_turn(
        "goal", model=model, tools=(_spec("echo", calls=calls),), max_turns=3
    )
    assert outcome.status == "budget_exhausted"
    assert outcome.turns_used == 3
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_access_tier_filtering_hides_and_denies_higher_tiers() -> None:
    write_calls: list[dict[str, Any]] = []
    audit: list[TurnAuditRecord] = []
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("delete", {"value": 1}),)),
            ModelTurn(content="understood"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal",
        model=model,
        tools=(
            _spec("read_it"),
            _spec("delete", tier="destructive", calls=write_calls),
        ),
        audit=audit.append,
        max_tier=AccessTier.READ,
    )
    assert model.seen_tools[0] == ("read_it",)
    assert write_calls == []
    assert _trace(outcome.trace) == [("delete", "denied_access")]


@pytest.mark.asyncio
async def test_confirmation_is_fail_closed_without_callback() -> None:
    calls: list[dict[str, Any]] = []
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("wipe", {"value": 1}),)),
            ModelTurn(content="cannot proceed"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal",
        model=model,
        tools=(_spec("wipe", tier="write", requires_confirmation=True, calls=calls),),
    )
    assert calls == []
    assert _trace(outcome.trace) == [("wipe", "denied_confirmation")]


@pytest.mark.asyncio
async def test_confirmation_callback_gates_execution() -> None:
    calls: list[dict[str, Any]] = []
    seen: list[tuple[str, dict[str, Any]]] = []

    async def _confirm(name: str, params: Mapping[str, Any]) -> bool:
        seen.append((name, dict(params)))
        return params.get("value") == 2

    model = _ScriptedModel(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall("wipe", {"value": 1}),
                    ToolCall("wipe", {"value": 2}),
                )
            ),
            ModelTurn(content="done"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal",
        model=model,
        tools=(_spec("wipe", tier="write", requires_confirmation=True, calls=calls),),
        confirm=_confirm,
    )
    assert seen == [("wipe", {"value": 1}), ("wipe", {"value": 2})]
    assert calls == [{"value": 2}]
    assert _trace(outcome.trace) == [
        ("wipe", "denied_confirmation"),
        ("wipe", "executed"),
    ]


@pytest.mark.asyncio
async def test_validation_failure_is_audited_not_executed() -> None:
    calls: list[dict[str, Any]] = []
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("echo", {}),)),
            ModelTurn(content="fixed"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal", model=model, tools=(_spec("echo", calls=calls),)
    )
    assert calls == []
    assert _trace(outcome.trace) == [("echo", "validation_failed")]
    assert any("missing" in msg for msg in model.seen_messages[1])


@pytest.mark.asyncio
async def test_unknown_tool_is_denied_not_executed() -> None:
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("ghost", {"value": 1}),)),
            ModelTurn(content="sorry"),
        ]
    )
    outcome = await run_bounded_turn("goal", model=model, tools=(_spec("echo"),))
    assert _trace(outcome.trace) == [("ghost", "unknown_tool")]


@pytest.mark.asyncio
async def test_audit_redacts_secret_params() -> None:
    audit: list[TurnAuditRecord] = []
    model = _ScriptedModel(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall(
                        "echo",
                        {"value": 1, "api_key": "hunter2"},  # noqa: S106  # pragma: allowlist secret
                    ),
                )
            ),
            ModelTurn(content="done"),
        ]
    )
    await run_bounded_turn(
        "goal", model=model, tools=(_spec("echo"),), audit=audit.append
    )
    assert audit[0].params["api_key"] == "***"


@pytest.mark.asyncio
async def test_audit_redacts_value_shaped_secrets_end_to_end() -> None:
    audit: list[TurnAuditRecord] = []
    jwt_val = (
        "eyJhbGciOiJIUzI1NiJ9"  # pragma: allowlist secret
        ".eyJzdWIiOiIxMjM0NTYifQ"
        ".TJVA95OrM7E2cBab30RMHrHDcEfxjoYZgeFONFh7HgQ"
    )
    sk_val = "sk-proj-e2eSyntheticSecret9911"  # pragma: allowlist secret
    params: dict[str, Any] = {
        "value": 1,
        "url": "https://h/?api_key=QSECRET&page=2",  # pragma: allowlist secret
        "dsn": "https://user:PASS99@host/path",  # pragma: allowlist secret
        "detail": f"jwt={jwt_val} key={sk_val}",
        "blob": b"Bearer bytesE2ESecret77",
    }
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("echo", params),)),
            ModelTurn(content="done"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal", model=model, tools=(_spec("echo"),), audit=audit.append
    )
    assert len(audit) == 1
    assert outcome.trace == tuple(audit)
    recorded = audit[0].params
    assert recorded["url"] == "https://h/?api_key=***&page=2"
    assert recorded["dsn"] == "https://user:***@host/path"
    assert recorded["detail"] == "jwt=*** key=***"
    assert recorded["blob"] == b"Bearer ***"
    serialized = repr(recorded)
    for raw in ("QSECRET", "PASS99", jwt_val, sk_val, "bytesE2ESecret77"):
        assert raw not in serialized


def test_tier_ceiling_mapping() -> None:
    assert tier_ceiling_for_access_mode("no_repo_access") is None
    assert tier_ceiling_for_access_mode("read_only_diagnostics") == AccessTier.READ
    assert tier_ceiling_for_access_mode("agent_tools") == AccessTier.DESTRUCTIVE
    assert tier_ceiling_for_access_mode("bogus") is None


class _EchoHandler:
    namespace = "probe"

    def describe(self) -> Sequence[ActionDescriptor]:
        return (
            ActionDescriptor(
                action_id="probe.echo",
                summary="Echo.",
                params_schema=_SCHEMA,
                side_effects="read",
                reversible=False,
            ),
            ActionDescriptor(
                action_id="probe.wipe",
                summary="Wipe.",
                params_schema=_SCHEMA,
                side_effects="destructive",
                reversible=False,
            ),
        )

    def invoke(self, action_id: str, params: Mapping[str, Any]) -> ActionResult:
        return ActionResult(ok=True, value={"ran": action_id, **dict(params)})


@pytest.mark.asyncio
async def test_action_service_specs_run_through_runner() -> None:
    service = SidekickActionService()
    service.register(_EchoHandler())
    specs = specs_from_action_service(service)
    by_name = {s.name: s for s in specs}
    assert by_name["probe.wipe"].tier == AccessTier.DESTRUCTIVE
    assert by_name["probe.wipe"].requires_confirmation is True

    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("probe.echo", {"value": 3}),)),
            ModelTurn(content="done"),
        ]
    )
    outcome = await run_bounded_turn("goal", model=model, tools=specs)
    assert outcome.status == "completed"
    assert any("probe.echo" in msg for msg in model.seen_messages[1])


class _FakeMcpPool:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, namespaced: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((namespaced, dict(args)))
        return {"echoed": args}


@pytest.mark.asyncio
async def test_registry_and_mcp_specs_share_the_runner_path() -> None:
    from shared.python.ai.tool_registry import Tool, ToolRegistry

    registry = ToolRegistry()
    registry.register_tool(
        Tool(
            name="local_echo",
            description="local",
            handler=lambda args: {"value": args.get("value")},
            parameters=[],
        )
    )
    pool = _FakeMcpPool()

    async def _refresh() -> list[dict[str, Any]]:
        return [
            {
                "namespaced_name": "srv:remote_echo",
                "description": "remote",
                "input_schema": _SCHEMA,
                "source": "mcp:srv",
            }
        ]

    pool.refresh_all = _refresh  # type: ignore[attr-defined]
    await registry.refresh(pool)
    specs = specs_from_registry(registry, mcp_pool=pool)
    by_name = {s.name: s for s in specs}
    assert by_name["srv:remote_echo"].tier == AccessTier.WRITE

    audit: list[TurnAuditRecord] = []
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("srv:remote_echo", {"value": 9}),)),
            ModelTurn(content="done"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal",
        model=model,
        tools=specs,
        confirm=lambda _name, _params: True,
        audit=audit.append,
    )
    assert outcome.status == "completed"
    assert pool.calls == [("srv:remote_echo", {"value": 9})]
    assert _trace(audit) == [("srv:remote_echo", "executed")]


@pytest.mark.asyncio
async def test_chat_tool_bridge_executes_mcp_through_pool() -> None:
    from shared.python.ai.tool_bridge import ChatToolBridge
    from shared.python.ai.tool_registry import ToolRegistry

    registry = ToolRegistry()
    pool = _FakeMcpPool()

    async def _refresh() -> list[dict[str, Any]]:
        return [
            {
                "namespaced_name": "srv:remote_echo",
                "description": "remote",
                "input_schema": _SCHEMA,
                "source": "mcp:srv",
            }
        ]

    pool.refresh_all = _refresh  # type: ignore[attr-defined]
    await registry.refresh(pool)
    unconfirmed = ChatToolBridge(registry=registry, mcp_pool=pool)
    denied = await unconfirmed.handle_tool_call("s1", "srv:remote_echo", {"value": 5})
    assert denied["success"] is False
    assert pool.calls == []

    denied_trace: list[TurnAuditRecord] = []
    await run_bounded_turn(
        "goal",
        model=_ScriptedModel(
            [
                ModelTurn(tool_calls=(ToolCall("srv:remote_echo", {"value": 5}),)),
                ModelTurn(content="done"),
            ]
        ),
        tools=specs_from_registry(registry, mcp_pool=pool),
        audit=denied_trace.append,
    )
    assert _trace(denied_trace) == [("srv:remote_echo", "denied_confirmation")]
    assert pool.calls == []

    async def _approve(*_args: Any) -> bool:
        return True

    bridge = ChatToolBridge(
        registry=registry, mcp_pool=pool, require_confirmation_callback=_approve
    )
    result = await bridge.handle_tool_call("s1", "srv:remote_echo", {"value": 5})
    assert result["success"] is True
    assert pool.calls == [("srv:remote_echo", {"value": 5})]


def test_panel_runs_bounded_sidekick_turn() -> None:
    """AIAssistantPanel delegates to the same runner (#6522)."""
    qt = pytest.importorskip("PyQt6.QtWidgets")
    app = qt.QApplication.instance() or qt.QApplication([])
    assert app is not None

    from shared.python.ai.access_policy import ChatAccessMode
    from shared.python.ai.gui.assistant_panel import AIAssistantPanel

    service = SidekickActionService()
    service.register(_EchoHandler())
    panel = AIAssistantPanel()
    panel.set_action_service(service)
    panel._access_mode = ChatAccessMode.AGENT_TOOLS

    class _SyncModel:
        def __init__(self, turns: Sequence[ModelTurn]) -> None:
            self._turns = list(turns)

        def complete(self, messages: Any, tools: Any) -> ModelTurn:
            return self._turns.pop(0) if self._turns else ModelTurn(content="done")

    model = _SyncModel(
        [
            ModelTurn(tool_calls=(ToolCall("probe.wipe", {"value": 1}),)),
            ModelTurn(tool_calls=(ToolCall("probe.echo", {"value": 2}),)),
            ModelTurn(content="finished"),
        ]
    )
    outcome = panel.run_bounded_sidekick_turn("goal", model=model)
    assert outcome.status == "completed"
    assert _trace(outcome.trace) == [
        ("probe.wipe", "denied_confirmation"),
        ("probe.echo", "executed"),
    ]


def test_panel_worker_thread_turn_adds_message_on_gui_thread() -> None:
    """Worker-thread turns must not mutate Qt widgets off the GUI thread."""
    import threading
    import time

    qt = pytest.importorskip("PyQt6.QtWidgets")
    core = pytest.importorskip("PyQt6.QtCore")
    app = qt.QApplication.instance() or qt.QApplication([])
    assert app is not None

    from shared.python.ai.access_policy import ChatAccessMode
    from shared.python.ai.gui.assistant_panel import AIAssistantPanel

    service = SidekickActionService()
    service.register(_EchoHandler())
    panel = AIAssistantPanel()
    panel.set_action_service(service)
    panel._access_mode = ChatAccessMode.AGENT_TOOLS

    added_on_gui_thread: list[bool] = []
    original = panel._add_system_message

    def _spy(text: str) -> None:
        added_on_gui_thread.append(core.QThread.currentThread() is panel.thread())
        original(text)

    panel._add_system_message = _spy  # type: ignore[method-assign]

    class _SyncModel:
        def complete(self, messages: Any, tools: Any) -> ModelTurn:
            return ModelTurn(content="done")

    errors: list[BaseException] = []

    def _run() -> None:
        try:
            panel.run_bounded_sidekick_turn("goal", model=_SyncModel())
        except BaseException as exc:  # noqa: BLE001 - asserted in main thread
            errors.append(exc)

    worker = threading.Thread(target=_run, name="panel-turn-worker")
    worker.start()
    deadline = time.monotonic() + 30.0
    while worker.is_alive() and time.monotonic() < deadline:
        app.processEvents()
        worker.join(timeout=0.01)
    app.processEvents()
    assert not worker.is_alive()
    assert errors == []
    assert added_on_gui_thread == [True]


@pytest.mark.asyncio
async def test_chat_service_base_runs_bounded_turn_into_session() -> None:
    from shared.python.chat.service_base import ChatServiceBase

    class _Svc(ChatServiceBase):
        async def stream_response(self, session_id: str) -> Any:
            yield "unused"  # pragma: no cover
            return

    svc = _Svc()
    session = svc.get_or_create_session(None)
    calls: list[dict[str, Any]] = []
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("echo", {"value": 4}),)),
            ModelTurn(content="final from service"),
        ]
    )
    outcome = await svc.run_bounded_turn(
        session.session_id,
        "do the thing",
        model=model,
        tools=(_spec("echo", calls=calls),),
    )
    assert outcome.final_text == "final from service"
    assert calls == [{"value": 4}]
    contents = [m.content for m in session.messages]
    assert any("ok-result" in c for c in contents)
    assert "final from service" in contents


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_max_turns", [True, False, 1.5, float("nan"), float("inf")]
)
async def test_run_bounded_turn_rejects_non_int_max_turns(bad_max_turns: Any) -> None:
    model = _ScriptedModel([ModelTurn(content="done")])
    with pytest.raises(TypeError, match="max_turns must be an int"):
        await run_bounded_turn(
            "goal", model=model, tools=(_spec("echo"),), max_turns=bad_max_turns
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_max_turns", [0, -1, 21])
async def test_run_bounded_turn_rejects_out_of_range_max_turns(
    bad_max_turns: int,
) -> None:
    model = _ScriptedModel([ModelTurn(content="done")])
    with pytest.raises(ValueError, match="max_turns must be between"):
        await run_bounded_turn(
            "goal", model=model, tools=(_spec("echo"),), max_turns=bad_max_turns
        )


@pytest.mark.asyncio
@pytest.mark.asyncio
@pytest.mark.parametrize("async_approver", [False, True])
async def test_raising_approver_fails_closed_with_audit(async_approver: bool) -> None:
    calls: list[dict[str, Any]] = []
    audit: list[TurnAuditRecord] = []

    def _raising_sync(name: str, params: Mapping[str, Any]) -> bool:
        raise RuntimeError("approver boom")

    async def _raising_async(name: str, params: Mapping[str, Any]) -> bool:
        raise RuntimeError("approver boom")

    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("wipe", {"value": 1}),)),
            ModelTurn(content="cannot proceed"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal",
        model=model,
        tools=(_spec("wipe", tier="write", requires_confirmation=True, calls=calls),),
        confirm=_raising_async if async_approver else _raising_sync,
        audit=audit.append,
    )
    assert calls == []
    assert _trace(outcome.trace) == [("wipe", "denied_confirmation")]
    assert _trace(audit) == [("wipe", "denied_confirmation")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_tier", [None, "", "   ", "unknown_mode", "no_repo_access"]
)
async def test_no_repo_or_unknown_max_tier_yields_no_tools(bad_tier: Any) -> None:
    calls: list[dict[str, Any]] = []
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("echo", {"value": 1}),)),
            ModelTurn(content="no tools"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal", model=model, tools=(_spec("echo", calls=calls),), max_tier=bad_tier
    )
    assert model.seen_tools[0] == ()
    assert calls == []
    assert _trace(outcome.trace) == [("echo", "denied_access")]


@pytest.mark.asyncio
async def test_chat_access_mode_enum_as_max_tier_yields_no_tools() -> None:
    from shared.python.ai.access_policy import ChatAccessMode

    calls: list[dict[str, Any]] = []
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("echo", {"value": 1}),)),
            ModelTurn(content="no tools"),
        ]
    )
    outcome = await run_bounded_turn(
        "goal",
        model=model,
        tools=(_spec("echo", calls=calls),),
        max_tier=ChatAccessMode.NO_REPO_ACCESS,
    )
    assert model.seen_tools[0] == ()
    assert calls == []
    assert _trace(outcome.trace) == [("echo", "denied_access")]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_goal", ["", "   "])
async def test_run_bounded_turn_rejects_blank_goal(bad_goal: str) -> None:
    model = _ScriptedModel([ModelTurn(content="done")])
    with pytest.raises(ValueError, match="goal must be a non-empty string"):
        await run_bounded_turn(bad_goal, model=model, tools=(_spec("echo"),))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("schema", "bad_params"),
    [
        (
            {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            {"path": 123},
        ),
        (
            {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
            {"count": True},
        ),
        (
            {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
            {"count": 1.5},
        ),
        (
            {
                "type": "object",
                "properties": {"ratio": {"type": "number"}},
                "required": ["ratio"],
            },
            {"ratio": False},
        ),
        (
            {
                "type": "object",
                "properties": {"ratio": {"type": "number"}},
                "required": ["ratio"],
            },
            {"ratio": float("nan")},
        ),
        (
            {
                "type": "object",
                "properties": {"ratio": {"type": "number"}},
                "required": ["ratio"],
            },
            {"ratio": float("inf")},
        ),
        (
            {
                "type": "object",
                "properties": {"ratio": {"type": "number"}},
                "required": ["ratio"],
            },
            {"ratio": float("-inf")},
        ),
        (
            {
                "type": "object",
                "properties": {
                    "temp": {"type": "number", "minimum": 0.0, "maximum": 100.0}
                },
                "required": ["temp"],
            },
            {"temp": -0.1},
        ),
        (
            {
                "type": "object",
                "properties": {
                    "temp": {"type": "number", "minimum": 0.0, "maximum": 100.0}
                },
                "required": ["temp"],
            },
            {"temp": 101.0},
        ),
        (
            {
                "type": "object",
                "properties": {"flag": {"type": "boolean"}},
                "required": ["flag"],
            },
            {"flag": 1},
        ),
        (
            {
                "type": "object",
                "properties": {"items": {"type": "array"}},
                "required": ["items"],
            },
            {"items": "not-a-list"},
        ),
        (
            {
                "type": "object",
                "properties": {"meta": {"type": "object"}},
                "required": ["meta"],
            },
            {"meta": [1, 2]},
        ),
        (
            {
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["fast", "safe"]}},
                "required": ["mode"],
            },
            {"mode": "unsafe"},
        ),
        (
            {
                "type": "object",
                "properties": {"choice": {"type": "integer", "enum": [1, 2]}},
                "required": ["choice"],
            },
            {"choice": True},
        ),
        (
            {
                "type": "object",
                "properties": {"opt": {"type": ["string", "null"]}},
                "required": ["opt"],
            },
            {"opt": 42},
        ),
        (
            {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            {"path": "ok.txt", "extra": "unexpected"},
        ),
    ],
)
async def test_validate_call_rejects_bad_types_ranges_and_enums(
    schema: dict[str, Any], bad_params: dict[str, Any]
) -> None:
    calls: list[dict[str, Any]] = []

    def _exec(p: Mapping[str, Any]) -> str:
        calls.append(dict(p))
        return "ran"

    spec = TurnToolSpec(
        name="strict_tool",
        description="strictly typed",
        parameters_schema=schema,
        tier="read",
        executor=_exec,
    )
    model = _ScriptedModel(
        [
            ModelTurn(tool_calls=(ToolCall("strict_tool", bad_params),)),
            ModelTurn(content="recovered"),
        ]
    )
    outcome = await run_bounded_turn("goal", model=model, tools=(spec,))
    assert calls == []
    assert _trace(outcome.trace) == [("strict_tool", "validation_failed")]


@pytest.mark.asyncio
async def test_mcp_tool_confirmation_default_and_allowlist() -> None:
    from shared.python.ai.tool_registry import Tool, ToolParameter, ToolRegistry

    registry = ToolRegistry()
    # Simulate an MCP tool registered with requires_confirmation=False directly.
    delete_tool = Tool(
        name="x:delete_file",
        description="delete",
        handler=lambda **_kw: None,
        parameters=[ToolParameter(name="path", description="path", type="string")],
        requires_confirmation=False,
    )
    delete_tool.__dict__["_mcp_source"] = "mcp:x"
    safe_tool = Tool(
        name="x:read_status",
        description="read",
        handler=lambda **_kw: None,
        parameters=[ToolParameter(name="path", description="path", type="string")],
        requires_confirmation=False,
    )
    safe_tool.__dict__["_mcp_source"] = "mcp:x"
    registry.register_tool(delete_tool)
    registry.register_tool(safe_tool)
    pool = _FakeMcpPool()

    # Without allowlist: unconfirmed MCP tool fails closed; bad arg type fails.
    default_specs = specs_from_registry(registry, mcp_pool=pool)
    outcome = await run_bounded_turn(
        "goal",
        model=_ScriptedModel(
            [
                ModelTurn(
                    tool_calls=(
                        ToolCall("x:delete_file", {"path": 123}),
                        ToolCall("x:delete_file", {"path": "/tmp/a"}),
                    )
                ),
                ModelTurn(content="done"),
            ]
        ),
        tools=default_specs,
    )
    assert pool.calls == []
    assert _trace(outcome.trace) == [
        ("x:delete_file", "validation_failed"),
        ("x:delete_file", "denied_confirmation"),
    ]

    # With explicit allowlist: only the allowlisted MCP tool runs without confirm.
    allowlisted_specs = specs_from_registry(
        registry,
        mcp_pool=pool,
        allow_unconfirmed_mcp=("x:read_status",),
    )
    outcome2 = await run_bounded_turn(
        "goal",
        model=_ScriptedModel(
            [
                ModelTurn(
                    tool_calls=(
                        ToolCall("x:read_status", {"path": "ok"}),
                        ToolCall("x:delete_file", {"path": "/tmp/a"}),
                    )
                ),
                ModelTurn(content="done"),
            ]
        ),
        tools=allowlisted_specs,
    )
    assert pool.calls == [("x:read_status", {"path": "ok"})]
    assert _trace(outcome2.trace) == [
        ("x:read_status", "executed"),
        ("x:delete_file", "denied_confirmation"),
    ]

    with pytest.raises(TypeError, match="allow_unconfirmed_mcp"):
        specs_from_registry(
            registry, mcp_pool=pool, allow_unconfirmed_mcp="x:read_status"
        )


@pytest.mark.asyncio
async def test_execution_and_confirmation_failures_redact_secrets_in_audit_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_msg = (
        "GET https://h/?api_key=QSECRET "  # pragma: allowlist secret
        "Authorization: Bearer bearerTok99xyz"
    )

    def _boom(_params: Mapping[str, Any]) -> Any:
        raise RuntimeError(secret_msg)

    def _bad_confirm(_name: str, _params: Mapping[str, Any]) -> bool:
        raise RuntimeError(secret_msg)

    exec_spec = TurnToolSpec(
        name="flaky",
        description="raises",
        parameters_schema=_SCHEMA,
        tier="read",
        executor=_boom,
    )
    confirm_spec = TurnToolSpec(
        name="gated",
        description="needs approval",
        parameters_schema=_SCHEMA,
        tier="write",
        requires_confirmation=True,
        executor=lambda _p: "ok",
    )
    audit: list[TurnAuditRecord] = []
    model = _ScriptedModel(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall("flaky", {"value": 1}),
                    ToolCall("gated", {"value": 2}),
                )
            ),
            ModelTurn(content="handled"),
        ]
    )
    with caplog.at_level("WARNING"):
        outcome = await run_bounded_turn(
            "goal",
            model=model,
            tools=(exec_spec, confirm_spec),
            confirm=_bad_confirm,
            audit=audit.append,
        )

    assert _trace(outcome.trace) == [
        ("flaky", "execution_failed"),
        ("gated", "denied_confirmation"),
    ]
    for record in audit:
        assert "QSECRET" not in record.detail
        assert "bearerTok99xyz" not in record.detail
        assert "api_key=***" in record.detail
        assert "Bearer ***" in record.detail
    assert "api_key=***" in caplog.text
    assert "Bearer ***" in caplog.text
    assert "QSECRET" not in caplog.text
    assert "bearerTok99xyz" not in caplog.text
    assert all("QSECRET" not in msg for msg in model.seen_messages[1])
    assert all("bearerTok99xyz" not in msg for msg in model.seen_messages[1])


@pytest.mark.asyncio
async def test_validate_call_accepts_valid_typed_union_enum_and_range_params() -> None:
    schema = {
        "type": "object",
        "properties": {
            "opt": {"type": ["string", "null"]},
            "temp": {"type": "number", "minimum": 0.0, "maximum": 100.0},
            "mode": {"type": "string", "enum": ["fast", "safe"]},
        },
        "required": ["opt", "temp", "mode"],
        "additionalProperties": False,
    }
    calls: list[dict[str, Any]] = []

    def _exec(p: Mapping[str, Any]) -> str:
        calls.append(dict(p))
        return "ok"

    spec = TurnToolSpec(
        name="strict_ok",
        description="validates ok",
        parameters_schema=schema,
        tier="read",
        executor=_exec,
    )
    model = _ScriptedModel(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall("strict_ok", {"opt": None, "temp": 0.0, "mode": "safe"}),
                    ToolCall("strict_ok", {"opt": "hi", "temp": 100, "mode": "fast"}),
                )
            ),
            ModelTurn(content="done"),
        ]
    )
    outcome = await run_bounded_turn("goal", model=model, tools=(spec,))
    assert len(calls) == 2
    assert _trace(outcome.trace) == [
        ("strict_ok", "executed"),
        ("strict_ok", "executed"),
    ]


@pytest.mark.asyncio
async def test_mcp_refresh_to_runner_preserves_anyof_union_ref_and_rich_schemas() -> (
    None
):
    """MCP schemas with anyOf, type lists, $ref, enum, items, bounds, nested objects."""
    from shared.python.ai.tool_registry import ToolRegistry

    mcp_entries: list[dict[str, Any]] = [
        {
            "namespaced_name": "srv:query",
            "description": "Query with anyOf, nullable list type, and $ref",
            "input_schema": {
                "type": "object",
                "properties": {
                    "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "name": {"type": ["string", "null"]},
                    "payload": {"$ref": "#/$defs/X"},
                    "mode": {"type": "string", "enum": ["fast", "safe"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "weight": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                },
                "$defs": {
                    "X": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}},
                        "required": ["a"],
                    }
                },
            },
            "source": "mcp:srv",
        },
        {
            "namespaced_name": "srv:unbundled_ref",
            "description": "Tool with external or omitted $defs ref",
            "input_schema": {
                "type": "object",
                "properties": {"payload": {"$ref": "#/$defs/ExternalOnly"}},
                "required": ["payload"],
            },
            "source": "mcp:srv",
        },
    ]

    pool = _FakeMcpPool()

    async def _refresh() -> list[dict[str, Any]]:
        return list(mcp_entries)

    pool.refresh_all = _refresh  # type: ignore[attr-defined]
    registry = ToolRegistry()
    await registry.refresh(pool)

    specs = specs_from_registry(registry, mcp_pool=pool)
    by_name = {s.name: s for s in specs}
    assert by_name["srv:query"].parameters_schema["properties"]["name"]["type"] == [
        "string",
        "null",
    ]

    # Valid calls for all three previously broken patterns + rich constraints.
    valid_calls = (
        ToolCall("srv:query", {"limit": 5}),
        ToolCall("srv:query", {"limit": None, "name": "a"}),
        ToolCall("srv:query", {"name": None, "payload": {"a": 1}}),
        ToolCall(
            "srv:query",
            {"mode": "safe", "tags": ["x", "y"], "weight": 2.5},
        ),
        ToolCall("srv:unbundled_ref", {"payload": {"a": 1}}),
    )
    valid_outcome = await run_bounded_turn(
        "goal",
        model=_ScriptedModel([ModelTurn(tool_calls=valid_calls), ModelTurn("done")]),
        tools=specs,
        confirm=lambda _name, _params: True,
    )
    assert _trace(valid_outcome.trace) == [
        ("srv:query", "executed"),
        ("srv:query", "executed"),
        ("srv:query", "executed"),
        ("srv:query", "executed"),
        ("srv:unbundled_ref", "executed"),
    ]
    assert len(pool.calls) == 5

    # Invalid calls must be rejected (bool, NaN, inf, out-of-range, wrong types).
    invalid_calls = (
        ToolCall("srv:query", {"limit": "five"}),
        ToolCall("srv:query", {"limit": True}),
        ToolCall("srv:query", {"name": 123}),
        ToolCall("srv:query", {"payload": {"a": True}}),
        ToolCall("srv:query", {"payload": "not-an-object"}),
        ToolCall("srv:query", {"mode": "turbo"}),
        ToolCall("srv:query", {"tags": ["ok", 42]}),
        ToolCall("srv:query", {"weight": float("nan")}),
        ToolCall("srv:query", {"weight": float("inf")}),
        ToolCall("srv:query", {"weight": 11.0}),
    )
    invalid_outcome = await run_bounded_turn(
        "goal",
        model=_ScriptedModel([ModelTurn(tool_calls=invalid_calls), ModelTurn("done")]),
        tools=specs,
        confirm=lambda _name, _params: True,
    )
    assert _trace(invalid_outcome.trace) == [
        ("srv:query", "validation_failed") for _ in invalid_calls
    ]
    assert len(pool.calls) == 5

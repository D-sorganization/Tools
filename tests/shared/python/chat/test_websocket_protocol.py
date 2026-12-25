"""Focused contract tests for the canonical chat WebSocket protocol."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from chat.websocket_protocol import (
    ChatWebSocketState,
    DisconnectLogConfig,
    run_chat_websocket_protocol,
)
from starlette.websockets import WebSocketDisconnect

pytestmark = [pytest.mark.anyio, pytest.mark.unit]


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


class _Session:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id


class _ChatService:
    def __init__(self) -> None:
        self.sessions: list[str | None] = []
        self.added: list[tuple[str, str, str | None]] = []

    def get_or_create_session(self, session_id: str | None) -> _Session:
        self.sessions.append(session_id)
        return _Session(session_id or f"new-{len(self.sessions)}")

    def get_session_history(self, session_id: str) -> list[dict[str, str]]:
        return [{"role": "user", "content": session_id}]

    def add_user_message(
        self,
        session_id: str,
        message: str,
        app_context: str | None,
    ) -> None:
        self.added.append((session_id, message, app_context))

    async def stream_response(self, _session_id: str) -> AsyncIterator[str]:
        yield "reply"


class _FakeWebSocket:
    def __init__(
        self,
        service: _ChatService,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        self.app = SimpleNamespace(
            state=SimpleNamespace(chat_service=service, terminal_runtime=object())
        )
        self.messages = list(messages or [])
        self.accepted = False
        self.sent: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def receive_json(self) -> dict[str, Any]:
        if not self.messages:
            raise WebSocketDisconnect(code=1000)
        return self.messages.pop(0)

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)


async def test_authorization_hook_can_reject_before_accept() -> None:
    service = _ChatService()
    websocket = _FakeWebSocket(service)

    await run_chat_websocket_protocol(
        websocket,
        authorize_fn=lambda _websocket: False,
    )

    assert websocket.accepted is False
    assert websocket.sent == []
    assert service.sessions == []


async def test_before_send_and_context_hooks_preserve_host_behavior() -> None:
    service = _ChatService()
    websocket = _FakeWebSocket(
        service,
        [
            {
                "action": "send",
                "message": " hello ",
                "app_context": "portable",
                "engine_context": "host-engine",
            }
        ],
    )
    observed: list[str] = []

    async def before_send(session: _Session) -> None:
        observed.append(session.session_id)

    await run_chat_websocket_protocol(
        websocket,
        "session-1",
        before_send=before_send,
    )

    assert observed == ["session-1"]
    assert service.added == [("session-1", "hello", "host-engine")]
    assert websocket.sent[-2:] == [
        {"type": "chunk", "content": "reply"},
        {"type": "complete", "session_id": "session-1"},
    ]


async def test_custom_action_handler_receives_mutable_session_state() -> None:
    service = _ChatService()
    websocket = _FakeWebSocket(service, [{"action": "custom"}])
    observed: list[tuple[str, str]] = []

    async def handle_custom(
        target: _FakeWebSocket,
        message: dict[str, Any],
        state: ChatWebSocketState,
    ) -> None:
        observed.append((message["action"], state.session_id))
        await target.send_json({"type": "custom_complete"})

    await run_chat_websocket_protocol(
        websocket,
        "session-1",
        action_handlers={"custom": handle_custom},
    )

    assert observed == [("custom", "session-1")]
    assert websocket.sent[-1] == {"type": "custom_complete"}


async def test_session_info_extra_preserves_router_capabilities() -> None:
    service = _ChatService()
    websocket = _FakeWebSocket(service)

    await run_chat_websocket_protocol(
        websocket,
        "session-1",
        session_info_extra=lambda target, _state: {
            "capabilities": {
                "terminal_runtime": target.app.state.terminal_runtime is not None
            }
        },
    )

    assert websocket.sent[0] == {
        "type": "session_info",
        "session_id": "session-1",
        "capabilities": {"terminal_runtime": True},
    }


async def test_disconnect_logging_can_hash_sensitive_session_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sensitive_session_id = "customer-session-raw-secret"
    service = _ChatService()
    websocket = _FakeWebSocket(service)
    protocol_logger = logging.getLogger("test.chat.websocket_protocol")
    caplog.set_level(logging.DEBUG, logger=protocol_logger.name)

    await run_chat_websocket_protocol(
        websocket,
        sensitive_session_id,
        log=protocol_logger,
        disconnect_log=DisconnectLogConfig(
            message="Disconnected: session_token=%s",
            args_fn=lambda _session_id: ("stable-hash-token",),
        ),
    )

    assert "stable-hash-token" in caplog.text
    assert sensitive_session_id not in caplog.text


class _ApprovalService(_ChatService):
    async def stream_response(self, _session_id):
        yield {
            "type": "approval",
            "call_id": "call-1",
            "tool": "write_file",
            "arguments": {"password": "secret"},  # pragma: allowlist secret
            "state": "locked",
        }
        yield {"type": "complete"}


async def test_approval_without_authenticated_store_fails_closed():
    websocket = _FakeWebSocket(
        _ApprovalService(), [{"action": "send", "message": "go"}]
    )
    await run_chat_websocket_protocol(websocket, "session-1")
    assert not any(frame["type"] == "complete" for frame in websocket.sent)
    assert websocket.sent[-1]["type"] == "error"


async def test_pending_approval_replays_only_to_owner_and_blocks_new_send():
    from chat.turn_wire import WireStore

    service, store = _ApprovalService(), WireStore()
    first = _FakeWebSocket(service, [{"action": "send", "message": "go"}])
    await run_chat_websocket_protocol(
        first, "session-1", wire_store=store, authorize_fn=lambda _: "owner"
    )
    pending = first.sent[-1]
    assert pending["type"] == "approval" and pending["version"] == 1
    assert pending["arguments"]["password"] == "***"  # pragma: allowlist secret
    assert not any(frame["type"] == "complete" for frame in first.sent)
    second = _FakeWebSocket(
        service, [{"action": "history"}, {"action": "send", "message": "again"}]
    )
    await run_chat_websocket_protocol(
        second, "session-1", wire_store=store, authorize_fn=lambda _: "owner"
    )
    assert second.sent[0]["pending_calls"] == [pending]
    assert second.sent[1]["pending_calls"] == [pending]
    assert second.sent[-1]["type"] == "error"
    assert len(service.added) == 1
    thief = _FakeWebSocket(service)
    await run_chat_websocket_protocol(
        thief, "session-1", wire_store=store, authorize_fn=lambda _: "other-owner"
    )
    assert all("pending_calls" not in frame for frame in thief.sent)


@pytest.mark.parametrize("terminal", [False, True])
async def test_duplicate_decision_is_delivered_once_and_completion_waits(terminal):
    from chat.turn_wire import WireStore

    service, store = _ApprovalService(), WireStore()
    first = _FakeWebSocket(service, [{"action": "send", "message": "go"}])
    await run_chat_websocket_protocol(
        first, "session-1", wire_store=store, authorize_fn=lambda _: "owner"
    )
    pending = first.sent[-1]
    response = {
        key: pending[key] for key in ("version", "session_id", "turn_id", "call_id")
    }
    response.update(action="approval_response", approved=True)
    observed = []

    async def accept(decision, _state):
        observed.append(decision)
        frames = [{"type": "complete"}]
        if terminal:
            frames.insert(
                0,
                {
                    "type": "tool_result",
                    "call_id": "call-1",
                    "state": "completed",
                    "result": {"ok": True},
                },
            )
        return frames

    second = _FakeWebSocket(service, [response, response])
    await run_chat_websocket_protocol(
        second,
        "session-1",
        wire_store=store,
        authorize_fn=lambda _: "owner",
        approval_handler=accept,
    )
    assert len(observed) == 1
    assert sum(frame["type"] == "complete" for frame in second.sent) == 1
    results = [frame for frame in second.sent if frame["type"] == "tool_result"]
    assert [frame["state"] for frame in results] == [
        "completed" if terminal else "error"
    ]


_OWNER = {"authorize_fn": lambda _: "owner"}


class _FlakyService(_ChatService):
    """Fail the first stream, optionally after publishing a running call."""

    def __init__(self, failure: BaseException | None, *, running: bool) -> None:
        super().__init__()
        self.failure, self.running, self.streams = failure, running, 0

    async def stream_response(self, _session_id):
        self.streams += 1
        if self.streams > 1:
            yield "reply"
            return
        if self.running:
            yield {
                "type": "tool_call",
                "call_id": "call-1",
                "tool": "read_file",
                "arguments": {},
                "state": "running",
            }
        if self.failure is not None:
            raise self.failure


@pytest.mark.parametrize("running", [False, True])
@pytest.mark.parametrize(
    "failure", [RuntimeError("boom"), WebSocketDisconnect(code=1001), None]
)
async def test_interrupted_stream_does_not_brick_the_session(failure, running):
    from chat.turn_wire import WireStore

    service, store = _FlakyService(failure, running=running), WireStore()
    send = {"action": "send", "message": "go"}
    await run_chat_websocket_protocol(
        _FakeWebSocket(service, [send]), "session-1", wire_store=store, **_OWNER
    )
    second = _FakeWebSocket(service, [send, {"action": "new_session"}])
    await run_chat_websocket_protocol(second, "session-1", wire_store=store, **_OWNER)

    assert second.sent[0]["pending_calls"] == []
    assert [frame["type"] for frame in second.sent[1:]] == [
        "chunk",
        "complete",
        "session_created",
    ]


@pytest.mark.parametrize("handler_kind", ["missing", "raises"])
async def test_consumed_decision_without_result_ends_the_turn(handler_kind):
    from chat.turn_wire import WireStore

    async def explode(_decision, _state):
        raise RuntimeError("boom")

    service, store = _ApprovalService(), WireStore()
    first = _FakeWebSocket(service, [{"action": "send", "message": "go"}])
    await run_chat_websocket_protocol(first, "session-1", wire_store=store, **_OWNER)
    pending = first.sent[-1]
    response = {
        key: pending[key] for key in ("version", "session_id", "turn_id", "call_id")
    }
    response.update(action="approval_response", approved=False)
    second = _FakeWebSocket(service, [response, {"action": "new_session"}])
    await run_chat_websocket_protocol(
        second,
        "session-1",
        wire_store=store,
        approval_handler=explode if handler_kind == "raises" else None,
        **_OWNER,
    )

    kinds = [frame["type"] for frame in second.sent[2:]]
    expected = ["tool_result", "complete", "session_created"]
    if handler_kind == "raises":
        expected.insert(0, "error")
    assert kinds == expected
    assert (
        next(f for f in second.sent if f["type"] == "tool_result")["state"] == "error"
    )


class _ApprovalThenReplyService(_ChatService):
    """First stream requests one approval; later streams answer normally."""

    def __init__(self) -> None:
        super().__init__()
        self.streams = 0

    async def stream_response(self, _session_id):
        self.streams += 1
        if self.streams == 1:
            yield {
                "type": "approval",
                "call_id": "call-1",
                "tool": "write_file",
                "arguments": {},
                "state": "locked",
            }
            yield {"type": "complete"}
            return
        yield "reply"


@pytest.mark.parametrize("trailing_invalid", [False, True])
async def test_approval_callback_opening_a_call_does_not_brick_the_session(
    trailing_invalid,
):
    from chat.turn_wire import WireStore

    service, store = _ApprovalThenReplyService(), WireStore()
    first = _FakeWebSocket(service, [{"action": "send", "message": "go"}])
    await run_chat_websocket_protocol(first, "session-1", wire_store=store, **_OWNER)
    pending = first.sent[-1]
    assert pending["type"] == "approval"

    async def open_another(decision, _state):
        frames = [
            {
                "type": "tool_result",
                "call_id": decision["call_id"],
                "state": "completed",
                "result": {"ok": True},
            },
            {
                "type": "tool_call",
                "call_id": "call-3",
                "tool": "read_file",
                "arguments": {},
                "state": "running",
            },
        ]
        if trailing_invalid:
            frames.append(
                {
                    "type": "tool_result",
                    "call_id": "call-3",
                    "state": "bogus",
                    "result": {},
                }
            )
        return frames

    response = {
        key: pending[key] for key in ("version", "session_id", "turn_id", "call_id")
    }
    response.update(action="approval_response", approved=True)
    second = _FakeWebSocket(service, [response, {"action": "send", "message": "again"}])
    await run_chat_websocket_protocol(
        second,
        "session-1",
        wire_store=store,
        approval_handler=open_another,
        **_OWNER,
    )

    assert second.sent[-2] == {"type": "chunk", "content": "reply"}
    assert second.sent[-1]["type"] == "complete"
    assert second.sent[-1]["session_id"] == "session-1"


def test_golden_wire_lifecycle_and_validation():
    import json
    from pathlib import Path

    from chat.turn_wire import TurnWire

    fixture = json.loads(
        (Path(__file__).parent / "fixtures/approval_wire.v1.json").read_text()
    )
    wire = TurnWire("session-1")
    wire.begin()
    wire.turn_id = "turn-1"
    call = wire.ingest(fixture["tool_call"])
    approval = wire.ingest(fixture["approval"])
    assert approval == {**call, "type": "approval", "state": "locked"}
    assert approval["arguments"] == {"password": "***"}
    for invalid in (fixture["result"], fixture["tool_call"]):
        with pytest.raises(ValueError):
            wire.ingest(invalid)
    for overrides in (
        {"version": 2},
        {"version": True},
        {"approved": "true"},
        {"turn_id": "stale"},
        {"session_id": "other"},
    ):
        with pytest.raises(ValueError):
            wire.decide({**fixture["decision"], **overrides})
    assert wire.decide(fixture["decision"])[0] is True
    assert wire.decide(fixture["decision"])[0] is False
    assert wire.ingest(fixture["result"])["state"] == "completed"
    assert wire.snapshot()["pending_calls"] == []

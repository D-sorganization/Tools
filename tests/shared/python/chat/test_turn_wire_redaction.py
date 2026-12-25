"""Redaction and callback-isolation contracts for the chat approval wire.

Gemini review 6506028723 findings 1-2 on PR 6530: the wire must mask
credential-shaped keys (compound headers, nested header maps, tuple
containers, inline bearer tokens) and an approval callback must not be able
to reach or mutate live protocol state.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from chat.turn_wire import TurnWire, WireStore
from chat.websocket_protocol import run_chat_websocket_protocol
from starlette.websockets import WebSocketDisconnect

pytestmark = [pytest.mark.anyio, pytest.mark.unit]

SECRET = "ghp_exampletokenvalue1234567890"  # pragma: allowlist secret


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


def _credential_arguments() -> dict[str, Any]:
    return {
        "X-API-Key": SECRET,
        "x-api-key": SECRET,
        "Authorization": f"Bearer {SECRET}",
        "access_token": SECRET,
        "refresh_token": SECRET,
        "client_secret": SECRET,
        "private_key": SECRET,
        "db_password": SECRET,
        "x-auth-token": SECRET,
        "headers": {
            "X-API-Key": SECRET,
            "Authorization": f"Bearer {SECRET}",
            "Accept": "application/json",
        },
        "tuple_nested": ({"password": SECRET},),
        "note": f"Authorization: Bearer {SECRET}",
        "plain": "keep me",
        "call_id": "not-a-secret",
    }


def _tool_call(arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "tool_call",
        "call_id": "call-1",
        "tool": "write_file",
        "arguments": arguments,
        "state": "running",
    }


def test_ingest_masks_compound_header_tuple_and_inline_credentials() -> None:
    wire = TurnWire("session-1")
    wire.begin()

    frame = wire.ingest(_tool_call(_credential_arguments()))

    assert SECRET not in json.dumps(frame)
    arguments = frame["arguments"]
    for key in (
        "X-API-Key",
        "x-api-key",
        "Authorization",
        "access_token",
        "refresh_token",
        "client_secret",
        "private_key",
        "db_password",
        "x-auth-token",
    ):
        assert arguments[key] == "***"
    assert arguments["headers"] == {
        "X-API-Key": "***",
        "Authorization": "***",
        "Accept": "application/json",
    }
    assert arguments["tuple_nested"] == ({"password": "***"},)
    assert isinstance(arguments["tuple_nested"], tuple)
    assert arguments["note"] == "Authorization: Bearer ***"
    assert arguments["plain"] == "keep me"
    assert arguments["call_id"] == "not-a-secret"


def test_ingest_does_not_mutate_the_caller_arguments() -> None:
    arguments = _credential_arguments()
    wire = TurnWire("session-1")
    wire.begin()

    wire.ingest(_tool_call(arguments))

    assert arguments["X-API-Key"] == SECRET
    assert arguments["tuple_nested"] == ({"password": SECRET},)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"password": None}, {"password": "***"}),
        ({"password": ""}, {"password": "***"}),
        ({"password": False}, {"password": "***"}),
        ({"password": 0}, {"password": "***"}),
        ({"password": [SECRET, {"token": SECRET}]}, {"password": "***"}),
        (
            {"nested": [{"client_secret": SECRET}]},
            {"nested": [{"client_secret": "***"}]},
        ),
    ],
)
def test_credential_containers_of_any_type_are_masked(
    arguments: dict[str, Any], expected: dict[str, Any]
) -> None:
    wire = TurnWire("session-1")
    wire.begin()

    frame = wire.ingest(_tool_call(arguments))

    assert SECRET not in json.dumps(frame)
    assert frame["arguments"] == expected


def test_pending_call_replay_is_redacted() -> None:
    wire = TurnWire("session-1")
    wire.begin()
    wire.ingest(
        {**_tool_call(_credential_arguments()), "type": "approval", "state": "locked"}
    )

    replay = wire.snapshot()

    assert SECRET not in json.dumps(replay)
    assert replay["pending_calls"][0]["arguments"]["X-API-Key"] == "***"


def test_ingest_rejects_a_frame_without_a_string_type() -> None:
    wire = TurnWire("session-1")
    wire.begin()

    for frame in ({"call_id": "call-1"}, {"type": None, "call_id": "call-1"}):
        with pytest.raises(ValueError, match="Frame type is required"):
            wire.ingest(frame)


class _Session:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id


class _ApprovalService:
    def __init__(self) -> None:
        self.sessions: list[str | None] = []

    def get_or_create_session(self, session_id: str | None) -> _Session:
        self.sessions.append(session_id)
        return _Session(session_id or f"new-{len(self.sessions)}")

    def get_session_history(self, _session_id: str) -> list[dict[str, str]]:
        return []

    def add_user_message(self, *_args: Any) -> None:
        return None

    async def stream_response(self, _session_id: str) -> AsyncIterator[Any]:
        for index in (1, 2):
            yield {
                "type": "approval",
                "call_id": f"call-{index}",
                "tool": "write_file",
                "arguments": {"path": f"file-{index}"},
                "state": "locked",
            }
        yield {"type": "complete"}
        yield "done"


class _FakeWebSocket:
    def __init__(
        self, service: _ApprovalService, messages: list[dict[str, Any]]
    ) -> None:
        self.app = SimpleNamespace(
            state=SimpleNamespace(chat_service=service, terminal_runtime=object())
        )
        self.messages = list(messages)
        self.sent: list[dict[str, Any]] = []

    async def accept(self) -> None:
        return None

    async def receive_json(self) -> dict[str, Any]:
        if not self.messages:
            raise WebSocketDisconnect(code=1000)
        return self.messages.pop(0)

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)


async def _two_pending_calls() -> tuple[WireStore, Any]:
    """Open a turn with call-1 and call-2 awaiting approval."""
    store = WireStore()
    opener = _FakeWebSocket(_ApprovalService(), [{"action": "send", "message": "go"}])
    await run_chat_websocket_protocol(
        opener, "session-1", wire_store=store, authorize_fn=lambda _: "owner"
    )
    assert [f["call_id"] for f in opener.sent if f["type"] == "approval"] == [
        "call-1",
        "call-2",
    ]
    return store, store.sessions["session-1"][1]


def _decision(turn: Any, call_id: str) -> dict[str, Any]:
    return {
        "action": "approval_response",
        "version": 1,
        "session_id": turn.session_id,
        "turn_id": turn.turn_id,
        "call_id": call_id,
        "approved": True,
    }


def _clobber_reachable_state(context: Any) -> list[str]:
    """Try to destroy live wire state through anything the callback can reach."""
    touched: list[str] = []
    for name in dir(context):
        if name.startswith("__"):
            continue
        value = getattr(context, name, None)
        calls = getattr(value, "calls", None)
        if isinstance(calls, dict):
            calls.clear()
            touched.append(name)
        if isinstance(value, dict):
            value.clear()
            touched.append(name)
    return touched


async def test_callback_cannot_force_complete_through_reachable_state() -> None:
    store, turn = await _two_pending_calls()
    touched: list[str] = []

    async def clobber(_decision_frame: dict[str, Any], context: Any):
        touched.extend(_clobber_reachable_state(context))
        return []

    target = _FakeWebSocket(_ApprovalService(), [_decision(turn, "call-1")])
    await run_chat_websocket_protocol(
        target,
        "session-1",
        wire_store=store,
        authorize_fn=lambda _: "owner",
        approval_handler=clobber,
    )

    assert not any(frame["type"] == "complete" for frame in target.sent)
    assert [call["call_id"] for call in turn.snapshot()["pending_calls"]] == ["call-2"]
    assert "wire" not in touched, "callback reached the live wire"


async def test_callback_cannot_return_a_complete_frame() -> None:
    store, turn = await _two_pending_calls()

    async def complete(_decision_frame: dict[str, Any], _context: Any):
        return [{"type": "complete"}]

    target = _FakeWebSocket(_ApprovalService(), [_decision(turn, "call-1")])
    await run_chat_websocket_protocol(
        target,
        "session-1",
        wire_store=store,
        authorize_fn=lambda _: "owner",
        approval_handler=complete,
    )

    errors = [frame for frame in target.sent if frame["type"] == "error"]
    assert [frame["detail"] for frame in errors] == [
        "Approval callback cannot complete a turn"
    ]
    assert not any(frame["type"] == "complete" for frame in target.sent)


async def test_callback_frame_without_type_is_a_validation_error() -> None:
    store, turn = await _two_pending_calls()

    async def typeless(_decision_frame: dict[str, Any], _context: Any):
        return [{"call_id": "call-1", "state": "completed", "result": {}}]

    target = _FakeWebSocket(_ApprovalService(), [_decision(turn, "call-1")])
    await run_chat_websocket_protocol(
        target,
        "session-1",
        wire_store=store,
        authorize_fn=lambda _: "owner",
        approval_handler=typeless,
    )

    errors = [frame for frame in target.sent if frame["type"] == "error"]
    assert [frame["detail"] for frame in errors] == ["Frame type is required"]

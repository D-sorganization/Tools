"""Shared chat wire v1 decisions in the real offscreen dock (#6523)."""

import json
from typing import Any
from unittest.mock import Mock

import pytest
from PyQt6.QtWidgets import QApplication, QPushButton

from shared.python.chat._chat_dock_widget_qt import ChatDockWidget
from shared.python.chat._qt.bubbles import ChatMessageBubble

REDACTION_CANARY = "test-only-redaction-canary"
IDENTITY = dict(version=1, session_id="session-1", turn_id="turn-1", call_id="call-1")
REQUEST = dict(
    **IDENTITY,
    type="approval",
    state="locked",
    tool="write_file",
    arguments={"nested": [{"password": REDACTION_CANARY}]},
)


@pytest.fixture
def dock(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> ChatDockWidget:
    """Exercise the real dock without probing a model or using saved sessions."""
    monkeypatch.setattr(ChatDockWidget, "_get_active_ai_adapter", lambda self: None)
    monkeypatch.setattr(ChatDockWidget, "_shared_session_id", None)
    widget = ChatDockWidget()
    widget._session_file = tmp_path / "test-session"
    widget._on_message(
        json.dumps(dict(type="session_info", version=1, session_id="session-1"))
    )
    return widget


def _buttons(dock: ChatDockWidget, name: str = "Approve") -> list[QPushButton]:
    return [
        b for b in dock.findChildren(QPushButton) if b.text() == name and b.isEnabled()
    ]


@pytest.mark.parametrize(
    "decision", ["Approve", "Deny", "disconnect", "complete", "stop"]
)
def test_one_decision_per_pending_call(dock: ChatDockWidget, decision: str) -> None:
    """Decisions are scoped to a single challenge and expire with the session."""
    send = Mock()
    dock._send_ws = send
    dock._on_message(json.dumps(REQUEST))
    (approve,) = _buttons(dock)
    (deny,) = _buttons(dock, "Deny")
    send.assert_not_called()
    if decision == "disconnect":
        dock._on_disconnected()
    elif decision == "complete":
        dock._on_message('{"type":"complete"}')
    elif decision == "stop":
        dock._on_stop_agent()
        dock._on_message(json.dumps(REQUEST))
        assert not _buttons(dock)
    else:
        _buttons(dock, decision)[0].click()
    approve.click()
    deny.click()
    if decision in ("Approve", "Deny"):
        dock._on_message(json.dumps(REQUEST))
        assert not _buttons(dock)
        send.assert_called_once_with(
            dict(IDENTITY, action="approval_response", approved=decision == "Approve")
        )
    else:
        send.assert_not_called()


def test_history_replay_is_scoped_and_redacted(dock: ChatDockWidget) -> None:
    """Parallel approvals remain independent and acknowledged calls cannot replay."""
    other = dict(REQUEST, call_id="call-2")
    denied = dict(REQUEST, call_id="old", approved=False, state="error")
    replay = dict(type="history", version=1, turn_id="turn-1")
    dock._on_message(json.dumps(dict(replay, pending_calls=[REQUEST, other, denied])))
    dock._on_message('{"type":"error","detail":"unrelated"}')
    assert len(_buttons(dock)) == 2
    dock._on_message(json.dumps(dict(REQUEST, approved=True, state="ready")))
    assert len(_buttons(dock)) == 1
    assert all(
        REDACTION_CANARY not in b._content for b in dock.findChildren(ChatMessageBubble)
    )
    dock._on_message(json.dumps(dict(IDENTITY, type="tool_result", state="error", result="failed")))
    assert len(_buttons(dock)) == 1


@pytest.mark.parametrize("approved", [True, False])
def test_settled_decision(dock: ChatDockWidget, approved: bool) -> None:
    """TurnWire.settle retains the decision on an orphaned result."""
    dock._on_message(json.dumps(REQUEST))
    ack = dict(REQUEST, approved=approved, state="ready" if approved else "error")
    dock._on_message(json.dumps(ack))
    error = {"error": "Call ended without a result"}
    result = dict(ack, type="tool_result", state="error", result=error)
    dock._on_message(json.dumps(result))
    bubble = dock.findChildren(ChatMessageBubble)[-1]
    assert bubble._role_label.text() == "Failed  ·  write_file"
    assert error["error"] in bubble._content


@pytest.mark.parametrize(
    "change",
    [
        dict(session_id="other"),
        dict(version=True),
        dict(turn_id=""),
        dict(state="ready"),
        dict(arguments=None),
        dict(approved=None),
    ],
)
def test_invalid_frame_never_offers_approval(
    dock: ChatDockWidget, change: dict[str, Any]
) -> None:
    """No consent controls for malformed or foreign requests."""
    dock._on_message(json.dumps(dict(REQUEST, **change)))
    assert not _buttons(dock)


def test_chunks_resume_below_plain_text_tool_result(dock: ChatDockWidget) -> None:
    """Tool activity separates text runs and never renders untrusted markup."""
    dock._is_streaming = True
    dock._current_bubble = dock._add_bubble("assistant", "")
    dock._on_message('{"type":"chunk","content":"Before"}')
    dock._on_message(json.dumps(dict(REQUEST, type="tool_call", state="running")))
    result = dict(IDENTITY, type="tool_result", state="completed")
    dock._on_message(json.dumps(dict(result, result="<b>done</b>")))
    dock._on_message('{"type":"chunk","content":"After"}')
    dock._on_message('{"type":"error","detail":"stream interrupted"}')
    assert not dock._wire_turn
    dock._on_message('{"type":"complete"}')
    bubbles = dock.findChildren(ChatMessageBubble)
    assert bubbles[-4]._content == "Before" and bubbles[-1]._content == "After"
    assert "Running" in bubbles[-3]._role_label.text()
    assert "Completed" in bubbles[-2]._role_label.text()
    assert "<b>done</b>" in bubbles[-2]._content


@pytest.mark.parametrize("valid, written", [(False, 0), (True, -1), (True, 0)])
def test_failed_socket_write(dock: ChatDockWidget, valid: bool, written: int) -> None:
    """A socket failure before the disconnect signal cannot display success."""
    socket = Mock()
    socket.isValid.return_value = valid
    socket.sendTextMessage.return_value = written
    dock._socket = socket
    dock._on_message(json.dumps(REQUEST))
    _buttons(dock)[0].click()
    assert not _buttons(dock)
    assert socket.sendTextMessage.call_count == int(valid)
    prompt = dock.findChildren(ChatMessageBubble)[-1]
    assert "Decision not sent" in prompt._role_label.text()


@pytest.mark.parametrize("approved", [True, False])
def test_settled_error_result_after_decision_is_shown(
    dock: ChatDockWidget, approved: bool
) -> None:
    """TurnWire.settle copies the decided call, so results carry ``approved``."""
    dock._send_ws = Mock()
    dock._on_message(json.dumps(REQUEST))
    state = "ready" if approved else "error"
    dock._on_message(json.dumps(dict(REQUEST, approved=approved, state=state)))
    settled = dict(REQUEST, approved=approved, type="tool_result", state="error")
    settled["result"] = {"error": "Call ended without a result"}
    dock._on_message(json.dumps(settled))
    bubble = dock.findChildren(ChatMessageBubble)[-1]
    assert "Failed" in bubble._role_label.text()
    assert "Call ended without a result" in bubble._content


@pytest.mark.parametrize(
    "change", [dict(approved=None), dict(approved=False, state="completed")]
)
def test_inconsistent_result_decision_is_rejected(
    dock: ChatDockWidget, change: dict[str, Any]
) -> None:
    """A result decision must be boolean, and a denied call cannot complete."""
    result = dict(IDENTITY, type="tool_result", state="error", result="x")
    dock._on_message(json.dumps(dict(result, **change)))
    assert dock._status_label.text() == "Invalid tool activity"


def test_generic_error_keeps_pending_approvals(dock: ChatDockWidget) -> None:
    """The server keeps undecided approvals pending after an error frame."""
    dock._on_message(json.dumps(REQUEST))
    dock._on_message(json.dumps(dict(REQUEST, call_id="call-2")))
    dock._on_message('{"type":"error","detail":"unrelated"}')
    assert len(_buttons(dock)) == 2

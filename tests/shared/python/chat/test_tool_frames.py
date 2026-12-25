"""Tool activity and explicit decisions in the real offscreen dock (#6523)."""

import json
from unittest.mock import Mock

import pytest
from PyQt6.QtWidgets import QApplication, QPushButton

from shared.python.chat._chat_dock_widget_qt import ChatDockWidget
from shared.python.chat._qt.bubbles import ChatMessageBubble


@pytest.fixture
def dock(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> ChatDockWidget:
    """Exercise the real dock without probing a local model server."""
    monkeypatch.setattr(ChatDockWidget, "_get_active_ai_adapter", lambda self: None)
    return ChatDockWidget()


@pytest.mark.parametrize("decision", ["Approve", "Deny", "disconnect", "complete"])
def test_dock_tool_frames_and_single_use_approval(
    dock: ChatDockWidget, decision: str
) -> None:
    """A decision is local to one active request and never sent twice."""
    send = Mock()
    dock._send_ws = send
    event = {"call_id": "job1", "name": "save", "summary": "Save a report"}
    for kind in ("tool_call", "tool_result", "approval_request"):
        frame = dict(event, type=kind)
        if kind == "tool_result":
            frame["success"] = False
        if kind == "approval_request":
            frame["request_id"] = "once"
        dock._on_message(json.dumps(frame))
    text = [
        bubble._role_label.text() for bubble in dock.findChildren(ChatMessageBubble)
    ]
    assert any("Running" in item for item in text)
    assert any("Failed" in item for item in text)
    assert any("Approval required" in item for item in text)
    buttons = {b.text(): b for b in dock.findChildren(QPushButton)}
    send.assert_not_called()
    if decision == "disconnect":
        dock._on_disconnected()
    elif decision == "complete":
        dock._on_message('{"type":"complete"}')
    else:
        buttons[decision].click()
    buttons["Approve"].click()
    buttons["Deny"].click()
    if decision in ("disconnect", "complete"):
        send.assert_not_called()
    else:
        send.assert_called_once_with(
            {
                "action": "approval_response",
                "call_id": "job1",
                "request_id": "once",
                "approved": decision == "Approve",
            }
        )


def test_chunks_resume_below_plain_text_tool_summary(dock: ChatDockWidget) -> None:
    """Tool activity separates text runs and never renders untrusted markup."""
    dock._is_streaming = True
    dock._current_bubble = dock._add_bubble("assistant", "")
    dock._on_message('{"type":"chunk","content":"Before"}')
    dock._on_message(
        '{"type":"tool_result","name":"test","call_id":"x","summary":"<b>done</b>","success":true}'
    )
    dock._on_message('{"type":"chunk","content":"After"}')
    dock._on_message('{"type":"complete"}')
    bubbles = dock.findChildren(ChatMessageBubble)
    assert [bubble._content for bubble in bubbles[-3:]] == [
        "Before",
        "<b>done</b>",
        "After",
    ]
    assert "Completed" in bubbles[-2]._role_label.text()


def test_stopping_dismisses_pending_approval(dock: ChatDockWidget) -> None:
    """Stop must remove the ability to approve an abandoned turn."""
    send = Mock()
    dock._send_ws = send
    dock._on_message(
        '{"type":"approval_request","name":"save","call_id":"save1",'
        '"summary":"Save results","request_id":"once"}'
    )
    dock._on_stop_agent()
    approve = next(b for b in dock.findChildren(QPushButton) if b.text() == "Approve")
    assert not approve.isEnabled()
    approve.click()
    send.assert_not_called()


@pytest.mark.parametrize("valid, written", [(False, 0), (True, -1), (True, 0)])
def test_approval_requires_a_successful_socket_write(
    dock: ChatDockWidget, valid: bool, written: int
) -> None:
    """A socket failure before the disconnect signal cannot display success."""
    socket = Mock()
    socket.isValid.return_value = valid
    socket.sendTextMessage.return_value = written
    dock._socket = socket
    dock._on_message(
        '{"type":"approval_request","name":"save","call_id":"save1",'
        '"summary":"Save results","request_id":"once"}'
    )
    approve = next(b for b in dock.findChildren(QPushButton) if b.text() == "Approve")
    approve.click()
    assert not approve.isEnabled()
    assert socket.sendTextMessage.call_count == int(valid)
    prompt = dock.findChildren(ChatMessageBubble)[-1]
    assert "Decision not sent" in prompt._role_label.text()

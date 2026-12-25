"""Wire v1 tool-activity and single-use approval rendering (#6523)."""

from __future__ import annotations

import json
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QPushButton

from shared.python.sidekick.agent.action_audit import redact_secrets
from shared.python.sidekick.agent.chat_surface import ActionChipModel, ActionChipState

from .bubbles import ChatMessageBubble

_WIRE_VERSION = 1
_IDS = ("session_id", "turn_id", "call_id")
_HEADER_WRAP_THRESHOLD = 28
# Each valid transition binds its display text and optional decision.
_TOOL_STATES = {
    ("tool_call", "running"): ("Running", ...),
    ("tool_result", "completed"): ("Completed", ...),
    ("tool_result", "error"): ("Failed", ...),
    ("approval", "locked"): ("Approval required", ...),
    ("approval", "ready"): ("Approved", True),
    ("approval", "error"): ("Denied", False),
}


def _tool_chip(frame: dict[str, Any]) -> tuple[str, ActionChipModel]:
    """Project the redacted approval wire v1 payload into the shared model."""
    kind, state = frame["type"], frame["state"]
    label, decision = _TOOL_STATES[kind, state]
    if frame.get("approved", ...) is not decision:
        raise ValueError("Inconsistent decision")
    if kind == "tool_result":
        name, payload = frame["call_id"], frame["result"]
    else:
        name, payload = frame["tool"], frame["arguments"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Missing tool")
        if not isinstance(payload, dict):
            raise ValueError("Missing arguments")
    safe = json.loads(json.dumps(payload), object_hook=redact_secrets)
    params = {"call_id": frame["call_id"]}
    chip = ActionChipModel(
        name, json.dumps(safe), params, "unknown", False, "", ActionChipState(state)
    )
    return label, chip


def expire_approval(dock: Any, call_id: str | None = None) -> None:
    """Disable and remove pending approval controls for one call or all calls."""
    if call_id is None:
        dock._answered.clear()
    pending = dock._approval_buttons
    for key in list(pending) if call_id is None else [call_id]:
        for button in pending.pop(key, ()):
            if not sip.isdeleted(button):
                button.setEnabled(False)


def render_tool_frame(dock: Any, frame: dict[str, Any]) -> None:
    """Validate and render one wire v1 tool_call, tool_result, or approval frame."""
    try:
        identity = {key: frame[key] for key in _IDS}
        version = frame.get("version")
        if (
            type(version) is not int
            or version != _WIRE_VERSION
            or not all(
                isinstance(value, str) and value.strip() for value in identity.values()
            )
            or identity["session_id"] != dock._wire_session
            or dock._wire_turn
            and identity["turn_id"] != dock._wire_turn
        ):
            raise ValueError("Stale or malformed tool identity")
        label, chip = _tool_chip(frame)
    except (KeyError, ValueError, TypeError):
        dock._status_label.setText("Invalid tool activity")
        return
    dock._wire_turn = identity["turn_id"]
    call_id = identity["call_id"]
    if chip.state == ActionChipState.LOCKED and call_id in dock._answered:
        return
    if chip.state not in (ActionChipState.RUNNING, ActionChipState.LOCKED):
        dock._answered.add(call_id)
    dock._expire_approval(call_id)
    dock._flush_chunk_buffer()
    dock._current_bubble = None
    bubble = dock._add_bubble("assistant", chip.summary)
    bubble._role_label.setTextFormat(Qt.TextFormat.PlainText)
    bubble._role_label.setText(f"{label}  ·  {chip.action_id}")
    bubble._role_label.setWordWrap(len(chip.action_id) > _HEADER_WRAP_THRESHOLD)
    if chip.state == ActionChipState.LOCKED:
        dock._show_approval(bubble, identity, chip.action_id)


def show_approval(
    dock: Any, bubble: ChatMessageBubble, identity: dict[str, str], tool: str
) -> None:
    """Attach single-use Approve/Deny controls to an approval bubble."""
    approve, deny = QPushButton("Approve"), QPushButton("Deny")
    call_id = identity["call_id"]
    dock._approval_buttons[call_id] = (approve, deny)

    def respond(approved: bool) -> None:
        if not approve.isEnabled():
            return
        dock._expire_approval(call_id)
        reply = dict(
            identity,
            action="approval_response",
            version=_WIRE_VERSION,
            approved=approved,
        )
        outcome = "Decision not sent"
        if dock._send_ws(reply):
            dock._answered.add(call_id)
            outcome = "Approval sent" if approved else "Denial sent"
        bubble._role_label.setText(f"{outcome}  ·  {tool}")

    approve.clicked.connect(lambda: respond(True))
    deny.clicked.connect(lambda: respond(False))
    controls = QHBoxLayout()
    for button, color in ((approve, "#17643b"), (deny, "#454850")):
        button.setStyleSheet(
            f"QPushButton {{ color: white; background: {color};"
            " padding: 6px 14px; border-radius: 4px; }"
            "QPushButton:focus { border: 2px solid #82bcff; }"
            "QPushButton:disabled { color: #bbbbbb; background: #333333; }"
        )
        controls.addWidget(button)
    controls.addStretch()
    bubble.layout().addLayout(controls)
    dock._scroll_to_bottom()

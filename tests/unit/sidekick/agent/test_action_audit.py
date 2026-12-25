"""Focused coverage for Sidekick action audit sinks."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from sidekick.agent.action_audit import (
    JsonlActionAudit,
    MemoryActionAudit,
    redact_secrets,
)
from sidekick.agent.action_service import ActionDescriptor, ActionResult, RecordedCall

pytestmark = pytest.mark.unit


def _call(**params: Any) -> RecordedCall:
    return RecordedCall(
        timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),  # noqa: UP017 - Python 3.10 CI lacks datetime.UTC.
        action_id="test.echo",
        params=params,
        descriptor=ActionDescriptor(
            action_id="test.echo",
            summary="Echo a value.",
            params_schema={"type": "object", "properties": {}},
            side_effects="read",
            reversible=False,
        ),
        result=ActionResult(ok=True, value={"ok": True}, undo_token="undo-1"),
        dry_run=False,
    )


def test_redact_secrets_masks_nested_sensitive_keys_without_mutating_input() -> None:
    payload = {
        "Token": "abc",  # pragma: allowlist secret
        "nested": {"password": "pw", "visible": 1},  # pragma: allowlist secret
    }

    redacted = redact_secrets(payload)

    assert redacted == {"Token": "***", "nested": {"password": "***", "visible": 1}}
    assert payload["Token"] == "abc"
    assert payload["nested"]["password"] == "pw"  # type: ignore[index]


@pytest.mark.parametrize(
    "key",
    [
        "access_token",
        "Authorization",
        "client_secret",
        "apiKey",
        "x-api-key",
        "refreshToken",
        "AUTH_TOKEN",
        "private_key",
        "secretKey",
        "password_confirmation",
        "credentials.access_token",
    ],
)
def test_redact_secrets_masks_compound_sensitive_key_names(key: str) -> None:
    payload = {key: "raw-secret-value", "visible": "ok"}

    redacted = redact_secrets(payload)

    assert redacted[key] == "***"
    assert redacted["visible"] == "ok"
    assert "raw-secret-value" not in str(redacted)


def test_redact_secrets_keeps_benign_keys_that_contain_sensitive_substrings() -> None:
    payload = {"author": "Ada", "monkey": "banana", "tokenizer": "cfg"}

    redacted = redact_secrets(payload)

    assert redacted == {"author": "Ada", "monkey": "banana", "tokenizer": "cfg"}


def test_redact_secrets_recurses_into_lists_and_tuples_without_mutating_input() -> None:
    payload: dict[str, Any] = {
        "items": [
            {"password": "pw-list"},  # pragma: allowlist secret
            [{"access_token": "tok-list"}],  # pragma: allowlist secret
            "plain",
        ],
        "pair": ({"client_secret": "cs-tuple"}, 2),  # pragma: allowlist secret
    }

    redacted = redact_secrets(payload)

    assert redacted["items"] == [
        {"password": "***"},
        [{"access_token": "***"}],
        "plain",
    ]
    assert redacted["pair"] == ({"client_secret": "***"}, 2)
    assert payload["items"][0]["password"] == "pw-list"  # pragma: allowlist secret
    assert payload["items"][1][0]["access_token"] == "tok-list"
    assert "pw-list" not in str(redacted)
    assert "tok-list" not in str(redacted)


def test_redact_secrets_masks_bearer_and_basic_values_under_benign_keys() -> None:
    payload = {
        "header": "Bearer abc123token",
        "note": "sent Bearer xyz789token then done",
        "basic": "Basic dXNlcjpwYXNz",
        "visible": "hello",
    }

    redacted = redact_secrets(payload)

    assert redacted["header"] == "Bearer ***"
    assert redacted["note"] == "sent Bearer *** then done"
    assert redacted["basic"] == "Basic ***"
    assert redacted["visible"] == "hello"
    assert "abc123token" not in str(redacted)
    assert "xyz789token" not in str(redacted)
    assert "dXNlcjpwYXNz" not in str(redacted)


def test_redact_secrets_masks_secrets_in_list_nested_under_compound_key() -> None:
    payload = {"auth_tokens": [{"value": "tok"}, "Bearer listed-token"]}

    redacted = redact_secrets(payload)

    assert redacted == {"auth_tokens": "***"} or "tok" not in str(redacted)
    assert "listed-token" not in str(redacted)


def test_memory_audit_records_immutable_snapshot_view() -> None:
    audit = MemoryActionAudit()
    call = _call(value=1)

    audit(call)

    assert audit.records == (call,)
    assert isinstance(audit.records, tuple)


def test_jsonl_audit_writes_redacted_json_line(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "audit.jsonl"
    audit = JsonlActionAudit(path=path)

    audit(
        _call(
            api_key="secret",  # pragma: allowlist secret
            nested={"credential": "hidden"},  # pragma: allowlist secret
        )
    )

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["action_id"] == "test.echo"
    assert record["summary"] == "Echo a value."
    assert record["params"] == {"api_key": "***", "nested": {"credential": "***"}}
    assert record["ok"] is True
    assert audit.tail[-1].action_id == "test.echo"


def test_jsonl_audit_degrades_to_tail_when_write_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    audit = JsonlActionAudit(path=tmp_path / "audit.jsonl")

    def fail_open(*args: object, **kwargs: object) -> object:
        raise OSError("readonly")

    monkeypatch.setattr(Path, "open", fail_open)
    audit(_call(value=2))
    audit(_call(value=3))

    assert [call.params["value"] for call in audit.tail] == [2, 3]

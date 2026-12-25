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


def test_redact_secrets_masks_sensitive_url_query_and_fragment_params() -> None:
    payload = {
        "url": (
            "https://h/?api_key=QSECRET&page=2&author=Ada"  # pragma: allowlist secret
        ),
        "nested": (
            "see https://api.example.com/v1?access_token=TOK99&keyword=ok"
            "#client_secret=FRAGSEC"  # pragma: allowlist secret
        ),
        "safe_url": "https://example.com/search?page=2&author=Ada&keyword=test",
    }

    redacted = redact_secrets(payload)

    assert redacted["url"] == "https://h/?api_key=***&page=2&author=Ada"
    assert (
        redacted["nested"]
        == "see https://api.example.com/v1?access_token=***&keyword=ok#client_secret=***"
    )
    assert redacted["safe_url"] == payload["safe_url"]
    assert "QSECRET" not in str(redacted)
    assert "TOK99" not in str(redacted)
    assert "FRAGSEC" not in str(redacted)


def test_redact_secrets_masks_url_userinfo_passwords_without_overmasking() -> None:
    payload = {
        "url": "https://user:PASS99@host/path",  # pragma: allowlist secret
        "redis": "redis://:REDISPASS@cache.local:6379/0",  # pragma: allowlist secret
        "user_only": "https://user@host/path",
        "with_port": "https://example.com:8080/users/me@example.com",
        "port_and_query_email": "https://example.com:8080?email=me@example.com",
    }

    redacted = redact_secrets(payload)

    assert redacted["url"] == "https://user:***@host/path"
    assert redacted["redis"] == "redis://:***@cache.local:6379/0"
    assert redacted["user_only"] == payload["user_only"]
    assert redacted["with_port"] == payload["with_port"]
    assert redacted["port_and_query_email"] == payload["port_and_query_email"]
    assert "PASS99" not in str(redacted)
    assert "REDISPASS" not in str(redacted)


def test_redact_secrets_masks_jwt_and_sk_tokens_under_benign_keys() -> None:
    jwt_val = (
        "eyJhbGciOiJIUzI1NiJ9"  # pragma: allowlist secret
        ".eyJzdWIiOiJ1c2VyMTIzIn0"
        ".SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    sk_proj = "sk-proj-syntheticTokenValue9988"  # pragma: allowlist secret
    sk_ant = "sk-ant-api03-syntheticAntKey77"  # pragma: allowlist secret
    sk_plain = "sk-syntheticPlainKey12345"  # pragma: allowlist secret
    payload = {
        "detail": f"jwt={jwt_val} key={sk_proj}",
        "other": f"{sk_ant} and {sk_plain}",
        "benign": "task-1234567890 disk-proj-12345 sk-01 plain.dot.text",
    }

    redacted = redact_secrets(payload)

    assert redacted["detail"] == "jwt=*** key=***"
    assert redacted["other"] == "*** and ***"
    assert redacted["benign"] == payload["benign"]
    for raw in (jwt_val, sk_proj, sk_ant, sk_plain):
        assert raw not in str(redacted)


def test_redact_secrets_masks_bytes_credentials_without_mutating() -> None:
    raw_buf = bytearray(b"Basic dXNlcjpwYXNz")  # pragma: allowlist secret
    payload: dict[str, Any] = {
        "blob": b"Bearer bytesToken99",
        "buf": raw_buf,
        "url_bytes": b"https://user:BPASS@h/?api_key=BQSEC",  # pragma: allowlist secret
        "binary_prefix": b"\xff\xfeBearer binSecret42",
        "plain": b"plain bytes",
    }

    redacted = redact_secrets(payload)

    assert redacted["blob"] == b"Bearer ***"
    assert redacted["buf"] == bytearray(b"Basic ***")
    assert raw_buf == bytearray(b"Basic dXNlcjpwYXNz")  # pragma: allowlist secret
    assert redacted["url_bytes"] == b"https://user:***@h/?api_key=***"
    assert redacted["binary_prefix"] == b"\xff\xfeBearer ***"
    assert redacted["plain"] == b"plain bytes"
    for raw in (b"bytesToken99", b"dXNlcjpwYXNz", b"BPASS", b"BQSEC", b"binSecret42"):
        assert raw not in repr(redacted).encode("utf-8")


def test_redact_secrets_masks_semicolon_and_encoded_url_params() -> None:
    payload = {
        "semi": (
            "https://h/?page=1;api_key=SEMISECRET&page=2"  # pragma: allowlist secret
        ),
        "matrix": "https://h/;access_token=MATRIXSECRET",  # pragma: allowlist secret
        "encoded_eq": "https://h/?api_key%3DENCODEDSECRET",  # pragma: allowlist secret
        "safe_semi": "https://h/?page=1;author=Ada",
    }

    redacted = redact_secrets(payload)

    assert redacted["semi"] == "https://h/?page=1;api_key=***&page=2"
    assert redacted["matrix"] == "https://h/;access_token=***"
    assert redacted["encoded_eq"] == "https://h/?api_key=***"
    assert redacted["safe_semi"] == payload["safe_semi"]
    for raw in ("SEMISECRET", "MATRIXSECRET", "ENCODEDSECRET"):
        assert raw not in str(redacted)


def test_redact_secrets_masks_padded_jwt_and_scheme_relative_userinfo() -> None:
    padded_jwt = (
        "eyJhbGciOiJIUzI1NiJ9=.eyJzdWIiOiIxIn0=."  # pragma: allowlist secret
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJVadQssw5c=="  # pragma: allowlist secret
    )
    payload = {
        "detail": f"token was {padded_jwt} end",
        "scheme_relative": "//user:RELPASS@host/path",  # pragma: allowlist secret
        "plain_jwt_words": "plain.dot.text eyJhbGciOiJIUzI1NiJ9 only-a-header",
    }

    redacted = redact_secrets(payload)

    assert redacted["detail"] == "token was *** end"
    assert redacted["scheme_relative"] == "//user:***@host/path"
    assert redacted["plain_jwt_words"] == payload["plain_jwt_words"]
    assert "RELPASS" not in str(redacted)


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


@pytest.mark.parametrize(
    "text",
    [
        "start from a basic swing model",
        "a basic understanding",
        "Basic Understanding of torque",
    ],
)
def test_redact_secrets_keeps_prose_containing_basic(text: str) -> None:
    assert redact_secrets({"detail": text}) == {"detail": text}


def test_redact_secrets_keeps_numeric_token_budgets_only() -> None:
    payload = {"max_tokens": 4096, "refresh_tokens": ["abc"], "auth_tokens": 1234}

    assert redact_secrets(payload) == {
        "max_tokens": 4096,
        "refresh_tokens": "***",
        "auth_tokens": "***",
    }

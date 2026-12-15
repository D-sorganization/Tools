"""DbC / fail-closed contract hardening tests for cli_bridge (Epic #5727)."""

from __future__ import annotations

import pytest
from sidekick.agent.cli_bridge import (
    ToolStubSpec,
    dispatch_app_host_tool_call,
    extract_vault_key_names,
    format_minified_tool_stubs,
    neutralize_and_truncate_tool_output,
    parse_nonce_tool_envelopes,
    probe_cli_tool_capability,
    scrub_cli_environment,
    validate_cli_goal_loop_bounds,
)
from sidekick.agent.planner import ToolCall


def test_loop_bounds_reject_bool_and_float() -> None:
    with pytest.raises((TypeError, ValueError)):
        validate_cli_goal_loop_bounds(True, 1)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        validate_cli_goal_loop_bounds(2.5, 1)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        validate_cli_goal_loop_bounds(5, 1.0)  # type: ignore[arg-type]
    validate_cli_goal_loop_bounds(5, 1)  # valid


def test_capability_probe_rejects_non_string_inputs() -> None:
    with pytest.raises((TypeError, ValueError)):
        probe_cli_tool_capability(None, "1.0.0")  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        probe_cli_tool_capability("claude", None)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        probe_cli_tool_capability("  ", "1.0.0")


def test_env_scrub_is_fail_closed_for_embedded_secret_markers() -> None:
    dummy_value = "leak"
    env = {
        "PATH": "/usr/bin",
        "MY_SECRET_TOKEN_VALUE": dummy_value,
        "OPENAI_API_KEY_EXTRA": dummy_value,
        "AWS_CREDENTIALS_FILE": "/tmp/creds",
        "DATABASE_PASSWORD_RO": dummy_value,
        "VAULT_ADDR": "https://vault.example",
        "NORMAL_FLAG": "1",
    }
    scrubbed = scrub_cli_environment(env)
    assert scrubbed == {"PATH": "/usr/bin", "NORMAL_FLAG": "1"}
    assert env["MY_SECRET_TOKEN_VALUE"] == dummy_value  # input not mutated
    with pytest.raises((TypeError, ValueError)):
        scrub_cli_environment(None)  # type: ignore[arg-type]


def test_truncation_rejects_non_string_and_non_int_bounds() -> None:
    with pytest.raises((TypeError, ValueError)):
        neutralize_and_truncate_tool_output(123, max_bytes=10)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        neutralize_and_truncate_tool_output("abc", max_bytes=10.5)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        neutralize_and_truncate_tool_output("abc", max_bytes=True)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        extract_vault_key_names(None)  # type: ignore[arg-type]


def test_non_assistant_channel_reports_rejected_envelopes() -> None:
    reply = (
        '<sidekick_tool_call nonce="abc123">'  # pragma: allowlist secret
        '{"action_id":"run_simulation","params":{}}</sidekick_tool_call>'
    )
    batch = parse_nonce_tool_envelopes(reply, expected_nonce="abc123", channel="tool")
    assert batch.calls == ()
    assert batch.rejected_nonce_count == 1
    assert batch.errors  # diagnostic, not silent


def test_tool_stub_spec_rejects_non_mapping_schema() -> None:
    with pytest.raises((TypeError, ValueError)):
        ToolStubSpec(name="x", description="y", parameters_schema="nope")  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        format_minified_tool_stubs(None)  # type: ignore[arg-type]


def test_dispatch_missing_mutate_name_is_value_error() -> None:
    class _Host:
        def read_simulation_state(self, section: str = "all") -> dict[str, object]:
            return {}

        def mutate_parameter(self, name: str, value: object) -> dict[str, object]:
            return {"updated": name}

        def trigger_solver(self, mode: str = "steady") -> dict[str, object]:
            return {}

        def inspect_results(self, metric: str = "summary") -> dict[str, object]:
            return {}

    with pytest.raises(ValueError, match="name"):
        dispatch_app_host_tool_call(
            _Host(), ToolCall("mutate_parameter", {"value": 1}, "")
        )

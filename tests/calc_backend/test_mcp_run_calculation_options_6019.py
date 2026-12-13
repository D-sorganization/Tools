"""Epic #6019: ``run_calculation`` must honour its ``options`` argument.

The MCP tool advertises ``options`` but discards it, so a caller's timeout is
silently ignored.  These tests pin the contract: a caller may shorten the call
bound, never extend it, and malformed options fail closed with a FAILED
envelope instead of running the calculator with default settings.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any

import pytest

from shared.python.calc_backend import agent_api, mcp_server

pytestmark = pytest.mark.unit


def _fake_run_calculator(
    monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]
) -> None:
    """Replace ``_run_calculator`` with a recorder of the resolved timeout."""

    def _record(
        calculator_id: str,
        inputs: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        captured.update(id=calculator_id, inputs=inputs, timeout_s=timeout_s)
        return {"status": "SUCCEEDED"}

    monkeypatch.setattr(mcp_server, "_run_calculator", _record)


def test_absent_options_use_the_max_call_seconds_bound() -> None:
    """No options means the default call bound, not an unbounded call."""
    assert mcp_server._timeout_from_options(None) == agent_api.MAX_CALL_SECONDS
    assert mcp_server._timeout_from_options({}) == agent_api.MAX_CALL_SECONDS


def test_timeout_option_is_honoured_but_cannot_extend_the_bound() -> None:
    """A caller may shorten the timeout; a larger value clamps to the maximum."""
    assert mcp_server._timeout_from_options({"timeout_s": 0.05}) == 0.05
    clamped = mcp_server._timeout_from_options(
        {"timeout_s": agent_api.MAX_CALL_SECONDS + 10}
    )
    assert clamped == agent_api.MAX_CALL_SECONDS


@pytest.mark.parametrize(
    "options",
    [
        {"unknown_option": 1},
        {"timeout_s": 0},
        {"timeout_s": -1},
        {"timeout_s": math.nan},
        {"timeout_s": math.inf},
        {"timeout_s": True},
        {"timeout_s": "1"},
    ],
)
def test_malformed_options_are_rejected(options: dict[str, Any]) -> None:
    """Unknown keys and non-positive/non-finite/non-numeric timeouts are errors."""
    with pytest.raises(ValueError, match="options|timeout_s"):
        mcp_server._timeout_from_options(options)


def test_run_calculation_tool_forwards_the_resolved_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tool passes the requested timeout through to the calculator runner."""
    captured: dict[str, Any] = {}
    _fake_run_calculator(monkeypatch, captured)

    result = mcp_server._run_calculation_tool(
        "flow-rate", {"value": 1.0}, {"timeout_s": 0.25}
    )

    assert result == {"status": "SUCCEEDED"}
    assert captured == {
        "id": "flow-rate",
        "inputs": {"value": 1.0},
        "timeout_s": 0.25,
    }


def test_run_calculation_tool_fails_closed_on_bad_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed options never run the calculator and return a FAILED envelope."""
    captured: dict[str, Any] = {}
    _fake_run_calculator(monkeypatch, captured)

    result = mcp_server._run_calculation_tool("flow-rate", {}, {"timeout_s": -1})

    assert captured == {}
    assert result["status"] == "FAILED"
    assert result["errors"][0]["field"] == "options"
    assert result["provenance"]["contract_version"] == agent_api.CONTRACT_VERSION


def test_fastmcp_run_calculation_tool_forwards_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The registered FastMCP closure wires options into the tool helper."""
    pytest.importorskip("mcp.server.fastmcp")
    captured: dict[str, Any] = {}
    _fake_run_calculator(monkeypatch, captured)
    server = mcp_server._build_fastmcp()
    assert server is not None

    asyncio.run(
        server.call_tool(
            "run_calculation",
            {"id": "flow-rate", "inputs": {}, "options": {"timeout_s": 0.5}},
        )
    )

    assert captured["timeout_s"] == 0.5

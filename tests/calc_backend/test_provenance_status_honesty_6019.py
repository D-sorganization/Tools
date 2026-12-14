"""Epic #6019: unbound calculators must not imply design-manual verification.

Fleet Critic 2026-11-27 (#6191, finding 1, High): the MCP provenance fallback
stamped ``verified-unapproved`` on every envelope although no calculator is
linked to the design-manual registry. AGENTS.md reserves that string for
exemplars whose calculation, chapter, module, source, consumer, test and
golden-fixture links all resolve, so the fallback claimed more than the
evidence supports. These tests pin the weakest-by-default contract.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shared.python.calc_backend import agent_api, mcp_server

PROVISIONAL = "provisional"


@pytest.mark.unit
def test_empty_formula_ids_report_provisional_not_verified() -> None:
    """No linkage means nothing was verified; the envelope must say so."""
    assert agent_api.calculation_status(()) == PROVISIONAL
    assert agent_api.calculation_status(()) != agent_api.DEFAULT_CALCULATION_STATUS


@pytest.mark.unit
def test_unresolved_formula_id_reports_provisional_not_verified() -> None:
    assert agent_api.calculation_status(("TOOLS-NOT-IN-REGISTRY",)) == PROVISIONAL


@pytest.mark.unit
def test_partially_unresolved_formula_ids_fall_to_provisional() -> None:
    assert (
        agent_api.calculation_status(("TOOLS-DPLANE-GEOMETRY", "TOOLS-NOT-IN-REGISTRY"))
        == PROVISIONAL
    )


@pytest.mark.unit
def test_registry_entry_without_declared_status_is_provisional(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A resolved entry that declares no status must not inherit a stronger one."""
    synthetic = tmp_path / "calculation-registry.json"
    synthetic.write_text(
        json.dumps(
            {
                "calculations": [
                    {"calculation_id": "NO-STATUS-ENTRY", "equations": []},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(agent_api, "_REGISTRY_PATH", synthetic)
    agent_api._calculation_registry_status_index.cache_clear()
    try:
        assert agent_api.calculation_status(("NO-STATUS-ENTRY",)) == PROVISIONAL
    finally:
        agent_api._calculation_registry_status_index.cache_clear()


@pytest.mark.unit
def test_verified_unapproved_requires_every_formula_id_to_resolve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The manual-gated string only appears when the id resolves in the registry."""
    synthetic = tmp_path / "calculation-registry.json"
    synthetic.write_text(
        json.dumps(
            {
                "calculations": [
                    {
                        "calculation_id": "RESOLVED-UNAPPROVED",
                        "status": "approved",
                        "approval": {"state": "blocked-pending-human-approval"},
                        "equations": [{"equation_id": "RESOLVED-EQ-1"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(agent_api, "_REGISTRY_PATH", synthetic)
    agent_api._calculation_registry_status_index.cache_clear()
    try:
        assert (
            agent_api.calculation_status(("RESOLVED-UNAPPROVED",))
            == agent_api.DEFAULT_CALCULATION_STATUS
        )
        assert agent_api.calculation_status(("MISSING-ENTRY",)) == PROVISIONAL
        assert (
            agent_api.calculation_status(("RESOLVED-UNAPPROVED", "MISSING-ENTRY"))
            == PROVISIONAL
        )
    finally:
        agent_api._calculation_registry_status_index.cache_clear()


@pytest.mark.unit
def test_registered_calculators_never_imply_verified_while_unbound() -> None:
    """Repo-wide invariant: a stronger-than-provisional status needs full linkage."""
    mcp_server._ensure_registry()
    index: dict[str, str] = agent_api._calculation_registry_status_index()
    for spec in mcp_server.registered_calculators():
        status = agent_api.calculation_status(spec.formula_ids)
        if not spec.formula_ids:
            assert status == PROVISIONAL, spec.id
        elif status != PROVISIONAL:
            assert all(fid in index for fid in spec.formula_ids), spec.id


@pytest.mark.unit
def test_unknown_calculator_failure_envelope_is_provisional() -> None:
    mcp_server._ensure_registry()
    result = mcp_server._run_calculator("no-such-calculator", {})
    assert result["status"] == "FAILED"
    assert result["provenance"]["calculation_status"] == PROVISIONAL


@pytest.mark.unit
def test_mcp_run_calculation_envelope_is_provisional_for_unbound_calculator() -> None:
    """The real MCP tool entry point, not only the module-level helper."""
    pytest.importorskip("mcp.server.fastmcp")
    mcp_server._ensure_registry()
    server = mcp_server._build_fastmcp()
    assert server is not None
    example: dict[str, Any] = mcp_server.registry_describe("flow-rate")[
        "worked_example"
    ]["request"]
    _content, payload = asyncio.run(
        server.call_tool("run_calculation", {"id": "flow-rate", "inputs": example})
    )
    assert payload["status"] == "SUCCEEDED"
    assert payload["provenance"]["calculation_status"] == PROVISIONAL

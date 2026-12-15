"""JSON schema strictness audit for registered calculators (Refs #6021).

Every registered request schema must reject unknown fields: a typo'd input
name over REST or MCP must fail closed with a structured error instead of
being silently dropped while the calculator runs on a default.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from shared.python.calc_backend import mcp_server
from shared.python.calc_backend.contracts.base import FiniteRequest
from shared.python.calc_backend.registry.store import (
    CALCULATOR_REGISTRY,
    describe_calculator,
    registered_calculators,
)


def _object_nodes(node: Any, path: str = "") -> list[tuple[str, dict[str, Any]]]:
    """Collect every schema node that declares object ``properties``."""
    found: list[tuple[str, dict[str, Any]]] = []
    if isinstance(node, dict):
        if isinstance(node.get("properties"), dict):
            found.append((path, node))
        for key, value in node.items():
            found.extend(_object_nodes(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_object_nodes(value, f"{path}[{index}]"))
    return found


def test_every_registered_request_schema_forbids_unknown_fields() -> None:
    """REST/MCP request JSON Schemas set ``additionalProperties: false``."""
    mcp_server._ensure_registry()
    assert CALCULATOR_REGISTRY, "registry must be wired for the audit"
    violations: list[str] = []
    for spec in registered_calculators():
        schema = spec.request_model.model_json_schema()
        for path, node in _object_nodes(schema):
            if node.get("additionalProperties") is not False:
                violations.append(f"{spec.id}:{path or '<root>'}")
        described = describe_calculator(spec.id)["request_schema"]
        for path, node in _object_nodes(described):
            if node.get("additionalProperties") is not False:
                violations.append(f"{spec.id} describe:{path or '<root>'}")
    assert violations == []


def test_finite_request_rejects_unknown_field() -> None:
    """The shared request base fails closed on an undeclared field."""

    class _ProbeRequest(FiniteRequest):
        value: float

    with pytest.raises(ValidationError, match="valuee|extra"):
        _ProbeRequest.model_validate({"value": 1.0, "valuee": 2.0})


def test_mcp_run_calculation_unknown_field_is_structured_failure() -> None:
    """A typo'd MCP input returns FAILED, never a SUCCEEDED result."""
    result = mcp_server._run_calculation_tool(
        "flow-rate",
        {
            "value": 100.0,
            "from_unit": "kg/h",
            "to_unit": "kg/s",
            "category": "mass",
            "valeu": 100.0,
        },
    )
    assert result["status"] == "FAILED"
    fields = [error["field"] for error in result["errors"]]
    assert "valeu" in fields

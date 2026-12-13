"""Epic #6019: list_calculators paging must fail closed on a bad cursor."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from shared.python.calc_backend import mcp_server
from shared.python.calc_backend.registry.store import registered_calculators

_MAX_LIST_LIMIT = 50


@pytest.mark.unit
@pytest.mark.parametrize("cursor", ["abc", "-3", "1.5", "3x", " 3"])
def test_list_page_rejects_invalid_cursor_with_failed_envelope(cursor: str) -> None:
    """A cursor that is not a non-negative integer never raises or wraps.

    Precondition under test: cursor is opaque output of a previous
    ``next_cursor`` (non-negative decimal) or absent.
    """
    mcp_server._ensure_registry()
    payload = mcp_server._list_page(category=None, query=None, limit=5, cursor=cursor)
    assert payload["status"] == "FAILED"
    error = payload["errors"][0]
    assert error["field"] == "cursor"
    assert error["allowed_range"] == ">= 0"
    assert "calculators" not in payload


@pytest.mark.unit
def test_list_page_walks_every_calculator_once_via_next_cursor() -> None:
    """Following next_cursor covers the registry exactly once, in order."""
    mcp_server._ensure_registry()
    seen: list[str] = []
    cursor: str | None = None
    for _ in range(100):
        page = mcp_server._list_page(category=None, query=None, limit=7, cursor=cursor)
        seen.extend(item["id"] for item in page["calculators"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == [spec.id for spec in registered_calculators()]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("requested", "effective"),
    [(0, 1), (-5, 1), (1, 1), (_MAX_LIST_LIMIT + 1, _MAX_LIST_LIMIT)],
)
def test_list_page_clamps_limit(requested: int, effective: int) -> None:
    """limit is clamped to 1.._LIST_DEFAULT_LIMIT before slicing."""
    mcp_server._ensure_registry()
    total = len(list(registered_calculators()))
    page = mcp_server._list_page(
        category=None, query=None, limit=requested, cursor=None
    )
    assert len(page["calculators"]) == min(effective, total)


@pytest.mark.unit
def test_fastmcp_list_calculators_returns_failed_envelope_for_bad_cursor() -> None:
    """The real MCP tool surface returns FAILED, not a protocol error."""
    pytest.importorskip("mcp.server.fastmcp")
    server = mcp_server._build_fastmcp()
    assert server is not None
    _content, payload = asyncio.run(
        server.call_tool("list_calculators", {"cursor": "abc"})
    )
    typed: dict[str, Any] = payload
    assert typed["status"] == "FAILED"
    assert typed["errors"][0]["field"] == "cursor"

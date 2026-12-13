# mypy: ignore-errors
"""Stdio MCP server for engineering calculators (issues #6021, #6022)."""

from __future__ import annotations

import logging
import math
import re
import sys
from typing import Any

from .agent_api import (
    CONTRACT_VERSION,
    MAX_CALL_SECONDS,
    build_provenance,
    build_result,
    parse_inputs,
    serialize_outputs,
    validation_problems,
)
from .contracts.base import NonFiniteOutputError, require_finite_outputs
from .registry.store import CALCULATOR_REGISTRY, registered_calculators
from .registry.store import describe_calculator as registry_describe
from .registry.wire import wire_calculator_registry

logger = logging.getLogger(__name__)

_LIST_DEFAULT_LIMIT = 50
_CONVERT_UNITS_ID = "flow-rate"
_TIMEOUT_OPTION = "timeout_s"
_ALLOWED_OPTIONS = (_TIMEOUT_OPTION,)


def _timeout_from_options(options: dict[str, Any] | None) -> float:
    """Resolve the call timeout from the MCP ``options`` argument.

    Preconditions:
        ``options`` is ``None`` or a JSON object.

    Postconditions:
        The result lies in ``(0, MAX_CALL_SECONDS]``: a caller may shorten the
        bound but cannot extend it.

    Raises:
        ValueError: when ``options`` is not an object, carries an unknown key,
            or ``timeout_s`` is not a finite positive number.
    """
    if options is None:
        return MAX_CALL_SECONDS
    if not isinstance(options, dict):
        raise ValueError("options must be an object")
    unknown = sorted(set(options) - set(_ALLOWED_OPTIONS))
    if unknown:
        raise ValueError(
            f"unknown options {unknown}; allowed options: {list(_ALLOWED_OPTIONS)}"
        )
    if _TIMEOUT_OPTION not in options:
        return MAX_CALL_SECONDS
    raw = options[_TIMEOUT_OPTION]
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"{_TIMEOUT_OPTION} must be a number of seconds")
    timeout_s = float(raw)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"{_TIMEOUT_OPTION} must be a finite positive number")
    return min(timeout_s, MAX_CALL_SECONDS)


_CURSOR_PATTERN = re.compile(r"[0-9]+")
_CURSOR_EXAMPLE = "0"


def _cursor_offset(cursor: str | None) -> int | None:
    """Return the page offset encoded by ``cursor``, or ``None`` if invalid.

    Preconditions:
        ``cursor`` is ``None``, ``""`` or a string.
    Postconditions:
        ``0`` when no cursor was supplied, the non-negative offset when
        ``cursor`` is a decimal integer, otherwise ``None``. Cursors are
        opaque values previously returned as ``next_cursor``.
    """
    if cursor in (None, ""):
        return 0
    if not _CURSOR_PATTERN.fullmatch(cursor):
        return None
    return int(cursor)


def _invalid_cursor_envelope(cursor: str) -> dict[str, Any]:
    """Return a FAILED envelope for a cursor this server never emitted."""
    return {
        "status": "FAILED",
        "errors": [
            {
                "field": "cursor",
                "problem": (
                    f"invalid cursor {cursor!r}: expected the non-negative "
                    "integer returned as next_cursor"
                ),
                "allowed_range": ">= 0",
                "example": _CURSOR_EXAMPLE,
            }
        ],
        "contract_version": CONTRACT_VERSION,
    }


def _ensure_registry() -> None:
    from shared.python.calc_backend.agent_api import prime_agent_api_metadata

    prime_agent_api_metadata()
    if CALCULATOR_REGISTRY:
        return
    wire_calculator_registry()


def _list_page(
    *,
    category: str | None,
    query: str | None,
    limit: int,
    cursor: str | None,
) -> dict[str, Any]:
    """Return one page of the calculator catalog.

    Preconditions:
        ``limit`` is an int; it is clamped to ``1.._LIST_DEFAULT_LIMIT``.
        ``cursor`` is ``None`` or a value previously returned as
        ``next_cursor`` (a non-negative decimal integer).
    Postconditions:
        A valid cursor yields ``calculators``, ``next_cursor`` and
        ``contract_version``. An invalid cursor yields a FAILED envelope
        with a ``cursor`` error instead of raising across the MCP surface.
    """
    _ensure_registry()
    start = _cursor_offset(cursor)
    if start is None:
        return _invalid_cursor_envelope(str(cursor))
    limit = max(1, min(limit, _LIST_DEFAULT_LIMIT))
    items = [
        {
            "id": spec.id,
            "title": spec.title,
            "category": spec.category,
            "maturity": spec.maturity,
        }
        for spec in registered_calculators()
    ]
    if category:
        items = [item for item in items if item["category"] == category]
    if query:
        needle = query.lower()
        items = [
            item
            for item in items
            if needle in item["id"].lower() or needle in item["title"].lower()
        ]
    page = items[start : start + limit]
    next_cursor = str(start + limit) if start + limit < len(items) else None
    return {
        "calculators": page,
        "next_cursor": next_cursor,
        "contract_version": CONTRACT_VERSION,
    }


def _run_calculator(
    calculator_id: str,
    inputs: dict[str, Any],
    *,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    _ensure_registry()
    entry = CALCULATOR_REGISTRY.get(calculator_id)
    if entry is None:
        return {
            "status": "FAILED",
            "errors": [
                {
                    "field": "id",
                    "problem": f"unknown calculator {calculator_id!r}",
                    "allowed_range": sorted(CALCULATOR_REGISTRY),
                    "example": "flow-rate",
                }
            ],
            "provenance": build_provenance(),
        }
    spec = entry.spec
    try:
        request = parse_inputs(spec.request_model, inputs)
    except Exception as exc:
        from pydantic import ValidationError

        if isinstance(exc, ValidationError):
            return {
                "status": "FAILED",
                "errors": validation_problems(exc),
                "provenance": build_provenance(
                    calculator_id=calculator_id, formula_ids=spec.formula_ids
                ),
            }
        raise
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    from shared.python.lifecycle import LifecycleStatus

    effective_timeout = MAX_CALL_SECONDS if timeout_s is None else timeout_s
    pool = ThreadPoolExecutor(max_workers=1)
    timed_out = False
    try:
        future = pool.submit(spec.fn, request)
        raw = future.result(timeout=effective_timeout)
    except FuturesTimeoutError:
        timed_out = True
        future.cancel()
        return {
            "status": LifecycleStatus.FAILED.name,
            "errors": [
                {
                    "field": "timeout",
                    "message": (
                        f"calculator {calculator_id} exceeded "
                        f"{effective_timeout}s limit"
                    ),
                }
            ],
            "provenance": build_provenance(
                calculator_id=calculator_id, formula_ids=spec.formula_ids
            ),
        }
    except Exception as exc:
        logger.exception("calculator %s failed", calculator_id)
        return {
            "status": LifecycleStatus.FAILED.name,
            "errors": [
                {
                    "field": "inputs",
                    "problem": str(exc),
                    "allowed_range": None,
                    "example": registry_describe(calculator_id)["worked_example"][
                        "request"
                    ],
                }
            ],
            "provenance": build_provenance(
                calculator_id=calculator_id, formula_ids=spec.formula_ids
            ),
        }
    finally:
        pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
    outputs, warnings = serialize_outputs(raw)
    try:
        require_finite_outputs(outputs, context=f"calculator {calculator_id!r}")
        return build_result(
            calculator_id=calculator_id,
            formula_ids=spec.formula_ids,
            outputs=outputs,
            warnings=warnings,
            units=dict(spec.units),
            status=LifecycleStatus.SUCCEEDED.name,
        )
    except NonFiniteOutputError as exc:
        return {
            "status": LifecycleStatus.FAILED.name,
            "errors": [
                {
                    "field": "outputs",
                    "problem": str(exc),
                    "non_finite_fields": exc.non_finite_fields,
                }
            ],
            "provenance": build_provenance(
                calculator_id=calculator_id, formula_ids=spec.formula_ids
            ),
        }
    except ValueError as exc:
        return {
            "status": LifecycleStatus.FAILED.name,
            "errors": [{"field": "outputs", "message": str(exc)}],
            "provenance": build_provenance(
                calculator_id=calculator_id, formula_ids=spec.formula_ids
            ),
        }


def _run_calculation_tool(
    calculator_id: str,
    inputs: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a calculator with validated MCP options, failing closed on bad ones."""
    try:
        timeout_s = _timeout_from_options(options)
    except ValueError as exc:
        _ensure_registry()
        entry = CALCULATOR_REGISTRY.get(calculator_id)
        return {
            "status": "FAILED",
            "errors": [
                {
                    "field": "options",
                    "problem": str(exc),
                    "allowed_range": {
                        _TIMEOUT_OPTION: f"(0, {MAX_CALL_SECONDS}] seconds"
                    },
                    "example": {_TIMEOUT_OPTION: 1.0},
                }
            ],
            "provenance": build_provenance(
                calculator_id=calculator_id,
                formula_ids=entry.spec.formula_ids if entry else (),
            ),
        }
    return _run_calculator(calculator_id, inputs, timeout_s=timeout_s)


def _build_fastmcp():
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]
    except ImportError:
        return None

    mcp = FastMCP("ud-tools-calculators")

    @mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
    def list_calculators(
        category: str | None = None,
        query: str | None = None,
        limit: int = _LIST_DEFAULT_LIMIT,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """List registered calculators with optional filter and cursor paging."""
        return _list_page(category=category, query=query, limit=limit, cursor=cursor)

    @mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
    def describe_calculator(id: str) -> dict[str, Any]:
        """Return JSON Schema, units, ranges, and worked example for one calculator."""
        _ensure_registry()
        if id not in CALCULATOR_REGISTRY:
            return {
                "status": "FAILED",
                "errors": [
                    {
                        "field": "id",
                        "problem": f"unknown calculator {id!r}",
                        "allowed_range": sorted(CALCULATOR_REGISTRY),
                        "example": "flow-rate",
                    }
                ],
            }
        return registry_describe(id)

    @mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
    def run_calculation(
        id: str, inputs: dict[str, Any], options: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Execute one registered calculator with structured validation errors."""
        return _run_calculation_tool(id, inputs, options)

    @mcp.tool(annotations={"readOnlyHint": True, "idempotentHint": True})
    def convert_units(
        value: float,
        from_unit: str,
        to_unit: str,
        category: str = "mass",
    ) -> dict[str, Any]:
        """Convert between units; temperature uses its registered calculator."""
        if category == "temperature":
            return _run_calculator(
                "temperature-conversion",
                {"value": value, "from_unit": from_unit, "to_unit": to_unit},
            )
        return _run_calculator(
            _CONVERT_UNITS_ID,
            {
                "value": value,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "category": category,
            },
        )

    return mcp


def main(argv: list[str] | None = None) -> int:
    """Serve the calculators over MCP stdio; return 2 when ``mcp`` is absent."""
    server = _build_fastmcp()
    if server is None:
        sys.stderr.write(
            "ud-tools-mcp: install the MCP SDK: pip install 'ud-tools[calc-mcp]'\n"
        )
        return 2
    _ensure_registry()
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

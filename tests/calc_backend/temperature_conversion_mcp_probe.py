"""Stdio MCP acceptance probe for the temperature-conversion calculator (#6019)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_CALC_ID = "temperature-conversion"

_VALID_INPUTS: dict[str, Any] = {"value": 0.0, "from_unit": "C", "to_unit": "K"}

_INVALID_INPUTS: dict[str, Any] = {
    "value": 0.0,
    "from_unit": "C",
    "to_unit": "not-a-unit",
}


def _payload(response: Any) -> dict[str, Any]:
    assert not response.isError, response
    text = response.content[0].text
    data = json.loads(text)
    assert isinstance(data, dict), data
    return data


async def exercise(repo_root: Path) -> None:
    src = repo_root / "src"
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "shared.python.calc_backend.mcp_server"],
        env={**os.environ, "PYTHONPATH": str(src)},
    )
    async with stdio_client(server) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()

            catalog = _payload(await session.call_tool("list_calculators", {}))
            listed = {item["id"] for item in catalog["calculators"]}
            assert _CALC_ID in listed, sorted(listed)

            described = _payload(
                await session.call_tool("describe_calculator", {"id": _CALC_ID})
            )
            assert described.get("id") == _CALC_ID
            assert described.get("contract_version")
            assert described.get("request_schema")
            assert described.get("worked_example", {}).get("request")

            ok = _payload(
                await session.call_tool(
                    "run_calculation", {"id": _CALC_ID, "inputs": _VALID_INPUTS}
                )
            )
            assert ok.get("status") == "SUCCEEDED", ok
            assert math.isclose(ok["outputs"]["result"], 273.15)
            assert ok["outputs"]["unit"] == "K"
            provenance = ok.get("provenance") or {}
            assert provenance.get("calculator_id") == _CALC_ID
            assert provenance.get("contract_version")

            bad = _payload(
                await session.call_tool(
                    "run_calculation", {"id": _CALC_ID, "inputs": _INVALID_INPUTS}
                )
            )
            assert bad.get("status") == "FAILED", bad
            errors = bad.get("errors")
            assert isinstance(errors, list) and errors, bad
            assert errors[0].get("field")
            assert errors[0].get("problem")

            converted = _payload(
                await session.call_tool(
                    "convert_units",
                    {
                        "value": 100.0,
                        "from_unit": "C",
                        "to_unit": "F",
                        "category": "temperature",
                    },
                )
            )
            assert converted.get("status") == "SUCCEEDED", converted
            assert math.isclose(converted["outputs"]["result"], 212.0)
            assert converted.get("provenance", {}).get("calculator_id") == _CALC_ID, (
                converted
            )


def main() -> int:
    asyncio.run(exercise(Path(sys.argv[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

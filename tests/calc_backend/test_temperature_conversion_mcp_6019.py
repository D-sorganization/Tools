"""Epic #6019: stdio MCP acceptance for the temperature-conversion calculator."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PROBE = Path(__file__).with_name("temperature_conversion_mcp_probe.py")

pytestmark = [pytest.mark.acceptance, pytest.mark.headless_safe]


def _mcp_sdk_available() -> bool:
    probe_import = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from mcp.server.fastmcp import FastMCP; "
                "from mcp.client.stdio import stdio_client"
            ),
        ],
        capture_output=True,
        check=False,
    )
    return probe_import.returncode == 0


@pytest.fixture
def repo_root() -> Path:
    return _REPO_ROOT


@pytest.mark.skipif(
    not _mcp_sdk_available(), reason="Optional MCP SDK is not installed"
)
def test_temperature_conversion_stdio_list_describe_run(repo_root: Path) -> None:
    """TDD: red until the probe exercises list/describe/run over stdio MCP."""
    result = subprocess.run(
        [sys.executable, str(_PROBE), str(repo_root)],
        cwd=_REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

"""calc_backend modules UpstreamDrift carries pass its code-quality gate (#6019).

UpstreamDrift keeps ``calc_backend`` as a byte-identical child copy of Tools
(modulo import spelling), so it cannot repair a copied module locally. Its
code-quality gate rejects public functions without a docstring and bare ``...``
placeholder lines, so the canonical text has to satisfy that gate here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_CALC_BACKEND = (
    Path(__file__).resolve().parents[2] / "src" / "shared" / "python" / "calc_backend"
)

# Modules the UpstreamDrift port carries verbatim (UpstreamDrift#16206).
_CARRIED = (
    "agent_api.py",
    "app.py",
    "mcp_server.py",
    "validation_errors.py",
    "registry/__init__.py",
    "registry/catalog.py",
    "registry/formula_linkage.py",
    "registry/spec.py",
    "registry/store.py",
    "registry/wire.py",
    "routers/syngas_compression.py",
    "routers/water_vapor_pressure.py",
)


@pytest.mark.unit
@pytest.mark.parametrize("relative", _CARRIED)
def test_public_functions_have_docstrings(relative: str) -> None:
    tree = ast.parse((_CALC_BACKEND / relative).read_text(encoding="utf-8"))
    undocumented = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and not node.name.startswith("_")
        and ast.get_docstring(node) is None
    ]
    assert undocumented == []


@pytest.mark.unit
@pytest.mark.parametrize("relative", _CARRIED)
def test_no_bare_ellipsis_placeholder_lines(relative: str) -> None:
    lines = (_CALC_BACKEND / relative).read_text(encoding="utf-8").splitlines()
    placeholders = [n for n, line in enumerate(lines, 1) if line.strip() == "..."]
    assert placeholders == []

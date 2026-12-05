"""calc_backend test modules UpstreamDrift carries use dict literals (#6019).

UpstreamDrift keeps the calc_backend tests as child copies of Tools (modulo
import spelling) and lints them with flake8-comprehensions (C408), which
rejects ``dict(key=value)`` calls. The canonical text has to be clean here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_TESTS = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "shared"
    / "python"
    / "calc_backend"
    / "tests"
)

# Test modules the UpstreamDrift pairs carry verbatim (UpstreamDrift#16204).
_CARRIED = ("test_calc_backend_gaps.py",)

# Production modules the current port carries (UpstreamDrift#16206).
_CARRIED_PRODUCTION = ("registry/catalog.py",)
_CALC_BACKEND = _TESTS.parent


def _dict_keyword_calls(source: str) -> list[int]:
    """Return line numbers of ``dict(...)`` calls that C408 rejects."""
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
        and not node.args
    ]


@pytest.mark.unit
def test_detector_flags_keyword_dict_call() -> None:
    assert _dict_keyword_calls("x = dict(a=1)\ny = {'a': 1}\n") == [1]


@pytest.mark.unit
@pytest.mark.parametrize("name", _CARRIED)
def test_carried_test_module_has_no_dict_keyword_calls(name: str) -> None:
    source = (_TESTS / name).read_text(encoding="utf-8")
    assert _dict_keyword_calls(source) == []


@pytest.mark.unit
@pytest.mark.parametrize("relative", _CARRIED_PRODUCTION)
def test_carried_production_module_has_no_dict_keyword_calls(relative: str) -> None:
    """UpstreamDrift#16206 copies catalog.py and rejects keyword dict() calls."""
    source = (_CALC_BACKEND / relative).read_text(encoding="utf-8")
    assert _dict_keyword_calls(source) == []

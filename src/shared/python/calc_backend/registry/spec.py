"""CalculatorSpec types for the calc_backend registry."""

from __future__ import annotations

import enum
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

Maturity = str


# A rounded "~N" reference value (steam tables, spreadsheet base cases) only
# promises the digits it prints, so it is checked to 0.1 %, not to round-off.
_APPROX_REL_TOL = 1e-3
_EXACT_REL_TOL = 1e-9
_EXACT_ABS_TOL = 1e-12
_PRESENT = "present"
_GREATER_THAN_RE = re.compile(r"^>\s*(-?\d+(?:\.\d+)?)$")
_APPROX_RE = re.compile(r"^~\s*(-?\d+(?:\.\d+)?)")
_MISSING = object()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _lookup(outputs: Mapping[str, Any], dotted_key: str) -> Any:
    current: Any = outputs
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _descriptor_holds(descriptor: str, actual: Any) -> bool:
    if descriptor == _PRESENT:
        return actual is not None
    bound = _GREATER_THAN_RE.match(descriptor)
    if bound:
        return _is_number(actual) and actual > float(bound.group(1))
    approx = _APPROX_RE.match(descriptor)
    if approx:
        reference = float(approx.group(1))
        return _is_number(actual) and math.isclose(
            actual, reference, rel_tol=_APPROX_REL_TOL
        )
    if isinstance(actual, enum.Enum):
        actual = actual.value
    return isinstance(actual, (str, int, float)) and descriptor == str(actual)


def _summary_value_holds(expected: Any, actual: Any) -> bool:
    if isinstance(expected, str):
        return _descriptor_holds(expected, actual)
    if _is_number(expected):
        return _is_number(actual) and math.isclose(
            actual, expected, rel_tol=_EXACT_REL_TOL, abs_tol=_EXACT_ABS_TOL
        )
    if isinstance(expected, bool) or expected is None:
        return actual is expected
    return bool(expected == actual)


@dataclass(frozen=True)
class WorkedExample:
    """Minimal request/response pair for documentation and MCP describe.

    ``response_summary`` maps dotted output paths to what ``request`` yields:
    a number (equal to round-off), a bool or ``None`` (identical), a list
    (equal), or a string that is either the exact scalar text or one of the
    descriptors ``"present"``, ``"> N"`` and ``"~N ..."`` (within 0.1 %).
    """

    request: dict[str, Any]
    response_summary: dict[str, Any] | None = None

    def mismatches(self, outputs: Mapping[str, Any]) -> list[str]:
        """Return every summary entry that ``outputs`` does not reproduce.

        Preconditions:
            ``outputs`` is the mapping a calculator run returned for
            ``request``; otherwise ``TypeError``.

        Postconditions:
            Empty only when the summary is non-empty and every entry holds,
            so a worked example never documents a result it cannot produce.
        """
        if not isinstance(outputs, Mapping):
            raise TypeError("outputs must be a mapping of calculator results")
        if not self.response_summary:
            return ["response_summary is empty; nothing documents the result"]
        problems: list[str] = []
        for key, expected in self.response_summary.items():
            actual = _lookup(outputs, key)
            if actual is _MISSING:
                problems.append(f"{key}: missing from outputs")
            elif not _summary_value_holds(expected, actual):
                problems.append(f"{key}: expected {expected!r}, got {actual!r}")
        return problems


@dataclass(frozen=True)
class FieldMetadata:
    """Per-field units and validation constraints for describe()."""

    name: str
    units: str | None
    valid_range: dict[str, Any]
    description: str | None


@dataclass(frozen=True)
class CalculatorSpec:
    """Single calculator schema source shared by REST and MCP."""

    id: str
    title: str
    category: str
    request_model: type[BaseModel]
    response_model: type[BaseModel] | None
    fn: Callable[..., Any]
    maturity: Maturity
    formula_ids: tuple[str, ...]
    units: Mapping[str, str]
    worked_example: WorkedExample
    route_subpath: str = ""

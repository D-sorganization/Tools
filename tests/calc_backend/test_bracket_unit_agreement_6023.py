"""Bracket-unit vs catalog-unit agreement for CalculatorSpec (Tools #6023).

A request field description that ends in ``[unit]`` publishes that unit in
OpenAPI, while MCP ``describe`` publishes the catalog ``units`` entry. The two
must agree, or REST and MCP clients read different units for one field.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

pytest.importorskip("fastapi")
pytest.importorskip("calc_backend")

from calc_backend.registry.catalog import CATALOG  # noqa: E402
from calc_backend.registry.store import validate_bracket_units  # noqa: E402


class _PressureRequest(BaseModel):
    pressure: float = Field(..., gt=0.0, description="Inlet pressure [kPa]")
    ratio: float = Field(..., ge=0.0, description="Recycle ratio [fraction]")
    label: str = Field(default="x", description="Free text without a unit")


def test_conflicting_bracket_unit_fails_loud() -> None:
    units = {"pressure": "Pa", "ratio": "—", "label": "—"}
    with pytest.raises(ValueError, match=r"pressure.*'kPa'.*'Pa'"):
        validate_bracket_units("demo", _PressureRequest, units)


def test_matching_and_dimensionless_bracket_units_pass() -> None:
    units = {"pressure": "kPa", "ratio": "—", "label": "—"}
    validate_bracket_units("demo", _PressureRequest, units)


def test_alternative_units_list_accepts_listed_bracket_unit() -> None:
    validate_bracket_units(
        "demo", _PressureRequest, {"pressure": "Pa|kPa", "ratio": "—", "label": "—"}
    )


def test_dimensionless_catalog_rejects_dimensional_bracket() -> None:
    units = {"pressure": "—", "ratio": "—", "label": "—"}
    with pytest.raises(ValueError, match="pressure"):
        validate_bracket_units("demo", _PressureRequest, units)


def test_rejects_non_model_type() -> None:
    with pytest.raises(TypeError):
        validate_bracket_units("demo", dict, {})  # type: ignore[arg-type]


@pytest.mark.parametrize("calculator_id", sorted(CATALOG))
def test_catalog_bracket_units_agree(calculator_id: str) -> None:
    entry = CATALOG[calculator_id]
    validate_bracket_units(calculator_id, entry["request_model"], entry["units"])

"""Catalog entry for the temperature-conversion calculator (epic #6019).

Kept beside ``catalog.py`` so the shared catalog stays within its file-size
budget, mirroring ``electrode_catalog.py``.
"""

from __future__ import annotations

from typing import Any

from ..contracts.temperature_conversion import (
    TemperatureConversionRequest,
    TemperatureConversionResponse,
)
from .spec import WorkedExample

TEMPERATURE_CONVERSION_ENTRY: dict[str, Any] = {
    "id": "temperature-conversion",
    "title": "Temperature conversion",
    "category": "conversion",
    "request_model": TemperatureConversionRequest,
    "response_model": TemperatureConversionResponse,
    "maturity": "stable",
    "formula_ids": (),
    "units": {
        "value": "from_unit",
        "from_unit": "K | C | F | R",
        "to_unit": "K | C | F | R",
    },
    "worked_example": WorkedExample(
        request={"value": 0.0, "from_unit": "C", "to_unit": "K"},
        response_summary={"result": "273.15"},
    ),
    "route_subpath": "",
}

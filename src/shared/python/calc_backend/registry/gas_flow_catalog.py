"""Catalog entry for the gas-flow calculator (epic #6019)."""

from __future__ import annotations

from typing import Any

from ..contracts.gas_flow import GasFlowConvertRequest, GasFlowConvertResponse
from .spec import WorkedExample

GAS_FLOW_ENTRY: dict[str, Any] = {
    "id": "gas-flow",
    "title": "Gas flow conversion (SCFM/ACFM/Nm3)",
    "category": "conversion",
    "request_model": GasFlowConvertRequest,
    "response_model": GasFlowConvertResponse,
    "maturity": "stable",
    "formula_ids": (),
    "units": {
        "value": "from_unit",
        "from_unit": "scfm | acfm | nm3_per_hour",
        "to_unit": "scfm | acfm | nm3_per_hour",
        "temperature_k": "K",
        "pressure_pa": "Pa",
        "standard": "StandardCondition name (SCFM basis)",
    },
    "worked_example": WorkedExample(
        request={
            "value": 100.0,
            "from_unit": "scfm",
            "to_unit": "nm3_per_hour",
            "temperature_k": 288.706,
            "pressure_pa": 101325.0,
            "standard": "SCFM_60F",
        },
        response_summary={"result": "~160.8"},
    ),
    "route_subpath": "",
}

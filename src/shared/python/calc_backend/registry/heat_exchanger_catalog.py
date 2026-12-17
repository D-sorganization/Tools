"""Heat-exchanger-lmtd catalog metadata (Tools #6019).

Kept beside ``catalog.py`` so the shared catalog stays within its LOC
budget, mirroring ``electrode_catalog.py``.
"""

from __future__ import annotations

from typing import Any

from ..contracts.heat_exchanger_lmtd import (
    HeatExchangerLmtdRequest,
    HeatExchangerLmtdResponse,
)
from .spec import WorkedExample

HEAT_EXCHANGER_LMTD_ENTRY: dict[str, Any] = {
    "id": "heat-exchanger-lmtd",
    "title": "Heat exchanger LMTD and required area",
    "category": "process",
    "request_model": HeatExchangerLmtdRequest,
    "response_model": HeatExchangerLmtdResponse,
    "maturity": "beta",
    "formula_ids": (),
    "units": {
        "arrangement": "—",
        "hot_mass_flow": "kg/s|kg/h|lb/h",
        "hot_cp": "J/(kg*K)|kJ/(kg*K)|BTU/(lb*degF)",
        "t_hot_in": "K|degC|degF",
        "t_hot_out": "K|degC|degF",
        "t_cold_in": "K|degC|degF",
        "t_cold_out": "K|degC|degF",
        "overall_u": "W/(m2*K)|BTU/(h*ft2*degF)",
        "correction_factor_f": "—",
    },
    "worked_example": WorkedExample(
        request={
            "arrangement": "COUNTER_CURRENT",
            "hot_mass_flow": {"value": 2.0, "unit": "kg/s"},
            "hot_cp": {"value": 4.18, "unit": "kJ/(kg*K)"},
            "t_hot_in": {"value": 100.0, "unit": "degC"},
            "t_hot_out": {"value": 60.0, "unit": "degC"},
            "t_cold_in": {"value": 20.0, "unit": "degC"},
            "t_cold_out": {"value": 80.0, "unit": "degC"},
            "overall_u": {"value": 1000.0, "unit": "W/(m2*K)"},
            "correction_factor_f": 1.0,
        },
        response_summary={"heat_duty.value": 334400.0, "lmtd.value": "~28.8539"},
    ),
    "route_subpath": "",
}

__all__ = ["HEAT_EXCHANGER_LMTD_ENTRY"]

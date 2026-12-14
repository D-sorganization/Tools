"""Financial-analysis catalog metadata (Tools #6020).

Kept beside ``catalog.py`` so the shared catalog stays within its LOC
budget, mirroring ``heat_exchanger_catalog.py``.
"""

from __future__ import annotations

from typing import Any

from ..contracts.financial import FinancialRequest, FinancialResponse
from .spec import WorkedExample

FINANCIAL_ENTRY: dict[str, Any] = {
    "id": "financial",
    "title": "Financial analysis",
    "category": "economics",
    "request_model": FinancialRequest,
    "response_model": FinancialResponse,
    "maturity": "stable",
    "formula_ids": (),
    "units": {
        "plant_capacity_tpd": "ton/day",
        "operating_days_per_year": "day/year",
        "capacity_utilization": "—",
        "product_price_per_ton": "USD/ton",
        "byproduct_revenue_per_ton": "USD/ton",
        "byproduct_yield_factor": "—",
        "feedstock_cost_per_ton": "USD/ton",
        "labor_cost_per_ton": "USD/ton",
        "utilities_cost_per_ton": "USD/ton",
        "maintenance_cost_per_ton": "USD/ton",
        "consumables_cost_per_ton": "USD/ton",
        "fixed_labor_cost_annual": "USD/year",
        "insurance_annual": "USD/year",
        "property_tax_annual": "USD/year",
        "admin_overhead_annual": "USD/year",
        "total_capital_investment": "USD",
        "debt_ratio": "—",
        "interest_rate": "—",
        "depreciation_years": "year",
        "tax_rate": "—",
        "baghouse_operating_cost_per_ton": "USD/ton",
        "scrubber_operating_cost_per_ton": "USD/ton",
        "glass_raw_material_cost_per_ton": "USD/ton",
        "projection_years": "year",
    },
    "worked_example": WorkedExample(
        request={
            "plant_capacity_tpd": 100.0,
            "operating_days_per_year": 330,
            "capacity_utilization": 0.85,
            "product_price_per_ton": 500.0,
            "feedstock_cost_per_ton": 100.0,
            "total_capital_investment": 1_000_000.0,
        },
        response_summary={"results.total_revenue": "> 0"},
    ),
    "route_subpath": "",
}

__all__ = ["FINANCIAL_ENTRY"]

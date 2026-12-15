"""Thermal-profile catalog metadata (Tools #6020).

Kept beside ``catalog.py`` so the shared catalog stays within its LOC
budget, mirroring ``heat_exchanger_catalog.py``.
"""

from __future__ import annotations

from typing import Any

from ..contracts.thermal_profile import ThermalProfileRequest, ThermalProfileResponse
from .spec import WorkedExample

THERMAL_PROFILE_ENTRY: dict[str, Any] = {
    "id": "thermal-profile",
    "title": "Thermal profile prediction",
    "category": "process",
    "request_model": ThermalProfileRequest,
    "response_model": ThermalProfileResponse,
    "maturity": "stable",
    "formula_ids": (),
    "units": {
        "thermal_mass_j_per_k": "J/K",
        "heat_loss_coeff_w_per_k": "W/K",
        "power_w": "W",
        "t_end_s": "s",
        "initial_temp_c": "degC",
        "ambient_temp_c": "degC",
        "power_profile": "—",
        "ramp_rate_w_per_s": "W/s",
        "step_time_s": "s",
        "t_start_s": "s",
        "num_points": "—",
    },
    "worked_example": WorkedExample(
        request={
            "thermal_mass_j_per_k": 1_000_000.0,
            "heat_loss_coeff_w_per_k": 50.0,
            "initial_temp_c": 25.0,
            "ambient_temp_c": 20.0,
            "power_w": 50_000.0,
            "t_end_s": 3600.0,
        },
        response_summary={"final_temp_c": "> initial"},
    ),
    "route_subpath": "",
}

__all__ = ["THERMAL_PROFILE_ENTRY"]

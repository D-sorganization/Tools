"""Electrode-advancement catalog metadata.

The shared registry catalog stays inside the 500 LOC budget by keeping this
record beside it. The router still binds the handler when it imports the catalog.
"""

from __future__ import annotations

from typing import Any

from ..contracts.electrode_advancement import (
    ElectrodeAdvancementRequest,
    ElectrodeAdvancementResponse,
)
from .spec import WorkedExample

_ENTRY_ID = "electrode-advancement"
_WORKED_RATE_IN_PER_KAH = 0.5
_WORKED_CURRENT_KA = 20.0
_WORKED_TIME_HRS = 2.0
_WORKED_CONSUMPTION_IN = 20.0
_REQUIRED_FIELDS = (
    "id",
    "title",
    "category",
    "request_model",
    "response_model",
    "maturity",
    "formula_ids",
    "units",
    "worked_example",
)


def _require_electrode_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Return ``entry`` when it matches the shared electrode contract.

    Preconditions: ``entry`` contains the fields ``CalculatorSpec`` reads, and
    its models are the electrode request and response types.
    Postcondition: the id is ``electrode-advancement`` and the worked example
    is a ``WorkedExample``.
    """
    if not isinstance(entry, dict):
        raise TypeError("electrode catalog entry must be a dict")
    missing = [name for name in _REQUIRED_FIELDS if name not in entry]
    if missing:
        raise ValueError(f"electrode catalog entry missing fields: {missing}")
    if entry["id"] != _ENTRY_ID:
        raise ValueError(f"electrode catalog id must be {_ENTRY_ID!r}")
    if entry["request_model"] is not ElectrodeAdvancementRequest:
        raise TypeError("request_model must be ElectrodeAdvancementRequest")
    if entry["response_model"] is not ElectrodeAdvancementResponse:
        raise TypeError("response_model must be ElectrodeAdvancementResponse")
    if not isinstance(entry["worked_example"], WorkedExample):
        raise TypeError("worked_example must be a WorkedExample")
    return entry


ELECTRODE_ADVANCEMENT_ENTRY: dict[str, Any] = _require_electrode_entry(
    {
        "id": _ENTRY_ID,
        "title": "Electrode consumption at constant current",
        "category": "process",
        "request_model": ElectrodeAdvancementRequest,
        "response_model": ElectrodeAdvancementResponse,
        "maturity": "beta",
        "formula_ids": (),
        "units": {
            "consumption_rate_in_per_kah": "in/(kA*h)",
            "current_ka": "kA",
            "time_hrs": "h",
        },
        "worked_example": WorkedExample(
            request={
                "consumption_rate_in_per_kah": _WORKED_RATE_IN_PER_KAH,
                "current_ka": _WORKED_CURRENT_KA,
                "time_hrs": _WORKED_TIME_HRS,
            },
            response_summary={"consumption_in": _WORKED_CONSUMPTION_IN},
        ),
    }
)

__all__ = ["ELECTRODE_ADVANCEMENT_ENTRY"]

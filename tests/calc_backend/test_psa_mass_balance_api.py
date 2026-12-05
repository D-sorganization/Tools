"""Two-stage PSA mass-balance REST/MCP contract (epic #6019).

The oracle is the Excel base case already locked by the PSA model tests:
full stage-2 tail recycle, no product recycle, 1100 SCFM default feed.
"""

from __future__ import annotations

import pytest
from calc_backend.app import app
from calc_backend.mcp_server import _run_calculator
from calc_backend.registry.store import describe_calculator
from fastapi.testclient import TestClient

CALCULATOR_ID = "psa-mass-balance"
PATH = "/api/calc/psa-mass-balance"
BASE_CASE = {
    "total_feed_scfm": 1100.0,
    "s2_tail_recycle_frac": 1.0,
    "product_recycle_frac": 0.0,
}

# Excel reference for the default component slate at the base-case recycles.
EXCEL_REFERENCE = {
    "h2_recovery_pct": 79.47548460661345,
    "h2_purity_pct": 99.99943514578405,
    "total_net_product_scfm": 280.4266315767112,
    "total_exhaust_scfm": 819.5733684232889,
    "total_s2_tail_vent_scfm": 0.0,
    "s2_tail_h2_pct": 75.75448502421742,
    "s2_tail_o2_pct": 1.9744831882956226,
}

# Tail hydrogen is above the rich limit while oxygen stays under 2 percent.
BASE_CASE_FLAMMABILITY = "Caution-Rich"


def test_discovery_schema_units_and_worked_example() -> None:
    """One typed contract supplies REST and MCP metadata."""
    description = describe_calculator(CALCULATOR_ID)
    operation = app.openapi()["paths"][PATH]["post"]
    request_ref = operation["requestBody"]["content"]["application/json"]["schema"]
    name = request_ref["$ref"].rsplit("/", 1)[-1]
    assert description["request_schema"] == app.openapi()["components"]["schemas"][name]
    fields = {field["name"]: field for field in description["request_fields"]}
    assert fields["total_feed_scfm"]["units"] == "SCFM"
    assert fields["total_feed_scfm"]["valid_range"]["exclusiveMinimum"] == 0
    assert description["worked_example"]["request"] == BASE_CASE
    assert description["formula_ids"] == []
    listing = TestClient(app).get("/api/calc/endpoints").json()["calculators"]
    assert f"POST {PATH}" in listing


def test_base_case_matches_excel_on_rest_and_mcp() -> None:
    """REST and MCP return the same Excel-referenced stream metrics."""
    response = TestClient(app).post(PATH, json=BASE_CASE)
    assert response.status_code == 200, response.text
    body = response.json()
    for key, expected in EXCEL_REFERENCE.items():
        assert body[key] == pytest.approx(expected, rel=1e-9, abs=1e-9)
    assert abs(body["mass_balance_error"]) < 1e-9
    assert body["flammability_status"] == BASE_CASE_FLAMMABILITY
    result = _run_calculator(CALCULATOR_ID, BASE_CASE)
    assert result["status"] == "SUCCEEDED", result
    assert result["outputs"] == body
    assert result["units"]["total_feed_scfm"] == "SCFM"
    assert result["provenance"]["calculation_status"] == "verified-unapproved"
    assert result["provenance"]["formula_ids"] == []


def test_omitted_recycles_use_the_excel_base_case() -> None:
    """Defaults are full tail recycle and no product recycle."""
    response = TestClient(app).post(PATH, json={"total_feed_scfm": 1100.0})
    assert response.status_code == 200, response.text
    explicit = TestClient(app).post(PATH, json=BASE_CASE)
    assert response.json() == explicit.json()


@pytest.mark.parametrize(
    "inputs",
    [
        {"total_feed_scfm": 0.0},
        {"total_feed_scfm": -1.0},
        {"total_feed_scfm": 1100.0, "s2_tail_recycle_frac": 1.1},
        {"total_feed_scfm": 1100.0, "product_recycle_frac": -0.01},
        {"total_feed_scfm": "NaN"},
        {"total_feed_scfm": "Infinity"},
        {**BASE_CASE, "unexpected": 1},
        {},
        {
            "total_feed_scfm": 1100.0,
            "components": [
                {
                    "name": "N2",
                    "feed_pct": 100.0,
                    "stage1_removal_pct": 10.0,
                    "stage2_removal_pct": 10.0,
                }
            ],
        },
        {
            "total_feed_scfm": 1100.0,
            "s2_tail_recycle_frac": 1.0,
            "product_recycle_frac": 1.0,
            "components": [
                {
                    "name": "H2",
                    "feed_pct": 50.0,
                    "stage1_removal_pct": 0.0,
                    "stage2_removal_pct": 0.0,
                },
                {
                    "name": "O2",
                    "feed_pct": 50.0,
                    "stage1_removal_pct": 0.0,
                    "stage2_removal_pct": 0.0,
                },
            ],
        },
    ],
)
def test_invalid_inputs_rejected_by_both_projections(inputs: dict[str, object]) -> None:
    """Schema errors and singular balances fail closed on REST and MCP."""
    assert TestClient(app).post(PATH, json=inputs).status_code == 422
    result = _run_calculator(CALCULATOR_ID, inputs)
    assert result["status"] == "FAILED"
    assert result["errors"]

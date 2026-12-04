"""Ideal-gas mixture properties REST/MCP contract (epic #6019)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from calc_backend.app import app
from calc_backend.mcp_server import _run_calculator
from calc_backend.registry.store import describe_calculator
from fastapi.testclient import TestClient

pytestmark = pytest.mark.unit

CALCULATOR_ID = "thermo-properties"
PATH = "/api/calc/thermo-properties"
# CODATA 2018 R and the engine's 298.15 K / 101325 Pa departure state.
_R_J_PER_MOL_K = 8.314462618
_T_REF_K = 298.15
_P_REF_PA = 101325.0
_CELSIUS_OFFSET = 273.15
_KPA_TO_PA = 1000.0
_G_PER_KG = 1000.0
# Published constant-Cp table in thermo_properties.py (g/mol, J/(mol·K) at 298 K).
_MW_G_PER_MOL = {"N2": 28.014, "O2": 31.998, "CO2": 44.009, "H2O": 18.015}
_CP_J_PER_MOL_K = {"N2": 29.12, "O2": 29.38, "CO2": 37.13, "H2O": 33.59}
_AIR = {
    "temperature_c": 25.0,
    "pressure_kpa": 101.325,
    "composition": {"N2": 0.79, "O2": 0.21},
}


def _normalize(composition: dict[str, float]) -> dict[str, float]:
    total = sum(composition.values())
    return {species: fraction / total for species, fraction in composition.items()}


def _mixing_entropy(fractions: dict[str, float]) -> float:
    return -_R_J_PER_MOL_K * sum(
        fraction * math.log(fraction)
        for fraction in fractions.values()
        if fraction > 0.0
    )


def _ideal_gas(
    temperature_c: float, pressure_kpa: float, composition: dict[str, float]
) -> dict[str, float]:
    """Constant-Cp ideal-gas departure from 298.15 K and 101325 Pa."""
    fractions = _normalize(composition)
    heat_capacity = sum(
        fractions[species] * _CP_J_PER_MOL_K[species] for species in fractions
    )
    heat_capacity_v = heat_capacity - _R_J_PER_MOL_K
    temperature_k = temperature_c + _CELSIUS_OFFSET
    pressure_pa = pressure_kpa * _KPA_TO_PA
    molar_volume = _R_J_PER_MOL_K * temperature_k / pressure_pa
    molecular_weight = sum(
        fractions[species] * _MW_G_PER_MOL[species] for species in fractions
    )
    enthalpy = heat_capacity * (temperature_k - _T_REF_K)
    entropy = (
        heat_capacity * math.log(temperature_k / _T_REF_K)
        - _R_J_PER_MOL_K * math.log(pressure_pa / _P_REF_PA)
        + _mixing_entropy(fractions)
    )
    return {
        "temperature_k": temperature_k,
        "pressure_pa": pressure_pa,
        "molecular_weight_g_mol": molecular_weight,
        "molar_volume_m3_mol": molar_volume,
        "density_kg_m3": (molecular_weight / _G_PER_KG) / molar_volume,
        "enthalpy_j_mol": enthalpy,
        "entropy_j_molk": entropy,
        "gibbs_energy_j_mol": enthalpy - temperature_k * entropy,
        "cp_j_molk": heat_capacity,
        "cv_j_molk": heat_capacity_v,
        "gamma": heat_capacity / heat_capacity_v,
    }


def _post(payload: dict[str, object]) -> Any:
    return TestClient(app).post(PATH, json=payload)


def test_discovery_schema_units_bounds_and_worked_example() -> None:
    """One typed contract supplies REST and MCP metadata."""
    description = describe_calculator(CALCULATOR_ID)
    operation = app.openapi()["paths"][PATH]["post"]
    request_ref = operation["requestBody"]["content"]["application/json"]["schema"]
    name = request_ref["$ref"].rsplit("/", 1)[-1]
    schemas = app.openapi()["components"]["schemas"]
    assert description["request_schema"] == schemas[name]
    fields = {field["name"]: field for field in description["request_fields"]}
    assert fields["temperature_c"]["units"] == "degC"
    assert fields["temperature_c"]["valid_range"]["exclusiveMinimum"] == -273.15
    assert fields["pressure_kpa"]["units"] == "kPa"
    assert fields["pressure_kpa"]["valid_range"]["exclusiveMinimum"] == 0.0
    assert fields["composition"]["units"] == "mol fraction"
    density = description["response_schema"]["properties"]["density_kg_m3"]
    assert density["description"].endswith("[kg/m3]")
    assert description["worked_example"]["request"] == _AIR
    listed = TestClient(app).get("/api/calc/endpoints").json()["calculators"]
    assert f"POST {PATH}" in listed


@pytest.mark.parametrize(
    "payload",
    [
        {
            "temperature_c": 25.0,
            "pressure_kpa": 101.325,
            "composition": {"N2": 1.0},
        },
        _AIR,
        {
            "temperature_c": 500.0,
            "pressure_kpa": 200.0,
            "composition": {"CO2": 10.0, "H2O": 20.0, "N2": 70.0},
        },
    ],
)
def test_mixture_matches_constant_cp_ideal_gas(payload: dict[str, object]) -> None:
    composition = payload["composition"]
    assert isinstance(composition, dict)
    expected = _ideal_gas(
        float(payload["temperature_c"]),
        float(payload["pressure_kpa"]),
        composition,
    )
    response = _post(payload)
    assert response.status_code == 200, response.text
    body = response.json()
    for name, value in expected.items():
        assert body[name] == pytest.approx(value), name
    assert body["gibbs_energy_j_mol"] == pytest.approx(
        body["enthalpy_j_mol"] - body["temperature_k"] * body["entropy_j_molk"]
    )
    assert body["database_used"] == "ideal_gas"
    result = _run_calculator(CALCULATOR_ID, payload)
    assert result["status"] == "SUCCEEDED", result
    assert result["outputs"] == body
    assert result["units"]["pressure_kpa"] == "kPa"
    assert result["provenance"]["calculation_status"] == "verified-unapproved"


def test_percentage_composition_matches_mole_fractions() -> None:
    percent = dict(_AIR)
    percent["composition"] = {"N2": 79.0, "O2": 21.0}
    mole = _post(_AIR)
    scaled = _post(percent)
    assert mole.status_code == 200 and scaled.status_code == 200
    assert scaled.json()["density_kg_m3"] == pytest.approx(mole.json()["density_kg_m3"])
    assert scaled.json()["entropy_j_molk"] == pytest.approx(
        mole.json()["entropy_j_molk"]
    )


@pytest.mark.parametrize(
    "override",
    [
        {"temperature_c": -273.15},
        {"temperature_c": "NaN"},
        {"pressure_kpa": 0.0},
        {"pressure_kpa": -1.0},
        {"composition": {}},
        {"composition": {"N2": -0.1}},
        {"composition": {"N2": 0.0}},
        {"unexpected": 1},
        {},
    ],
)
def test_invalid_inputs_rejected_by_both_projections(
    override: dict[str, object],
) -> None:
    payload = {} if override == {} else {**_AIR, **override}
    assert _post(payload).status_code == 422
    result = _run_calculator(CALCULATOR_ID, payload)
    assert result["status"] == "FAILED"
    assert result["errors"]


def test_non_finite_composition_fraction_fails_closed() -> None:
    payload = dict(_AIR)
    payload["composition"] = {"N2": float("nan")}
    result = _run_calculator(CALCULATOR_ID, payload)
    assert result["status"] == "FAILED", result
    errors = result["errors"]
    assert isinstance(errors, list)
    assert any("composition" in str(err.get("field")) for err in errors)


def test_unknown_species_fail_closed() -> None:
    payload = dict(_AIR)
    payload["composition"] = {"Xe": 1.0}
    response = _post(payload)
    assert response.status_code == 422
    assert "unknown species" in response.text
    result = _run_calculator(CALCULATOR_ID, payload)
    assert result["status"] == "FAILED"
    errors = result["errors"]
    assert isinstance(errors, list)
    text = " ".join(
        str(err.get("problem") or err.get("message") or "") for err in errors
    )
    assert "unknown species" in text

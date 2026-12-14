"""Units safety audit for the CalculatorSpec catalog (issue #6020).

Every request field of every registered calculator must carry an explicit
unit (or an explicit dimensionless marker) in the catalog, so REST/MCP
``describe`` output cannot silently omit units for a physical field.
Worked examples must validate against the request model.
"""

from __future__ import annotations

import pytest
from calc_backend.registry.catalog import CATALOG
from calc_backend.registry.store import _field_metadata, validate_units_coverage

# Bare "C" is ambiguous (coulomb vs degrees Celsius); catalog uses "degC".
_AMBIGUOUS_UNITS = {"C", ""}


def test_every_request_field_has_explicit_units() -> None:
    failures: dict[str, list[str]] = {}
    for calculator_id, entry in CATALOG.items():
        model_fields = set(entry["request_model"].model_fields)
        declared = set(entry["units"])
        missing = sorted(model_fields - declared)
        stale = sorted(declared - model_fields)
        problems = [f"missing units: {missing}"] if missing else []
        if stale:
            problems.append(f"stale units for unknown fields: {stale}")
        if problems:
            failures[calculator_id] = problems
    assert not failures, f"units coverage failures: {failures}"


def test_units_are_nonempty_and_unambiguous() -> None:
    for calculator_id, entry in CATALOG.items():
        for field, unit in entry["units"].items():
            assert isinstance(unit, str) and unit.strip(), (
                f"{calculator_id}.{field}: unit must be a non-empty string"
            )
            assert unit not in _AMBIGUOUS_UNITS, (
                f"{calculator_id}.{field}: ambiguous unit {unit!r}; use 'degC'"
            )


def test_describe_metadata_never_leaves_units_blank() -> None:
    for calculator_id, entry in CATALOG.items():
        metadata = _field_metadata(entry["request_model"], dict(entry["units"]))
        blanks = [f.name for f in metadata if not f.units]
        assert not blanks, (
            f"{calculator_id}: blank units in describe metadata: {blanks}"
        )


def test_worked_examples_validate_against_request_model() -> None:
    for entry in CATALOG.values():
        entry["request_model"].model_validate(entry["worked_example"].request)


def test_validate_units_coverage_rejects_incomplete_catalog() -> None:
    entry = CATALOG["wgs-reactor"]
    incomplete = {k: v for k, v in entry["units"].items() if k != "pressure_bar"}
    with pytest.raises(ValueError, match="pressure_bar"):
        validate_units_coverage("wgs-reactor", entry["request_model"], incomplete)
    with pytest.raises(ValueError, match="stale"):
        validate_units_coverage(
            "wgs-reactor",
            entry["request_model"],
            {**dict(entry["units"]), "bogus_field": "m"},
        )
    # Complete catalog entries pass.
    validate_units_coverage("wgs-reactor", entry["request_model"], dict(entry["units"]))

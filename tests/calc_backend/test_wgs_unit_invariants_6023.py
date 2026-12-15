"""Unit and Design-by-Contract invariants for the WGS reactor calculator (#6023).

Three defects were reachable through the shared contract that both the REST and
the MCP projection build on:

* ``inlet_composition`` accepted any string key, while
  :meth:`WGSReactorEngine._prepare_initial_moles` reads only ``CO``/``H2O``/
  ``CO2``/``H2`` through ``dict.get``. A species outside that vocabulary (or a
  lower-case ``co``) was dropped from the mole balance silently, so the caller
  got HTTP 200 for a feed the calculator never saw.
* The output models were plain ``BaseModel``, so a contract built straight from
  engine output could carry NaN/Infinity -- ``h2_co_ratio`` is literally
  ``float("inf")`` when no CO remains -- where JSON renders ``null``.
* ``reactor_volume_m3`` and the ``diameter_m``/``length_m`` pair describe the
  same cylinder, and nothing checked that they agreed. That is exactly the scale
  error class TOOLS-10 (#5801) put in this calculator.

Negative CO conversion is legitimate (reverse shift), so the conversion bound is
one-sided on purpose -- see
:meth:`TestWGSNominalPathUnchanged.test_reverse_shift_negative_conversion_stays_valid`.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")
pytest.importorskip("calc_backend", reason="calc_backend not installed")

from calc_backend.app import app  # noqa: E402
from calc_backend.contracts.wgs_reactor import (  # noqa: E402
    WGSEquilibriumOut,
    WGSReactorRequest,
    WGSSizingOut,
)
from calc_backend.mcp_server import _run_calculator  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)

_ENDPOINT = "/api/calc/wgs-reactor"
_CALCULATOR_ID = "wgs-reactor"
_BASE: dict[str, Any] = {
    "inlet_composition": {"CO": 40.0, "H2": 30.0, "CO2": 10.0, "H2O": 20.0},
    "temperature_k": 600.0,
    "pressure_bar": 20.0,
}

_EQUILIBRIUM_OUT: dict[str, Any] = {
    "conversion_pct": 95.0,
    "composition": {"CO": 1.0, "H2O": 21.0, "CO2": 29.0, "H2": 49.0},
    "h2_co_ratio": 49.0,
    "equilibrium_constant": 4.5,
    "heat_released_kj": 1560.0,
}

_SIZING_DIAMETER_M = 0.682
_SIZING_LENGTH_M = 2.046


def _volume_from_cylinder(diameter_m: float, length_m: float) -> float:
    """Recompute the sizing volume independently from its own geometry."""
    return math.pi / 4.0 * diameter_m**2 * length_m


_SIZING_VOLUME_M3 = _volume_from_cylinder(_SIZING_DIAMETER_M, _SIZING_LENGTH_M)
_SIZING_OUT: dict[str, Any] = {
    "reactor_volume_m3": _SIZING_VOLUME_M3,
    "catalyst_volume_m3": 0.8 * _SIZING_VOLUME_M3,
    "diameter_m": _SIZING_DIAMETER_M,
    "length_m": _SIZING_LENGTH_M,
    "heat_duty_kw": 12.9,
    "ghsv": 3000.0,
}


def _composition_with(**overrides: float) -> dict[str, float]:
    """Return the nominal outlet composition with ``overrides`` applied."""
    return {**_EQUILIBRIUM_OUT["composition"], **overrides}


class TestWGSInletCompositionVocabulary:
    """Precondition: every species the caller declares must reach the balance."""

    def test_species_outside_the_wgs_system_is_rejected(self) -> None:
        payload = {**_BASE, "inlet_composition": {"CO": 40.0, "CH4": 10.0}}
        with pytest.raises(ValidationError, match="CH4"):
            WGSReactorRequest(**payload)

    def test_lower_case_species_is_rejected_because_the_engine_drops_it(self) -> None:
        payload = {**_BASE, "inlet_composition": {"co": 40.0, "H2O": 20.0}}
        with pytest.raises(ValidationError, match="co"):
            WGSReactorRequest(**payload)

    def test_negative_molar_amount_is_rejected(self) -> None:
        payload = {**_BASE, "inlet_composition": {"CO": -1.0, "H2O": 20.0}}
        with pytest.raises(ValidationError, match="CO"):
            WGSReactorRequest(**payload)

    def test_canonical_feed_is_still_accepted(self) -> None:
        assert WGSReactorRequest(**_BASE).inlet_composition["CO"] == 40.0

    def test_empty_feed_is_still_accepted_as_zero_conversion(self) -> None:
        """The engine defines an empty feed as zero conversion, not an error."""
        assert WGSReactorRequest(**{**_BASE, "inlet_composition": {}})

    def test_rest_reports_422_for_a_dropped_species(self) -> None:
        payload = {**_BASE, "inlet_composition": {"CO": 40.0, "CH4": 10.0}}
        response = client.post(_ENDPOINT, json=payload)
        assert response.status_code == 422
        assert "CH4" in response.text

    def test_mcp_reports_failed_for_a_dropped_species(self) -> None:
        payload = {**_BASE, "inlet_composition": {"CO": 40.0, "CH4": 10.0}}
        result = _run_calculator(_CALCULATOR_ID, payload)
        assert result["status"] == "FAILED", result
        assert "CH4" in json.dumps(result["errors"])


class TestWGSOutputFiniteness:
    """Postcondition: the output contract is non-finite-safe like the input."""

    @pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
    def test_equilibrium_rejects_non_finite_ratio(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            WGSEquilibriumOut(**{**_EQUILIBRIUM_OUT, "h2_co_ratio": bad})

    @pytest.mark.parametrize("bad", [math.inf, math.nan])
    def test_equilibrium_rejects_non_finite_composition(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            WGSEquilibriumOut(
                **{**_EQUILIBRIUM_OUT, "composition": _composition_with(CO=bad)}
            )

    def test_sizing_rejects_non_finite_volume(self) -> None:
        with pytest.raises(ValidationError):
            WGSSizingOut(**{**_SIZING_OUT, "reactor_volume_m3": math.inf})


class TestWGSPhysicalRangeInvariants:
    """Postconditions on published magnitudes, in the units the names claim."""

    def test_conversion_above_full_conversion_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            WGSEquilibriumOut(**{**_EQUILIBRIUM_OUT, "conversion_pct": 120.0})

    def test_composition_above_mol_percent_window_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            WGSEquilibriumOut(
                **{**_EQUILIBRIUM_OUT, "composition": _composition_with(CO=140.0)}
            )

    def test_composition_below_zero_mol_percent_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            WGSEquilibriumOut(
                **{**_EQUILIBRIUM_OUT, "composition": _composition_with(H2=-0.5)}
            )

    def test_non_positive_equilibrium_constant_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            WGSEquilibriumOut(**{**_EQUILIBRIUM_OUT, "equilibrium_constant": 0.0})

    def test_negative_h2_co_ratio_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            WGSEquilibriumOut(**{**_EQUILIBRIUM_OUT, "h2_co_ratio": -1.0})

    @pytest.mark.parametrize("field", ["reactor_volume_m3", "diameter_m", "ghsv"])
    def test_sizing_dimensions_must_be_positive(self, field: str) -> None:
        with pytest.raises(ValidationError):
            WGSSizingOut(**{**_SIZING_OUT, field: 0.0})

    def test_catalyst_volume_cannot_exceed_the_reactor_volume(self) -> None:
        with pytest.raises(ValidationError):
            WGSSizingOut(**{**_SIZING_OUT, "catalyst_volume_m3": 10.0})


class TestWGSSizingUnitConsistency:
    """The reported volume must be the volume of the reported cylinder."""

    def test_volume_inflated_against_its_geometry_is_rejected(self) -> None:
        inflated = {
            **_SIZING_OUT,
            "reactor_volume_m3": _volume_from_cylinder(
                _SIZING_DIAMETER_M, _SIZING_LENGTH_M
            )
            * 22.4,
        }
        with pytest.raises(ValidationError):
            WGSSizingOut(**inflated)

    def test_self_consistent_geometry_is_accepted(self) -> None:
        volume = _volume_from_cylinder(_SIZING_DIAMETER_M, _SIZING_LENGTH_M)
        sizing = WGSSizingOut(**{**_SIZING_OUT, "reactor_volume_m3": volume})
        assert sizing.reactor_volume_m3 == pytest.approx(volume, rel=1e-12)


class TestWGSUnitsAreHonest:
    """``inlet_composition`` is a molar-amount basis, not a percentage."""

    def test_conversion_is_independent_of_the_declared_basis(self) -> None:
        """The same ratios on a 100 and a 1 basis give identical conversion.

        The engine normalizes the feed, so calling the field ``mol%`` was wrong
        and its worked example already summed to 1.0 rather than 100.
        """
        hundred = client.post(_ENDPOINT, json=_BASE)
        unit_basis = client.post(
            _ENDPOINT,
            json={
                **_BASE,
                "inlet_composition": {
                    key: value / 100.0
                    for key, value in _BASE["inlet_composition"].items()
                },
            },
        )
        assert hundred.status_code == 200, hundred.text
        assert unit_basis.status_code == 200, unit_basis.text
        assert hundred.json()["equilibrium"]["conversion_pct"] == pytest.approx(
            unit_basis.json()["equilibrium"]["conversion_pct"], rel=1e-12
        )

    def test_catalog_declares_a_molar_amount_for_the_feed(self) -> None:
        from calc_backend.registry.catalog import CATALOG

        assert CATALOG["wgs-reactor"]["units"]["inlet_composition"] == "mol"


class TestWGSPostconditionIsWired:
    """A breached postcondition must reach the caller as 422, not a 500."""

    def test_endpoint_rejects_conversion_above_full_conversion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import shared.python.sidekick.process_calculators as process_calculators

        class _ImpossibleEngine:
            """Engine stand-in whose equilibrium result breaks the contract."""

            def calculate_equilibrium_composition(
                self, **_kwargs: Any
            ) -> dict[str, Any]:
                return {
                    "conversion": 140.0,
                    "composition": _composition_with(),
                    "h2_co_ratio": 49.0,
                    "equilibrium_constant": 4.5,
                    "heat_released": 1560.0,
                }

        monkeypatch.setattr(process_calculators, "WGSReactorEngine", _ImpossibleEngine)
        response = client.post(_ENDPOINT, json=_BASE)
        assert response.status_code == 422, response.text
        assert "conversion_pct" in response.text


class TestWGSNominalPathUnchanged:
    """Guards: the tightened contract must not reject a physical request."""

    def test_nominal_request_still_succeeds(self) -> None:
        response = client.post(_ENDPOINT, json={**_BASE, "feed_rate_kmol_hr": 100.0})
        assert response.status_code == 200, response.text
        body = response.json()
        equilibrium = body["equilibrium"]
        assert 0.0 <= equilibrium["conversion_pct"] <= 100.0
        assert all(
            0.0 <= value <= 100.0 for value in equilibrium["composition"].values()
        )
        sizing = body["sizing"]
        assert sizing is not None
        assert sizing["reactor_volume_m3"] == pytest.approx(
            _volume_from_cylinder(sizing["diameter_m"], sizing["length_m"]), rel=1e-6
        )

    def test_reverse_shift_negative_conversion_stays_valid(self) -> None:
        """A CO2/H2-rich feed shifts backwards; negative conversion is physical."""
        payload = {
            **_BASE,
            "inlet_composition": {"CO": 0.1, "H2": 49.9, "CO2": 50.0, "H2O": 0.1},
        }
        response = client.post(_ENDPOINT, json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["equilibrium"]["conversion_pct"] < 0.0

    def test_mcp_nominal_run_still_succeeds(self) -> None:
        result = _run_calculator(_CALCULATOR_ID, {**_BASE, "feed_rate_kmol_hr": 100.0})
        assert result["status"] == "SUCCEEDED", result
        assert result["units"]["inlet_composition"] == "mol"

"""Wave-2 (#6206) fail-closed guards for acid-gas dewpoint temperatures.

The pressure guard already fails closed on non-finite vapor/partial
pressures, but dewpoint temperatures from a present component (mole
fraction > 0) were mapped through ``_safe_float``: an engine overflow to
inf/NaN became JSON ``null`` on an HTTP 200 success. Dewpoints for absent
components are legitimately null and must stay that way.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from shared.python.calc_backend.app import app
from shared.python.sidekick.process_calculators.acid_gas_dewpoint_calculator import (
    AcidGasComposition,
    AcidGasDewpointCalculator,
    DewpointResult,
)

client = TestClient(app, raise_server_exceptions=False)

_ENDPOINT = "/api/calc/acid-gas-dewpoint"
_BASE = {
    "temperature_c": 25.0,
    "pressure_bar": 1.0,
    "h2o_fraction": 0.1,
}


def _result(**overrides: object) -> DewpointResult:
    """Build an engine result with finite pressures and overridable dewpoints."""
    fields: dict[str, object] = {
        "temperature_c": 25.0,
        "temperature_k": 298.15,
        "pressure_bar": 1.0,
        "pressure_pa": 100000.0,
        "composition": AcidGasComposition(h2o=0.1, hf=0.0, hcl=0.0, h2s=0.0),
        "h2o_dewpoint_c": 45.0,
        "hf_dewpoint_c": float("nan"),
        "hcl_dewpoint_c": float("nan"),
        "h2s_dewpoint_c": float("nan"),
        "overall_dewpoint_c": 45.0,
        "limiting_component": "H2O",
        "h2o_vapor_pressure_pa": 3157.0,
        "hf_vapor_pressure_pa": 121899.0,
        "hcl_vapor_pressure_pa": 3433809.0,
        "h2s_vapor_pressure_pa": 2032046.0,
        "h2o_partial_pressure_pa": 10000.0,
        "hf_partial_pressure_pa": 0.0,
        "hcl_partial_pressure_pa": 0.0,
        "h2s_partial_pressure_pa": 0.0,
        "dewpoint_margin_c": -20.0,
        "condensation_risk": "HIGH - Condensation occurring",
        "calculation_method": "antoine",
        "timestamp": datetime.now(),
        "warnings": [],
        "sources": [],
    }
    fields.update(overrides)
    return DewpointResult(**fields)  # type: ignore[arg-type]


def _patch_result(monkeypatch: pytest.MonkeyPatch, result: DewpointResult) -> None:
    monkeypatch.setattr(
        AcidGasDewpointCalculator,
        "calculate_dewpoint_mixture",
        lambda _self, **_kwargs: result,
    )


def test_present_component_dewpoint_overflow_fails_closed_6206(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A present component with inf dewpoint must fail closed, not 200/null."""
    _patch_result(
        monkeypatch,
        _result(
            h2o_dewpoint_c=float("inf"),
            overall_dewpoint_c=float("inf"),
            dewpoint_margin_c=float("-inf"),
        ),
    )
    response = client.post(_ENDPOINT, json=_BASE)
    assert response.status_code == 422, response.text
    assert "finite" in response.text


def test_present_component_nan_dewpoint_fails_closed_6206(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A present component with NaN dewpoint must fail closed, not 200/null."""
    _patch_result(
        monkeypatch,
        _result(
            h2o_dewpoint_c=float("nan"),
            overall_dewpoint_c=float("nan"),
            dewpoint_margin_c=float("nan"),
        ),
    )
    response = client.post(_ENDPOINT, json=_BASE)
    assert response.status_code == 422, response.text
    assert "finite" in response.text


def test_overall_dewpoint_overflow_fails_closed_6206(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-finite overall/margin must fail closed even if components are finite."""
    _patch_result(
        monkeypatch,
        _result(overall_dewpoint_c=float("inf"), dewpoint_margin_c=float("-inf")),
    )
    response = client.post(_ENDPOINT, json=_BASE)
    assert response.status_code == 422, response.text
    assert "finite" in response.text


def test_absent_component_nan_dewpoint_stays_null_6206() -> None:
    """Zero-fraction components legitimately report null dewpoints (200)."""
    response = client.post(_ENDPOINT, json=_BASE)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["overall_dewpoint_c"] == pytest.approx(45.878468244645774)
    assert body["components"]["HF"]["dewpoint_c"] is None
    assert body["components"]["HCl"]["dewpoint_c"] is None
    assert body["components"]["H2S"]["dewpoint_c"] is None


def test_all_absent_components_still_succeed_6206() -> None:
    """No present component: overall/margin null on 200 is legitimate."""
    response = client.post(_ENDPOINT, json={"temperature_c": 25.0, "pressure_bar": 1.0})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["overall_dewpoint_c"] is None
    assert body["dewpoint_margin_c"] is None

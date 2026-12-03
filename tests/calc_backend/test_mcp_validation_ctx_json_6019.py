"""Epic #6019: a model-validator rejection must return a JSON-safe FAILED envelope.

Pydantic records a ``ValueError`` raised inside a ``model_validator`` as
``ctx={"error": ValueError(...)}``. ``validation_problems`` copied that ``ctx``
verbatim into ``allowed_range``, so the MCP transport failed to serialize the
envelope ("Unable to serialize unknown type: ValueError") instead of returning
a structured FAILED result. Backward thermal-profile times reproduce it.
"""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field, ValidationError, model_validator

from shared.python.calc_backend import agent_api, mcp_server

BACKWARD_TIMES = {
    "thermal_mass_j_per_k": 1000.0,
    "heat_loss_coeff_w_per_k": 10.0,
    "initial_temp_c": 25.0,
    "ambient_temp_c": 20.0,
    "power_w": 0.0,
    "t_start_s": 10.0,
    "t_end_s": 5.0,
}


class _Window(BaseModel):
    low: float = Field(ge=0)
    high: float

    @model_validator(mode="after")
    def _ordered(self) -> _Window:
        if self.high <= self.low:
            raise ValueError("high must exceed low")
        return self


def _problems(raw: dict[str, float]) -> list[dict[str, object]]:
    with pytest.raises(ValidationError) as caught:
        _Window.model_validate(raw)
    return agent_api.validation_problems(caught.value)


@pytest.mark.unit
def test_model_validator_problem_is_json_serializable() -> None:
    problems = _problems({"low": 2.0, "high": 1.0})
    json.dumps(problems)
    assert problems[0]["field"] == "inputs"
    assert "high must exceed low" in str(problems[0]["problem"])
    assert problems[0]["allowed_range"] == {"error": "high must exceed low"}


@pytest.mark.unit
def test_field_constraint_context_is_preserved() -> None:
    problems = _problems({"low": -1.0, "high": 1.0})
    assert problems[0]["field"] == "low"
    assert problems[0]["allowed_range"] == {"ge": 0}


@pytest.mark.unit
def test_backward_thermal_times_return_structured_failed_envelope() -> None:
    mcp_server._ensure_registry()
    result = mcp_server._run_calculator("thermal-profile", BACKWARD_TIMES)
    json.dumps(result)
    assert result["status"] == "FAILED"
    assert "strictly greater" in str(result["errors"][0]["problem"])
    assert result["provenance"]["calculator_id"] == "thermal-profile"

"""JSON-safe 422 responses for calculator contract violations (Tools #6019, #6023).

FastAPI's default ``RequestValidationError`` handler echoes the rejected input
and pydantic's error context. When the rejected input is NaN or Infinity, or
the context holds the exception a ``model_validator`` raised, that body is not
JSON-serializable and the client receives HTTP 500 instead of 422.

The same fail-closed rule applies on the way out: when an engine result breaks a
response contract's postcondition, the endpoint has to answer 422, not let the
``ValidationError`` escape into a 500 with a pydantic dump in the log.
"""

from __future__ import annotations

import math
from typing import Any, TypeVar

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from .contracts.base import contract_problems

ContractModelT = TypeVar("ContractModelT", bound=BaseModel)


def _finite_or_text(value: float) -> float | str:
    return value if math.isfinite(value) else str(value)


_JSON_SAFE_ENCODERS: dict[Any, Any] = {float: _finite_or_text, BaseException: str}


async def json_safe_validation_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Return FastAPI's usual ``{"detail": [...]}`` 422 body, always serializable."""
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    detail = jsonable_encoder(errors, custom_encoder=_JSON_SAFE_ENCODERS)
    return JSONResponse(status_code=422, content={"detail": detail})


def install_validation_error_handler(app: FastAPI) -> None:
    """Register :func:`json_safe_validation_handler` for request validation errors."""
    app.add_exception_handler(RequestValidationError, json_safe_validation_handler)


def build_contract_stage(
    model: type[ContractModelT],
    values: dict[str, Any],
    *,
    stage: str,
) -> ContractModelT:
    """Build one calculator output stage, failing closed on a broken invariant.

    Args:
        model: The response contract for this stage.
        values: Engine outputs about to be published.
        stage: Stage name used in the 422 body (e.g. ``"sizing"``).

    Returns:
        The validated ``model`` instance.

    Raises:
        HTTPException: HTTP 422 listing every field whose postcondition failed,
            so a rejected result never reaches JSON as ``null`` or HTTP 500.
    """
    try:
        return model.model_validate(values)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": f"{stage} result violates its published contract",
                "problems": contract_problems(exc),
            },
        ) from exc

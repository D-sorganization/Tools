"""Shared base for calculator request contracts (Tools #6019 / #6206 / #6023).

One request contract feeds the REST, UI and MCP projections, so the
non-finite guard lives here once instead of in each endpoint.

The unit/vocabulary guards below raise directly instead of going through
``shared.python.contracts.require``: that helper honours the runtime ``DBC_LEVEL``
switch, while a published interchange contract has to fail closed on every
deployment, including one that runs with contracts relaxed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from numbers import Real
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, ValidationError

#: Slack for comparing a value against its own recomputation through a rounded
#: published conversion factor (the shared constants carry six significant
#: digits, so the round-trip error is around ``3e-8``).
UNIT_REL_TOL: Final[float] = 1e-5

#: Slack for comparing two quantities that share one formula and no rounded
#: constant, i.e. pure floating-point reassociation.
GEOMETRY_REL_TOL: Final[float] = 1e-9


class FiniteRequest(BaseModel):
    """Request base that rejects NaN/Infinity and undeclared fields.

    Pydantic's ``gt``/``ge`` bounds accept ``inf`` and an unbounded ``float``
    accepts ``nan``; without this, calculators answered such inputs with
    SUCCEEDED and non-finite outputs instead of failing closed.
    ``extra="forbid"`` likewise makes the published JSON Schema strict
    (``additionalProperties: false``), so a typo'd input name over REST or
    MCP fails closed instead of being silently dropped (#6021 audit).
    """

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class FiniteResponse(BaseModel):
    """Response base that rejects NaN and +/-Infinity in every float field.

    Mirrors ``FiniteRequest`` for outputs: a plain ``BaseModel`` permits
    inf/NaN, which serialize as ``null`` and silently break the contract.
    """

    model_config = ConfigDict(allow_inf_nan=False)


def _iter_non_finite(value: Any, path: str) -> Iterator[str]:
    """Yield the dotted path of every non-finite number nested in ``value``.

    Mappings contribute ``path.key`` segments and sequences ``path[index]``,
    so a caller sees exactly which nested output overflowed.
    """
    if isinstance(value, bool):
        return
    if isinstance(value, Real):
        if not math.isfinite(float(value)):
            yield path or "<root>"
    elif isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            yield from _iter_non_finite(item, child)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _iter_non_finite(item, f"{path}[{index}]")


class NonFiniteOutputError(ValueError):
    """A calculator output contains NaN or +/-Infinity.

    The contract layer is shared by the REST, UI and MCP projections, so it
    raises this framework-agnostic error; each transport maps it to its own
    response (the REST routers turn it into HTTP 422).

    Attributes:
        non_finite_fields: Sorted dotted paths of the offending numbers.
        context: Calculator name used in the message.
    """

    def __init__(
        self, non_finite_fields: list[str], *, context: str = "Calculator"
    ) -> None:
        self.non_finite_fields = non_finite_fields
        self.context = context
        super().__init__(
            f"{context} result exceeds the finite numeric range "
            f"(non-finite: {', '.join(non_finite_fields)})"
        )

    def as_detail(self) -> dict[str, Any]:
        """Return a JSON-ready error detail for transport adapters."""
        return {
            "message": str(self),
            "non_finite_fields": self.non_finite_fields,
        }


def require_finite_outputs(values: Any, *, context: str = "Calculator") -> None:
    """DbC postcondition: fail closed when any output number is NaN/Infinity.

    A finite request can still overflow inside a calculation engine. JSON
    renders ``inf``/``nan`` as ``null`` (or refuses to serialize them), so
    answering HTTP 200 would report success without numbers.

    Args:
        values: Output mapping (or nested structure) about to be returned.
        context: Calculator name used in the error message.

    Raises:
        NonFiniteOutputError: Carries every non-finite field path.
    """
    non_finite = sorted(set(_iter_non_finite(values, "")))
    if not non_finite:
        return
    raise NonFiniteOutputError(non_finite, context=context)


def require_supported_keys(
    values: Mapping[str, object],
    supported: Sequence[str],
    *,
    label: str,
    normalize: Callable[[str], str] | None = None,
) -> None:
    """DbC precondition: every key of ``values`` must be one the model reads.

    A calculator that resolves species through ``dict.get`` or a fixed lookup
    table answers HTTP 200 with an unrecognized feed simply missing from the
    balance, which reads as a computed result rather than a dropped input. The
    supported vocabulary is therefore a contract term, not a runtime detail.

    Args:
        values: Mapping about to be handed to a calculation engine.
        supported: Keys the engine actually reads.
        label: Field name used in the error message.
        normalize: Optional single-argument fold (e.g. ``str.lower``) applied to
            both sides when the engine genuinely folds case before its lookup.

    Raises:
        ValueError: Naming every unsupported key and the supported vocabulary.
    """
    folded = {normalize(key) for key in supported} if normalize else set(supported)

    def _is_supported(key: str) -> bool:
        return (normalize(key) if normalize else key) in folded

    unsupported = sorted(key for key in values if not _is_supported(key))
    if unsupported:
        raise ValueError(
            f"{label} has unsupported keys {unsupported}; "
            f"supported keys: {', '.join(sorted(supported))}"
        )


def require_matches(
    actual: float,
    recomputed: float,
    *,
    label: str,
    rel_tol: float = UNIT_REL_TOL,
) -> None:
    """DbC postcondition: a published value must equal its own unit re-derivation.

    Two outputs that describe one physical quantity through different formulas
    or unit systems (metres and feet for a diameter, a cylinder volume and its
    bore and stroke) stay independent numbers unless the contract says otherwise.

    Raises:
        ValueError: When the pair disagrees beyond ``rel_tol``.
    """
    if not math.isclose(actual, recomputed, rel_tol=rel_tol):
        raise ValueError(
            f"{label} is inconsistent with the values it is derived from: "
            f"{actual!r} vs {recomputed!r}"
        )


def require_not_above(
    value: float,
    ceiling: float,
    *,
    label: str,
    rel_tol: float = UNIT_REL_TOL,
) -> None:
    """DbC postcondition: an ordered physical pair must keep its ordering.

    Raises:
        ValueError: When ``value`` exceeds ``ceiling`` beyond ``rel_tol``.
    """
    if value > ceiling * (1.0 + rel_tol):
        raise ValueError(
            f"{label} must not exceed {ceiling!r}, got {value!r} "
            f"(relative slack {rel_tol:g})"
        )


def contract_problems(exc: ValidationError) -> list[dict[str, str]]:
    """Render a contract violation as ``{field, problem}`` pairs for transports.

    The REST routers map a rejected contract to HTTP 422 with the same shape the
    MCP envelope uses, so a caller sees the offending field either way instead of
    the raw multi-line pydantic dump.

    Args:
        exc: The :class:`pydantic.ValidationError` from building a contract.

    Returns:
        One entry per error, each with a dotted field path and the message.
    """
    problems: list[dict[str, str]] = []
    for error in exc.errors():
        loc = tuple(str(part) for part in error.get("loc", ()))
        problems.append(
            {
                "field": ".".join(loc) or "<root>",
                "problem": str(error.get("msg", "contract violation")),
            }
        )
    return problems

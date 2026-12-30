"""JSON Schema parameter validation for :mod:`sidekick.agent.turn_runner` (#6522).

Validates tool-call argument mappings against JSON Schema definitions,
including ``anyOf``/``oneOf``/``allOf`` composition, local ``$ref``
pointers, nullable type lists, strict numeric/boolean type checks
(rejecting ``bool`` for ``integer``/``number`` and non-finite floats),
``const``/``enum`` by JSON equality, inclusive/exclusive bounds, array
``items``, nested objects, boolean schemas, and property values against
``properties``, ``patternProperties`` and ``additionalProperties``.
Composition and ``$ref`` apply at the root of the schema as well as on each
property.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

__all__ = ["validate_tool_params"]

_INF = float("inf")
_ROOT_LABEL = "arguments"
_SCHEMA_TYPES = (Mapping, bool)  # ``True`` accepts any value, ``False`` none


def _is_finite_float(value: float) -> bool:
    """Return True iff *value* is neither NaN nor infinite."""
    return abs(value) < _INF


_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: (
        not isinstance(v, bool)
        and (isinstance(v, int) or (isinstance(v, float) and _is_finite_float(v)))
    ),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, Mapping),
    "null": lambda v: v is None,
}


def _resolve_json_pointer(
    ref: str, root_schema: Mapping[str, Any]
) -> Mapping[str, Any] | bool | None:
    """Resolve ``#`` or a local JSON Pointer ``#/...`` inside *root_schema*."""
    if ref == "#":
        return root_schema
    if not ref.startswith("#/"):
        return None
    node: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, _SCHEMA_TYPES) else None


def _validate_composed(
    tool_name: str,
    key: str,
    value: Any,
    prop: Mapping[str, Any],
    *,
    root_schema: Mapping[str, Any],
    seen_refs: frozenset[str],
) -> str | None:
    """Validate ``anyOf``, ``oneOf``, and ``allOf`` schema combinators."""

    def _matches(branch: Mapping[str, Any] | bool) -> bool:
        return (
            _validate_param(
                tool_name,
                key,
                value,
                branch,
                root_schema=root_schema,
                seen_refs=seen_refs,
            )
            is None
        )

    any_of = prop.get("anyOf")
    if isinstance(any_of, (list, tuple)):
        branches = [b for b in any_of if isinstance(b, _SCHEMA_TYPES)]
        if branches and not any(_matches(b) for b in branches):
            return f"tool '{tool_name}' param '{key}' does not match any allowed schema"
    one_of = prop.get("oneOf")
    if isinstance(one_of, (list, tuple)):
        branches = [b for b in one_of if isinstance(b, _SCHEMA_TYPES)]
        if branches and sum(_matches(b) for b in branches) != 1:
            return f"tool '{tool_name}' param '{key}' does not match exactly one schema"
    all_of = prop.get("allOf")
    if isinstance(all_of, (list, tuple)):
        for branch in all_of:
            if isinstance(branch, _SCHEMA_TYPES):
                if err := _validate_param(
                    tool_name,
                    key,
                    value,
                    branch,
                    root_schema=root_schema,
                    seen_refs=seen_refs,
                ):
                    return err
    return None


def _is_same_json_value(value: Any, expected: Any) -> bool:
    """Return True iff both values are the same JSON value, at every depth.

    Python's own ``==`` treats ``True`` as ``1`` inside lists and mappings too,
    so containers are compared member by member. JSON has a single number type,
    so ``1`` equals ``1.0``.
    """
    if isinstance(value, bool) or isinstance(expected, bool):
        return value is expected
    if isinstance(value, Mapping) and isinstance(expected, Mapping):
        return value.keys() == expected.keys() and all(
            _is_same_json_value(item, expected[key]) for key, item in value.items()
        )
    if isinstance(value, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(value) == len(expected) and all(
            _is_same_json_value(item, other)
            for item, other in zip(value, expected, strict=True)
        )
    return bool(value == expected)


def _is_valid_bound(value: Any) -> bool:
    """Return True iff *value* is a finite, non-bool numeric schema bound."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and _is_finite_float(value)


def _validate_scalar(
    tool_name: str, key: str, value: Any, prop: Mapping[str, Any]
) -> str | None:
    """Validate declared JSON type(s), enum membership, and numeric bounds."""
    declared = prop.get("type")
    if declared is not None:
        if isinstance(declared, str):
            allowed: tuple[Any, ...] = (declared,)
        elif isinstance(declared, (list, tuple)):
            allowed = tuple(declared)
        else:
            return f"tool '{tool_name}' param '{key}' has an invalid declared type"
        if allowed and not any(
            (check := _TYPE_CHECKS.get(str(t))) is not None and check(value)
            for t in allowed
        ):
            if (
                "number" in allowed
                and isinstance(value, float)
                and not _is_finite_float(value)
            ):
                return f"tool '{tool_name}' param '{key}' must be finite"
            expected = "|".join(str(t) for t in allowed)
            return (
                f"tool '{tool_name}' param '{key}' expected {expected}, "
                f"got {type(value).__name__}"
            )
    enum_vals = prop.get("enum")
    if isinstance(enum_vals, (list, tuple)) and not any(
        _is_same_json_value(value, opt) for opt in enum_vals
    ):
        return f"tool '{tool_name}' param '{key}' is not an allowed value"
    if "const" in prop and not _is_same_json_value(value, prop["const"]):
        return f"tool '{tool_name}' param '{key}' is not an allowed value"
    for bound_key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if bound_key in prop and not _is_valid_bound(prop[bound_key]):
            return f"tool '{tool_name}' param '{key}' has invalid schema bounds"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if (
            isinstance(value, float)
            and not _is_finite_float(value)
            and any(
                bound_key in prop
                for bound_key in (
                    "minimum",
                    "maximum",
                    "exclusiveMinimum",
                    "exclusiveMaximum",
                )
            )
        ):
            return f"tool '{tool_name}' param '{key}' must be finite"
        lo, hi = prop.get("minimum"), prop.get("maximum")
        ex_lo, ex_hi = prop.get("exclusiveMinimum"), prop.get("exclusiveMaximum")
        if (
            (lo is not None and value < lo)
            or (hi is not None and value > hi)
            or (ex_lo is not None and value <= ex_lo)
            or (ex_hi is not None and value >= ex_hi)
        ):
            return f"tool '{tool_name}' param '{key}' out of allowed range"
    return None


def _validate_param(
    tool_name: str,
    key: str,
    value: Any,
    prop: Mapping[str, Any] | bool,
    *,
    root_schema: Mapping[str, Any],
    seen_refs: frozenset[str] = frozenset(),
) -> str | None:
    """Validate one parameter value against its property schema."""
    if isinstance(prop, bool):
        return None if prop else f"tool '{tool_name}' param '{key}' is not allowed"
    ref = prop.get("$ref")
    if isinstance(ref, str) and ref not in seen_refs:
        target = _resolve_json_pointer(ref, root_schema)
        if target is not None:
            if err := _validate_param(
                tool_name,
                key,
                value,
                target,
                root_schema=root_schema,
                seen_refs=seen_refs | {ref},
            ):
                return err
    if err := _validate_composed(
        tool_name, key, value, prop, root_schema=root_schema, seen_refs=seen_refs
    ):
        return err
    if err := _validate_scalar(tool_name, key, value, prop):
        return err
    items_schema = prop.get("items")
    if isinstance(value, list) and isinstance(items_schema, _SCHEMA_TYPES):
        for idx, item in enumerate(value):
            if err := _validate_param(
                tool_name,
                f"{key}[{idx}]",
                item,
                items_schema,
                root_schema=root_schema,
            ):
                return err
    if isinstance(value, Mapping):
        return _validate_object(
            tool_name,
            value,
            prop,
            root_schema=root_schema,
            prefix=f"{key}.",
        )
    return None


def _matching_pattern_schemas(name: Any, schema: Mapping[str, Any]) -> list[Any]:
    """Return the ``patternProperties`` schemas whose pattern matches *name*."""
    patterns = schema.get("patternProperties")
    if not isinstance(patterns, Mapping):
        return []
    matching = []
    for pattern, pattern_schema in patterns.items():
        try:
            if re.search(pattern, str(name)):
                matching.append(pattern_schema)
        except (re.error, TypeError):
            continue  # an unusable pattern permits nothing
    return matching


def _property_schemas(name: Any, schema: Mapping[str, Any]) -> list[Any]:
    """Return every subschema of *schema* that applies to the property *name*.

    ``additionalProperties`` applies only to a name that neither ``properties``
    nor ``patternProperties`` covers.
    """
    declared = schema.get("properties")
    applicable = _matching_pattern_schemas(name, schema)
    if isinstance(declared, Mapping) and name in declared:
        applicable.insert(0, declared[name])
    if not applicable and "additionalProperties" in schema:
        applicable.append(schema["additionalProperties"])
    return applicable


def _validate_object(
    tool_name: str,
    params: Mapping[str, Any],
    schema: Mapping[str, Any],
    *,
    root_schema: Mapping[str, Any],
    seen_refs: frozenset[str] = frozenset(),
    prefix: str = "",
) -> str | None:
    """Validate an object mapping against required/properties/additionalProperties."""
    missing = sorted(set(schema.get("required") or ()) - set(params.keys()))
    if missing:
        names = ", ".join(f"{prefix}{m}" for m in missing)
        return f"tool '{tool_name}' missing required params: {names}"
    declared = schema.get("properties")
    properties = declared if isinstance(declared, Mapping) else {}
    if schema.get("additionalProperties") is False:
        unknown = sorted(
            name
            for name in set(params.keys()) - set(properties.keys())
            if not _matching_pattern_schemas(name, schema)
        )
        if unknown:
            names = ", ".join(f"{prefix}{u}" for u in unknown)
            return f"tool '{tool_name}' unexpected params: {names}"
    for key, value in params.items():
        for prop in _property_schemas(key, schema):
            if not isinstance(prop, _SCHEMA_TYPES):
                continue
            if err := _validate_param(
                tool_name,
                f"{prefix}{key}",
                value,
                prop,
                root_schema=root_schema,
                seen_refs=seen_refs,
            ):
                return err
    return None


def validate_tool_params(
    tool_name: str, params: Any, schema: Mapping[str, Any]
) -> str | None:
    """Validate *params* for *tool_name* against a JSON Schema *schema*.

    Preconditions:
        ``tool_name`` is a non-empty string; ``schema`` is a mapping.

    Returns:
        An error message string when invalid, or ``None`` when valid.
    """
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping")
    if not isinstance(params, Mapping):
        return f"params for '{tool_name}' must be a mapping"
    if err := _validate_object(tool_name, params, schema, root_schema=schema):
        return err
    # The root is a schema too: apply its ``$ref`` and combinators.
    return _validate_param(tool_name, _ROOT_LABEL, params, schema, root_schema=schema)

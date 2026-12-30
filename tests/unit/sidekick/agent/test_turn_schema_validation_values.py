"""JSON equality and property-value validation in ``turn_schema_validation`` (#6665)."""

from __future__ import annotations

from typing import Any

import pytest
from sidekick.agent.turn_schema_validation import validate_tool_params

_NOT_ALLOWED = "is not an allowed value"


def _object(**keywords: Any) -> dict[str, Any]:
    return {"type": "object", **keywords}


def _check(value: Any, prop: Any) -> str | None:
    return validate_tool_params("demo", {"x": value}, _object(properties={"x": prop}))


_DIFFERENT_JSON_VALUES: list[tuple[Any, Any]] = [
    (1, True),
    (False, 0),
    ([1], [True]),
    ([False], [0]),
    ({"k": 1}, {"k": True}),
    ({"k": [{"n": 0}]}, {"k": [{"n": False}]}),
    ([[1.0]], [[True]]),
    ([1, 2], [1]),
    ({"k": 1}, {"k": 1, "extra": 2}),
    ({"k": 1}, {"other": 1}),
    ({"k": None}, {}),
    ([], {}),
    ("1", 1),
    (None, False),
]
_SAME_JSON_VALUES: list[tuple[Any, Any]] = [
    (1, 1.0),
    (1.0, 1),
    ([1, {"n": 2.0}], [1.0, {"n": 2}]),
    ({"a": 1, "b": True}, {"b": True, "a": 1.0}),
    ([True, None, "s"], [True, None, "s"]),
]


@pytest.mark.parametrize(("expected", "value"), _DIFFERENT_JSON_VALUES)
def test_const_and_enum_refuse_different_json_values(expected: Any, value: Any) -> None:
    """Python's ``True == 1`` must not leak through lists and objects."""
    for prop in ({"const": expected}, {"enum": ["other", expected]}):
        assert _NOT_ALLOWED in str(_check(value, prop))


@pytest.mark.parametrize(("expected", "value"), _SAME_JSON_VALUES)
def test_const_and_enum_accept_equal_json_values(expected: Any, value: Any) -> None:
    """JSON has one number type, so ``1`` and ``1.0`` are equal at any depth."""
    assert _check(value, {"const": expected}) is None
    assert _check(value, {"enum": ["other", expected]}) is None


def test_nested_const_keeps_a_one_of_union_unambiguous() -> None:
    union = {"oneOf": [{"const": {"on": 1}}, {"const": {"on": True}}]}
    assert _check({"on": 1}, union) is None
    assert _check({"on": True}, union) is None
    assert "exactly one schema" in str(_check({"on": 2}, union))


def test_root_const_is_compared_by_json_type() -> None:
    schema = _object(const={"flags": [1]})
    assert validate_tool_params("demo", {"flags": [1.0]}, schema) is None
    assert _NOT_ALLOWED in str(validate_tool_params("demo", {"flags": [True]}, schema))


_INTEGER = {"type": "integer"}
_VALUE_SCHEMAS: dict[str, dict[str, Any]] = {
    "properties": _object(properties={"x-n": _INTEGER}),
    "patternProperties": _object(patternProperties={"^x-": _INTEGER}),
    "closed-pattern": _object(
        patternProperties={"^x-": _INTEGER}, additionalProperties=False
    ),
    "declared-and-pattern": _object(
        properties={"x-n": {}}, patternProperties={"^x-": _INTEGER}
    ),
    "additionalProperties": _object(additionalProperties=_INTEGER),
}


@pytest.mark.parametrize("wrapper", ["root", "allOf", "anyOf", "oneOf", "$ref"])
@pytest.mark.parametrize("keyword", list(_VALUE_SCHEMAS))
def test_property_values_are_validated_everywhere(keyword: str, wrapper: str) -> None:
    """Each keyword that types a property applies at the root, composed and nested."""
    inner = _VALUE_SCHEMAS[keyword]
    schema: dict[str, Any] = {
        "root": inner,
        "$ref": {"$ref": "#/$defs/Args", "$defs": {"Args": inner}},
    }.get(wrapper, {wrapper: [inner]})
    assert validate_tool_params("demo", {"x-n": 1}, schema) is None
    assert "param" in str(validate_tool_params("demo", {"x-n": "bad"}, schema))
    if wrapper != "$ref":
        assert _check({"x-n": 1}, schema) is None
        assert "param 'x" in str(_check({"x-n": "bad"}, schema))


def test_additional_properties_schema_skips_declared_and_pattern_names() -> None:
    schema = _object(
        properties={"name": {"type": "string"}},
        patternProperties={"^x-": {"type": "boolean"}},
        additionalProperties=_INTEGER,
    )
    valid = {"name": "n", "x-on": True, "other": 3}
    assert validate_tool_params("demo", valid, schema) is None
    err = validate_tool_params("demo", {**valid, "other": "3"}, schema)
    assert "param 'other' expected integer" in str(err)


def test_root_self_reference_validates_nested_property_values() -> None:
    schema = _object(properties={"n": _INTEGER, "child": {"$ref": "#"}})
    assert validate_tool_params("demo", {"child": {"child": {"n": 1}}}, schema) is None
    err = validate_tool_params("demo", {"child": {"child": {"n": "bad"}}}, schema)
    assert "param 'child.child.n' expected integer" in str(err)


def test_boolean_schemas_accept_or_refuse_property_values() -> None:
    assert _check(1, True) is None
    assert "not allowed" in str(_check(1, False))
    assert "not allowed" in str(_check([1], {"items": False}))
    assert _check([], {"items": False}) is None
    assert _check("s", {"anyOf": [True, _INTEGER]}) is None
    assert "any allowed schema" in str(_check(1, {"anyOf": [False]}))
    assert "exactly one schema" in str(_check(1, {"oneOf": [True, _INTEGER]}))
    assert "not allowed" in str(_check(1, {"allOf": [True, False]}))

"""Unit tests for JSON Schema parameter validation in ``turn_schema_validation``."""

from __future__ import annotations

from typing import Any

import pytest
from sidekick.agent.turn_schema_validation import validate_tool_params


def test_validate_tool_params_rejects_non_mapping_params() -> None:
    err = validate_tool_params("demo", ["not", "a", "mapping"], {"type": "object"})
    assert err is not None
    assert "must be a mapping" in err


@pytest.mark.parametrize(
    ("schema", "params", "expected_fragment"),
    [
        (
            {"type": "object", "properties": {"n": {"type": "integer"}}},
            {"n": True},
            "expected integer",
        ),
        (
            {"type": "object", "properties": {"x": {"type": "number"}}},
            {"x": False},
            "expected number",
        ),
        (
            {"type": "object", "properties": {"x": {"type": "number"}}},
            {"x": float("nan")},
            "must be finite",
        ),
        (
            {"type": "object", "properties": {"x": {"type": "number"}}},
            {"x": float("inf")},
            "must be finite",
        ),
        (
            {"type": "object", "properties": {"x": {"type": "number"}}},
            {"x": float("-inf")},
            "must be finite",
        ),
        (
            {
                "type": "object",
                "properties": {"x": {"type": "number", "minimum": 0.0, "maximum": 5.0}},
            },
            {"x": -0.1},
            "out of allowed range",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "x": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 5.0,
                    }
                },
            },
            {"x": 0.0},
            "out of allowed range",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "x": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 5.0,
                    }
                },
            },
            {"x": 5.0},
            "out of allowed range",
        ),
        (
            {
                "type": "object",
                "properties": {"x": {"minimum": 0.0, "maximum": 5.0}},
            },
            {"x": float("nan")},
            "must be finite",
        ),
        (
            {
                "type": "object",
                "properties": {"x": {"minimum": 0.0, "maximum": 5.0}},
            },
            {"x": float("inf")},
            "must be finite",
        ),
        (
            {
                "type": "object",
                "properties": {"x": {"exclusiveMinimum": 0.0}},
            },
            {"x": float("-inf")},
            "must be finite",
        ),
        (
            {
                "type": "object",
                "properties": {"flag": {"type": "integer", "enum": [1]}},
            },
            {"flag": True},
            "expected integer",
        ),
        (
            {"type": "object", "properties": {"opt": {"enum": [1, "a"]}}},
            {"opt": True},
            "not an allowed value",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
            },
            {},
            "missing required params: a",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "additionalProperties": False,
            },
            {"a": "ok", "extra": 1},
            "unexpected params: extra",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "v": {"oneOf": [{"type": "integer"}, {"type": "number"}]}
                },
            },
            {"v": 3},
            "exactly one schema",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "v": {
                        "allOf": [
                            {"type": "number", "minimum": 0},
                            {"type": "number", "maximum": 10},
                        ]
                    }
                },
            },
            {"v": 11},
            "out of allowed range",
        ),
    ],
)
def test_validate_tool_params_rejects_invalid_inputs(
    schema: dict[str, Any], params: dict[str, Any], expected_fragment: str
) -> None:
    err = validate_tool_params("calc", params, schema)
    assert err is not None
    assert expected_fragment in err


def test_validate_tool_params_supports_refs_cycles_items_and_nested_objects() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "node": {"$ref": "#/$defs/Node"},
            "self_loop": {"$ref": "#/$defs/Loop"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "nullable": {"type": ["string", "null"]},
            "any_num": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        },
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {"count": {"type": "integer", "minimum": 1}},
                "required": ["count"],
                "additionalProperties": False,
            },
            "Loop": {"$ref": "#/$defs/Loop"},
        },
    }
    assert (
        validate_tool_params(
            "tree",
            {
                "node": {"count": 2},
                "self_loop": "anything",
                "tags": ["a", "b"],
                "nullable": None,
                "any_num": 5,
            },
            schema,
        )
        is None
    )
    assert validate_tool_params("tree", {"node": {}}, schema) is not None
    assert validate_tool_params("tree", {"tags": ["ok", 99]}, schema) is not None
    assert validate_tool_params("tree", {"any_num": True}, schema) is not None


def test_validate_tool_params_fails_closed_on_malformed_schema_fragments() -> None:
    """Malformed declared types/bounds must yield an error, never raise or pass."""
    malformed_schemas: list[dict[str, Any]] = [
        {"type": "object", "properties": {"x": {"type": 123}}},
        {"type": "object", "properties": {"x": {"type": {"name": "integer"}}}},
        {
            "type": "object",
            "properties": {"x": {"type": "number", "minimum": "0"}},
        },
        {
            "type": "object",
            "properties": {"x": {"type": "number", "maximum": True}},
        },
        {
            "type": "object",
            "properties": {"x": {"type": "number", "exclusiveMinimum": None}},
        },
    ]
    for schema in malformed_schemas:
        err = validate_tool_params("demo", {"x": 1}, schema)
        assert err is not None, schema


_OBJECT_DEF: dict[str, Any] = {
    "type": "object",
    "properties": {"x": {"type": "integer"}},
    "required": ["x"],
}


@pytest.mark.parametrize(
    ("schema", "valid", "invalid"),
    [
        (
            {"$ref": "#/$defs/Args", "$defs": {"Args": _OBJECT_DEF}},
            {"x": 1},
            {"x": "bad"},
        ),
        (
            {"type": "object", "anyOf": [{"required": ["a"]}, {"required": ["b"]}]},
            {"b": 1},
            {},
        ),
        (
            {"oneOf": [{"required": ["a"]}, {"required": ["b"]}]},
            {"a": 1},
            {"a": 1, "b": 1},
        ),
        ({"allOf": [_OBJECT_DEF]}, {"x": 1}, {}),
    ],
    ids=["ref", "anyOf", "oneOf", "allOf"],
)
def test_root_level_composition_is_enforced(
    schema: dict[str, Any], valid: dict[str, Any], invalid: dict[str, Any]
) -> None:
    """Regression for #6665: root combinators used to be skipped entirely."""
    assert validate_tool_params("demo", valid, schema) is None
    assert validate_tool_params("demo", invalid, schema) is not None


def _tagged(tag: str, value_type: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"kind": {"const": tag}, "value": {"type": value_type}},
        "required": ["kind"],
    }


def test_const_discriminated_union_accepts_only_the_matching_branch() -> None:
    shape = {"oneOf": [_tagged("a", "integer"), _tagged("b", "integer")]}
    schema = {"type": "object", "properties": {"shape": shape}}

    def _check(value: dict[str, Any]) -> str | None:
        return validate_tool_params("demo", {"shape": value}, schema)

    assert _check({"kind": "a", "value": 1}) is None
    assert _check({"kind": "b", "value": 1}) is None
    assert _check({"kind": "c", "value": 1}) is not None


@pytest.mark.parametrize(
    ("const", "value", "accepted"),
    [("a", "a", True), ("a", "b", False), (1, True, False), (None, None, True)],
)
def test_const_is_enforced(const: Any, value: Any, accepted: bool) -> None:
    schema = {"type": "object", "properties": {"x": {"const": const}}}
    assert (validate_tool_params("demo", {"x": value}, schema) is None) is accepted


def test_additional_properties_false_applies_without_properties() -> None:
    closed = {"type": "object", "additionalProperties": False}
    nested = {"type": "object", "properties": {"opts": closed}}
    assert validate_tool_params("demo", {"opts": {}}, nested) is None
    err = validate_tool_params("demo", {"opts": {"z": 1}}, nested)
    assert err is not None and "opts.z" in err
    assert validate_tool_params("demo", {"z": 1}, closed) is not None


def test_additional_properties_false_honours_pattern_properties() -> None:
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "patternProperties": {"^x-": {"type": "string"}, "[": {}},
        "additionalProperties": False,
    }
    assert validate_tool_params("demo", {"name": "n", "x-tag": "t"}, schema) is None
    assert validate_tool_params("demo", {"y-tag": "t"}, schema) is not None

"""Diagnostics for small, synthetic URDF documents."""

from __future__ import annotations

import pytest

from shared.python.model_generation.editor import (
    URDFTextEditor,
    ValidationMessage,
    ValidationSeverity,
)

pytestmark = pytest.mark.unit
_ERROR = ValidationSeverity.ERROR
_WARNING = ValidationSeverity.WARNING


def _validate(content: str) -> list[ValidationMessage]:
    editor = URDFTextEditor()
    editor.load_string(content)
    messages: list[ValidationMessage] = editor.validate()
    return messages


def test_xml_and_root_errors_stop_before_link_diagnostics() -> None:
    """An unclosed link or a wrong root should yield just the primary error."""
    (syntax,) = _validate("<robot>\n<link>\n</robot>")
    assert (syntax.severity, syntax.line, syntax.column) == (_ERROR, 3, 2)
    assert "XML" in syntax.message
    (root,) = _validate("<assembly><link/></assembly>")
    assert root.severity is _ERROR
    assert "robot" in root.message and "assembly" in root.message


@pytest.mark.parametrize(
    ("mass", "severity", "reason"),
    [
        ("two", _ERROR, "invalid"),
        ("-0.01", _ERROR, "negative"),
        ("0", _WARNING, "zero"),
    ],
)
def test_mass_diagnostic_identifies_link_and_value_line(
    mass: str, severity: ValidationSeverity, reason: str
) -> None:
    """Distinguish invalid mass data from a deliberate zero-mass link."""
    (message,) = _validate(f"""<robot name="rig">
    <link name="carriage">
        <inertial>
            <mass value="{mass}"/>
        </inertial>
    </link>
</robot>""")
    assert (message.severity, message.element, message.line) == (
        severity,
        "carriage",
        4,
    )
    assert reason in message.message.lower()


def test_duplicate_and_missing_names_remain_distinct_diagnostics() -> None:
    """Identify every offending kind of element in a single validation pass."""
    messages = _validate("""<robot>
    <link name="frame"/><link name="frame"/><link/>
    <link name="slide"/><link name="tip"/>
    <joint name="drive" type="fixed"><parent link="frame"/><child link="slide"/></joint>
    <joint name="drive" type="fixed"><parent link="slide"/><child link="tip"/></joint>
    <joint type="fixed"><parent link="frame"/><child link="tip"/></joint>
</robot>""")
    errors = [m for m in messages if m.severity is _ERROR]
    assert len(errors) == 4
    assert {m.element for m in errors} == {"drive", "frame", "joint", "link"}
    assert [m.element for m in messages if m.severity is _WARNING] == ["robot"]


def test_invalid_type_and_missing_endpoints_are_reported_together() -> None:
    """Keep checking joints even when edits to inertial data are incomplete."""
    messages = _validate("""<robot name="rig">
    <link name="frame"><inertial/></link>
    <link name="spare"><inertial><mass/></inertial></link>
    <joint name="ok" type="fixed"><parent link="frame"/><child link="spare"/></joint>
    <joint name="drive" type="screw"/>
</robot>""")
    joint_errors = [m for m in messages if m.element == "drive"]
    assert len(joint_errors) == 3
    for message in joint_errors:
        assert (message.severity, message.line) == (_ERROR, 5)
    reasons = " ".join(m.message.lower() for m in joint_errors)
    assert all(word in reasons for word in ("screw", "parent", "child"))


@pytest.mark.parametrize("kind", ["revolute", "prismatic", "continuous"])
def test_only_bounded_joints_need_limits_and_only_isolated_links_are_orphans(
    kind: str,
) -> None:
    """Keep a connected root out of the isolated-link warnings."""
    messages = _validate(f"""<robot name="rig">
    <link name="frame"/>
    <link name="slide"/>
    <link name="spare"/>
    <joint name='drive' type='{kind}'>
        <parent link="frame"/>
        <child link="slide"/>
    </joint>
</robot>""")
    warnings = {m.element: m for m in messages if m.severity is _WARNING}
    assert "not connected" in warnings["spare"].message
    if kind != "continuous":
        assert "limit" in warnings["drive"].message
        assert warnings["drive"].line == 5
    assert len(messages) == (1 if kind == "continuous" else 2)

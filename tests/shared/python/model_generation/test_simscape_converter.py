"""Exercise conversion through the MDL and XML readers and emitted URDF."""

from math import pi
from pathlib import Path

import pytest

from shared.python.model_generation.converters.simscape import (
    ConversionConfig,
    SimscapeToURDFConverter,
    convert_simscape_to_urdf,
)
from shared.python.model_generation.converters.urdf_parser import URDFParser
from shared.python.model_generation.core.types import GeometryType, JointType

MODEL = """
Model { Name "limb"
  Block { BlockType Solid Name "base_link" Shape "Cylinder" Radius "30" Length "200" }
  Block { BlockType SphereSolid Name "2-hand" Mass "250" Radius "50" }
  Block { BlockType RevoluteJoint Name "wrist"
    Offset "[20 -30 40]" Rotation "[0 90 -45]" Axis "[0 3 4]"
    LowerLimit "-90" UpperLimit "180" }
  Line { SrcBlock "base_link" SrcPort 1 DstBlock "wrist" DstPort 1 }
  Line { SrcBlock "wrist" SrcPort 2 DstBlock "2-hand" DstPort 1 }
}"""


def test_converted_file_carries_si_geometry_and_joint_limits(tmp_path: Path) -> None:
    """Check the serialized dimensions, mass, angles and normalized axis."""
    source = tmp_path / "limb.mdl"
    source.write_text(MODEL)
    output = tmp_path / "out" / "limb.urdf"
    result = convert_simscape_to_urdf(
        source,
        output,
        length_unit="mm",
        mass_unit="g",
        angle_unit="deg",
        include_visual=False,
    )
    assert result.success and not result.errors
    assert output.read_text() == result.urdf_string
    model = URDFParser().parse(output)
    base = model.get_link("base_link")
    hand = model.get_link("link_2_hand")
    assert base and base.collision_geometry and hand and hand.collision_geometry
    assert base.collision_geometry.dimensions == pytest.approx((0.03, 0.2))
    assert hand.visual_geometry is None
    assert hand.collision_geometry.geometry_type == GeometryType.SPHERE
    assert hand.collision_geometry.dimensions == pytest.approx((0.05,))
    assert hand.inertia.mass == pytest.approx(0.25)
    (wrist,) = model.joints
    assert (wrist.parent, wrist.child) == (base.name, hand.name)
    assert wrist.axis == pytest.approx((0, 0.6, 0.8))
    assert wrist.origin.xyz == pytest.approx((0.02, -0.03, 0.04))
    # URDFWriter prints angles to six significant digits.
    assert wrist.origin.rpy == pytest.approx((0, pi / 2, -pi / 4), abs=5e-6)
    assert wrist.limits
    assert (wrist.limits.lower, wrist.limits.upper) == pytest.approx(
        (-pi / 2, pi), abs=5e-6
    )


def test_prismatic_limits_use_length_and_zero_axis_uses_direction() -> None:
    """Linear travel is independent of the angle unit."""
    config = ConversionConfig(
        length_unit="cm", angle_unit="deg", include_collision=False
    )
    mdl = MODEL.replace("RevoluteJoint", "PrismaticJoint").replace(
        'Axis "[0 3 4]"', 'Axis "[0 0 0]" AxisDirection "X"'
    )
    result = SimscapeToURDFConverter(config).convert_string(mdl)
    assert result.success, result.errors
    (joint,) = result.joints
    assert joint.joint_type == JointType.PRISMATIC and joint.axis == (1.0, 0.0, 0.0)
    assert joint.limits
    assert (joint.limits.lower, joint.limits.upper) == pytest.approx((-0.9, 1.8))
    assert all(link.collision_geometry is None for link in result.links)


def test_rigid_transform_is_a_fixed_joint() -> None:
    """Rigid offsets retain translation without introducing a movable axis."""
    mdl = MODEL.replace("RevoluteJoint", "RigidTransform")
    result = SimscapeToURDFConverter(ConversionConfig(length_unit="mm")).convert_string(
        mdl
    )
    assert result.success, result.errors
    (joint,) = result.joints
    assert joint.joint_type == JointType.FIXED and joint.limits is None
    assert (joint.parent, joint.child) == ("base_link", "link_2_hand")
    assert joint.origin.xyz == pytest.approx((0.02, -0.03, 0.04))


def test_missing_source_and_malformed_port(tmp_path: Path) -> None:
    """Bad inputs must report a failure and leave no output."""
    converter = SimscapeToURDFConverter()
    target = tmp_path / "output.urdf"
    missing = converter.convert(tmp_path / "missing.mdl", target)
    assert not missing.success and missing.errors and not target.exists()
    xml = '<System><Block Name="arm"><Port Index="bad"/></Block></System>'
    invalid = converter.convert_string(xml, format="xml")
    assert not invalid.success and invalid.errors and invalid.urdf_string is None


def test_joint_only_input_marks_inferred_links() -> None:
    """Inferred bodies must be identifiable to consumers of incomplete models."""
    mdl = """
    Model { Name "fixture"
      Block { BlockType WeldJoint Name "mount" }
      Line { SrcBlock "base_link" SrcPort 1 DstBlock "mount" DstPort 1 }
      Line { SrcBlock "mount" SrcPort 2 DstBlock "pad" DstPort 1 }
    }"""
    result = SimscapeToURDFConverter().convert_string(mdl)
    assert result.success, result.errors
    assert {link.name for link in result.links} == {"base_link", "pad"}
    assert "Inferred link: pad" in result.warnings
    (joint,) = result.joints
    assert (joint.parent, joint.child) == ("base_link", "pad")
    assert joint.joint_type == JointType.FIXED and joint.limits is None

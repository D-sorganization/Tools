"""Graph and transform invariants for edits to a synthetic three-link limb."""

from unittest.mock import Mock

import pytest

from shared.python.model_generation.core.types import (
    JointDynamics,
    JointLimits,
    JointType,
    Origin,
)
from shared.python.model_generation.editor import FrankensteinEditor

LIMB = """
<robot name="pose">
  <material name="blue"><color rgba="0 0 1 1"/></material>
  <link name="torso"/>
  <link name="left_arm">
    <visual><origin xyz="1 2 3"/><geometry><sphere radius="0.1"/></geometry>
      <material name="blue"/></visual>
    <collision><origin xyz="4 5 6"/><geometry><sphere radius="0.2"/></geometry>
    </collision>
  </link>
  <link name="left_hand"/>
  <joint name="left_shoulder" type="fixed">
    <parent link="torso"/><child link="left_arm"/><origin xyz="0 2 3"/>
  </joint>
  <joint name="left_wrist" type="revolute">
    <parent link="left_arm"/><child link="left_hand"/><origin xyz="1 0 -2"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="2" velocity="3"/>
  </joint>
</robot>"""


def test_mirror_limb_keeps_the_original_and_reconnects_both_joints() -> None:
    """Reflect distinct visual, collision and joint offsets across the XZ plane."""
    editor = FrankensteinEditor()
    model = editor.load_model("pose", LIMB)
    before = model.to_urdf()
    with pytest.raises(ValueError, match="mirror_axis"):
        editor.mirror_subtree("pose", "left_arm", mirror_axis="xy")
    assert editor.mirror_subtree("pose", "torso") == []
    created = editor.mirror_subtree(
        "pose", "left_arm", name_replacements={"left": "right"}
    )
    assert set(created) == {"right_arm", "right_hand"}
    assert model.get_parent("right_arm") == "torso"
    assert model.get_parent("right_hand") == "right_arm"
    arm = model.get_link("right_arm")
    shoulder = model.get_joint("right_shoulder")
    assert arm and shoulder
    assert arm.visual_origin.xyz == (1.0, -2.0, 3.0)
    assert arm.collision_origin.xyz == (4.0, -5.0, 6.0)
    assert shoulder.origin.xyz == (0.0, -2.0, 3.0)
    assert model.get_subtree("left_arm") == ["left_arm", "left_hand"]
    assert editor.undo()
    assert editor.export_model("pose") == before


def test_delete_link_composes_translations_or_removes_descendants() -> None:
    """Deleting a middle link has two different effects on its child."""
    editor = FrankensteinEditor()
    model = editor.load_model("pose", LIMB)
    assert editor.delete_link("pose", "left_arm")
    (wrist,) = model.joints
    assert (wrist.parent, wrist.child) == ("torso", "left_hand")
    assert wrist.origin.xyz == (1.0, 2.0, 1.0)
    assert editor.undo()
    assert editor.delete_link("pose", "left_arm", reparent_children=False)
    pruned = editor.get_model("pose")
    assert pruned and [link.name for link in pruned.links] == ["torso"]
    assert pruned.joints == []


def test_rename_and_prefix_preserve_references() -> None:
    """Link and material references must follow bulk and individual renames."""
    editor = FrankensteinEditor()
    model = editor.load_model("pose", LIMB)
    callback = Mock()
    editor.register_rename_callback(callback)
    assert not editor.rename_link("pose", "left_arm", "torso")
    assert not editor.rename_joint("pose", "left_wrist", "left_shoulder")
    assert editor.rename_link("pose", "left_arm", "arm")
    callback.assert_called_once_with("pose", "left_arm", "arm")
    assert editor.rename_joint("pose", "left_wrist", "wrist")
    assert editor.apply_prefix("pose", "test_")
    arm = model.get_link("test_arm")
    wrist = model.get_joint("test_wrist")
    assert arm and wrist
    assert arm.visual_material == model.materials["test_blue"]
    assert model.get_parent("test_arm") == "test_torso"
    assert (wrist.parent, wrist.child) == ("test_arm", "test_left_hand")


def test_detach_then_attach_and_edit_a_joint() -> None:
    """A floating child can be attached once and given a typed joint definition."""
    editor = FrankensteinEditor()
    model = editor.load_model("pose", LIMB)
    assert not editor.attach_link("pose", "torso", "left_hand")
    assert editor.detach_link("pose", "left_hand")
    assert model.get_parent("left_hand") is None
    assert not editor.detach_link("pose", "left_hand")
    assert editor.attach_link("pose", "torso", "left_hand")
    joint = editor.get_connecting_joint("pose", "left_hand")
    assert joint and joint.parent == "torso" and joint.joint_type == JointType.FIXED
    origin = Origin(xyz=(1, 2, 3))
    limits = JointLimits(lower=-0.1, upper=0.2)
    dynamics = JointDynamics(damping=0.25, friction=0.05)
    assert editor.modify_joint(
        "pose",
        joint.name,
        origin=origin,
        axis=(1, 0, 0),
        joint_type=JointType.PRISMATIC,
        limits=limits,
        dynamics=dynamics,
    )
    assert (joint.origin, joint.axis) == (origin, (1.0, 0.0, 0.0))
    assert (joint.joint_type, joint.limits, joint.dynamics) == (
        JointType.PRISMATIC,
        limits,
        dynamics,
    )


@pytest.mark.parametrize(
    "field", ["origin", "axis", "limits", "dynamics", "joint_type"]
)
def test_bad_joint_property_preserves_model(field: str) -> None:
    """Reject a two-vector in place of each typed property."""
    editor = FrankensteinEditor()
    model = editor.load_model("pose", LIMB)
    before = model.to_urdf()
    assert not editor.modify_joint("pose", "left_wrist", **{field: (0, 1)})
    assert model.to_urdf() == before


@pytest.mark.parametrize("name", ["missing", "pose"])
def test_missing_or_read_only_model_rejects_edits(name: str) -> None:
    """A failed edit must leave the only loaded model intact."""
    editor = FrankensteinEditor()
    model = editor.load_model("pose", LIMB, read_only=True)
    before = model.to_urdf()
    assert not editor.rename_link(name, "torso", "body")
    assert not editor.rename_joint(name, "left_wrist", "wrist")
    assert not editor.modify_joint(name, "left_wrist", axis=(1, 0, 0))
    assert not editor.detach_link(name, "left_hand")
    assert not editor.delete_link(name, "left_hand")
    assert not editor.delete_subtree(name, "left_arm")
    assert not editor.apply_prefix(name, "copy_")
    assert model.to_urdf() == before

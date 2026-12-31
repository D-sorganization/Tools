"""Manual URDF construction, independent reflections and graph edits."""

from __future__ import annotations

import math

import numpy as np
import pytest

from shared.python.model_generation.builders.manual_builder import (
    Handedness,
    ManualBuilder,
)
from shared.python.model_generation.core.types import (
    GeometryType,
    Inertia,
    Joint,
    JointType,
    Link,
    Origin,
)

pytestmark = pytest.mark.unit


def test_segment_keeps_linear_units_and_converts_rotational_inputs() -> None:
    """Legacy angle fields are degrees, lengths are metres and mass is in kg."""
    builder = ManualBuilder().add_segment({"name": "frame"})
    builder.add_segment(
        {
            "name": "roller",
            "parent": "frame",
            "physics": {
                "mass": 1.5,
                "material": {"name": "enamel", "color": {"b": 0.25}},
            },
            "geometry": {
                "shape": "cylinder",
                "dimensions": {"radius": 0.04, "length": 0.3},
                "position": {"x": 0.12, "y": -0.1, "z": 0.05},
                "orientation": {"roll": 90, "pitch": -45, "yaw": 30},
            },
            "joint": {
                "type": "revolute",
                "axis": {"x": 0, "y": 1, "z": 0},
                "limits": {"lower": -30, "upper": 60, "effort": 8, "velocity": 2},
            },
        }
    )
    result = builder.build()
    assert result.success
    roller = result.get_link("roller")
    joint = result.get_joint("frame_to_roller")
    assert roller is not None and joint is not None
    assert roller.inertia.mass == 1.5
    assert (
        roller.visual_material is not None and roller.visual_material.color[2] == 0.25
    )
    assert roller.visual_geometry is not None
    assert roller.visual_geometry.dimensions == (0.04, 0.3)
    assert joint.origin.xyz == (0.12, -0.1, 0.05)
    assert joint.origin.rpy == pytest.approx((math.pi / 2, -math.pi / 4, math.pi / 6))
    assert joint.axis == (0.0, 1.0, 0.0)
    limits = joint.limits
    assert limits is not None
    assert (limits.lower, limits.upper) == pytest.approx((-math.pi / 6, math.pi / 3))
    assert (limits.effort, limits.velocity) == (8, 2)


@pytest.mark.parametrize(
    ("shape", "dimensions", "expected"),
    [
        (
            GeometryType.BOX,
            {"width": 0.3, "height": 0.1, "length": 0.2},
            (0.3, 0.1, 0.2),
        ),
        (GeometryType.SPHERE, {"radius": 0.08}, (0.08,)),
        (GeometryType.CAPSULE, {"radius": 0.02, "length": 0.4}, (0.02, 0.4)),
    ],
)
def test_geometry_dimension_order_is_shared_by_visual_and_collision(
    shape: GeometryType, dimensions: dict[str, float], expected: tuple[float, ...]
) -> None:
    """Check the legacy segment mapping before any XML shape approximation."""
    geometry = {"shape": shape.value, "dimensions": dimensions}
    builder = ManualBuilder().add_segment({"name": "part", "geometry": geometry})
    (link,) = builder.links
    for item in (link.visual_geometry, link.collision_geometry):
        assert item is not None and item.geometry_type is shape
        assert item.dimensions == expected


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_reflection_of_a_slider_is_an_involution(axis: str) -> None:
    """Reflect polar vectors with S and a COM inertia tensor with S I Sᵀ."""
    normal = np.eye(3)["xyz".index(axis)]
    reflection = np.eye(3) - 2 * np.outer(normal, normal)
    tensor = np.array(
        [[0.08, 0.01, -0.006], [0.01, 0.10, 0.009], [-0.006, 0.009, 0.13]]
    )
    center = (0.1, -0.2, 0.3)
    inertia = Inertia.from_matrix(tensor, mass=2.0, center_of_mass=center)
    visual = Origin(xyz=(0.2, -0.4, 0.1))
    collision = Origin(xyz=(-0.3, 0.5, -0.7))
    link = Link("slide", inertia, visual_origin=visual, collision_origin=collision)
    joint = Joint(
        "rail",
        JointType.PRISMATIC,
        "base",
        "slide",
        origin=Origin(xyz=(0.2, 0.4, 0.8)),
        axis=(0.36, 0.48, 0.8),
    )
    source = ManualBuilder().add_link(Link("base")).add_link(link).add_joint(joint)
    before = link.to_dict(), joint.to_dict()
    copy = source.get_mirrored(axis)
    assert source.handedness is Handedness.RIGHT and copy.handedness is Handedness.LEFT
    mirrored = copy.links[1]
    rail = copy.joints[0]
    reflected = mirrored.inertia
    np.testing.assert_allclose(
        reflected.to_matrix(), reflection @ tensor @ reflection.T
    )
    np.testing.assert_allclose(reflected.center_of_mass, reflection @ center)
    np.testing.assert_allclose(mirrored.visual_origin.xyz, reflection @ visual.xyz)
    np.testing.assert_allclose(
        mirrored.collision_origin.xyz, reflection @ collision.xyz
    )
    np.testing.assert_allclose(rail.origin.xyz, reflection @ joint.origin.xyz)
    np.testing.assert_allclose(rail.axis, reflection @ joint.axis)
    assert (link.to_dict(), joint.to_dict()) == before
    copy.mirror(axis)
    assert (copy.links[1].to_dict(), copy.joints[0].to_dict()) == before
    assert copy.handedness is Handedness.RIGHT


def _fork() -> ManualBuilder:
    builder = ManualBuilder().add_segment({"name": "frame"})
    for parent, name in (
        ("frame", "arm"),
        ("arm", "tip"),
        ("tip", "pad"),
        ("frame", "post"),
    ):
        builder.add_segment({"parent": parent, "name": name})
    return builder


@pytest.mark.parametrize("cascade", [True, False])
def test_cut_preserves_sibling_and_only_removes_descendants_on_request(
    cascade: bool,
) -> None:
    """Pruning the middle link must not leave edges incident on removed links."""
    builder = _fork().remove_link("arm", cascade=cascade)
    links = {"frame", "post"}
    edges = {("frame", "post")}
    if not cascade:
        links.update(("tip", "pad"))
        edges.add(("tip", "pad"))
    assert set(builder.get_link_names()) == links
    assert {(joint.parent, joint.child) for joint in builder.joints} == edges


def test_replacements_do_not_change_a_previous_build() -> None:
    """Replace nested link and joint records, then remove a different edge."""
    builder = _fork()
    before = builder.build()
    builder.modify_link("pad", inertia={"mass": 2.5})
    builder.modify_joint("tip_to_pad", type="prismatic", axis=[1, 0, 0])
    after = builder.build()
    assert after.success
    pad = after.get_link("pad")
    joint = after.get_joint("tip_to_pad")
    assert pad is not None and pad.inertia.mass == 2.5
    assert joint is not None and joint.joint_type is JointType.PRISMATIC
    assert joint.axis == (1.0, 0.0, 0.0)
    builder.remove_joint("frame_to_post")
    assert before.get_total_mass() == 5 and before.get_total_dof() == 0
    assert before.get_joint("frame_to_post") is not None
    assert "frame_to_post" not in builder.get_joint_names()


def test_rejected_edits_preserve_graph_membership() -> None:
    """Bad links, dangling joints, duplicates and absent targets fail locally."""
    builder = _fork()
    before = builder.get_link_names(), builder.get_joint_names()
    with pytest.raises(ValueError, match="validation"):
        builder.add_link(Link("bad", Inertia(1, 1, 1, mass=-1)))
    with pytest.raises(ValueError, match="missing"):
        builder.add_joint(Joint("ghost", JointType.FIXED, "frame", "missing"))
    with pytest.raises(ValueError, match="already exists"):
        builder.add_link(Link("pad"))
    with pytest.raises(ValueError, match="already exists"):
        builder.add_joint(builder.joints[0])
    for edit in (builder.modify_link, builder.modify_joint, builder.remove_link):
        with pytest.raises(ValueError, match="not found"):
            edit("unknown")
    assert (builder.get_link_names(), builder.get_joint_names()) == before

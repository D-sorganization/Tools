"""Synthetic segment and humanoid scaling through the public parametric builder."""

import pytest

from shared.python.model_generation.builders.parametric_builder import (
    ParametricBuilder,
    ParametricConfig,
)
from shared.python.model_generation.core.types import GeometryType


@pytest.mark.parametrize(
    ("shape", "dimensions"),
    [
        (GeometryType.BOX, (0.2, 0.2, 0.5)),
        (GeometryType.CYLINDER, (0.1, 0.5)),
        (GeometryType.CAPSULE, (0.1, 0.3)),
        (GeometryType.SPHERE, (0.25,)),
    ],
)
def test_segment_dimensions_in_metres(
    shape: GeometryType, dimensions: tuple[float, ...]
) -> None:
    """The half-metre capsule includes both end caps in its overall length."""
    builder = ParametricBuilder(config=ParametricConfig(generate_collision=False))
    builder.set_parameters(height_m=2.0, mass_kg=40.0)
    builder.add_segment("part", None, 0.25, 0.25, shape, width_ratio=0.4)
    result = builder.build()
    assert result.success, result.error_message
    (link,) = result.links
    assert link.inertia.mass == pytest.approx(10)
    assert link.visual_geometry and link.visual_geometry.geometry_type == shape
    assert link.visual_geometry.dimensions == pytest.approx(dimensions)
    assert link.collision_geometry is None
    assert result.urdf_xml and "<collision>" not in result.urdf_xml


def test_shoulder_spacing_and_reset() -> None:
    """The width factor scales total spacing about the torso midline."""
    builder = ParametricBuilder().set_parameters(
        height_m=2.0, shoulder_width_factor=1.5
    )
    builder.set_parameters(mass_kg=80.0)
    result = builder.add_humanoid_segments().build()
    assert result.success, result.error_message
    offsets = {joint.child: joint.origin.xyz[1] for joint in result.joints}
    # Shoulder span is 23% of stature before applying the width factor.
    assert offsets["left_shoulder"] == pytest.approx(0.345)
    assert offsets["right_shoulder"] == pytest.approx(-0.345)
    builder.clear()
    assert not builder.links and not builder.joints
    assert (builder.height_m, builder.mass_kg) == (2.0, 80.0)
    assert result.get_link("pelvis") and result.get_joint("pelvis_to_lumbar")


@pytest.mark.parametrize("field", ["height_m", "mass_kg"])
def test_invalid_size(field: str) -> None:
    """Non-positive sizes cannot define a humanoid."""
    with pytest.raises(ValueError, match=field):
        ParametricBuilder().set_parameters(**{field: 0.0})


def test_duplicate_and_unresolved_segments() -> None:
    """A failed insertion must leave the original validation error intact."""
    builder = ParametricBuilder().add_segment("hand", "arm", 0.01, 0.1)
    with pytest.raises(ValueError, match="already exists"):
        builder.add_segment("hand", None, 0.2, 0.2)
    result = builder.build()
    assert not result.success and not result.urdf_xml
    assert result.error_message and "arm" in result.error_message
    assert [link.name for link in result.links] == ["hand"]

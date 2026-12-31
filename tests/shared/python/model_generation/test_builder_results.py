"""Graph queries, persistence and failure contracts shared by URDF builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from shared.python.model_generation.builders.manual_builder import (
    Handedness,
    ManualBuilder,
)
from shared.python.model_generation.converters.urdf_parser import URDFParser
from shared.python.model_generation.core.types import Inertia, Joint, JointType, Link

pytestmark = pytest.mark.unit


def test_result_uses_graph_root_and_counts_only_mobile_directions(
    tmp_path: Path,
) -> None:
    """The root need not be added first, and a fixed mount contributes no DOF."""
    builder = ManualBuilder()
    builder.robot_name = "bench & stand"
    builder.handedness = Handedness.LEFT
    for name, mass in (("slide", 0.5), ("frame", 2.0), ("pad", 0.25), ("tray", 1.0)):
        builder.add_link(Link(name, Inertia.from_box(mass, 0.1, 0.2, 0.3)))
    builder.add_joint(Joint("mount", JointType.FIXED, "slide", "pad"))
    builder.add_joint(Joint("rail", JointType.PRISMATIC, "frame", "slide"))
    builder.add_joint(Joint("table", JointType.PLANAR, "frame", "tray"))
    result = builder.build()
    assert result.success and result.urdf_xml
    root = result.get_root_link()
    assert root is not None and root.name == "frame"
    assert set(result.get_children("frame")) == {"slide", "tray"}
    assert result.get_children("pad") == []
    assert result.get_link("absent") is None and result.get_joint("absent") is None
    assert result.to_dict() == {
        "success": True,
        "link_count": 4,
        "joint_count": 3,
        "total_mass": 3.75,
        "total_dof": 4,
        "error_message": None,
        "output_path": None,
        "metadata": {"robot_name": "bench & stand", "handedness": "left"},
    }

    path = tmp_path / "fixtures" / "bench.urdf"
    assert builder.save(path, pretty_print=False) == path
    saved = URDFParser().parse(path)
    assert saved.name == builder.robot_name
    assert {(j.name, j.parent, j.child) for j in saved.joints} == {
        ("mount", "slide", "pad"),
        ("rail", "frame", "slide"),
        ("table", "frame", "tray"),
    }
    assert sum(link.inertia.mass for link in saved.links) == pytest.approx(3.75)


def test_collection_views_and_build_survive_builder_reset() -> None:
    """Clearing a returned list cannot alter the builder or an earlier build."""
    builder = ManualBuilder().add_segment({"name": "rack"})
    builder.add_segment({"name": "plate", "parent": "rack"})
    builder.links.clear()
    builder.joints.clear()
    assert (builder.link_count, builder.joint_count) == (2, 1)
    previous = builder.build()
    builder.clear()
    assert (builder.link_count, builder.joint_count) == (0, 0)
    assert previous.get_children("rack") == ["plate"]
    assert previous.get_total_mass() == 2
    empty = builder.build()
    assert not empty.success and empty.get_root_link() is None
    assert empty.urdf_xml is None


def test_deferred_validation_blocks_export_and_retains_failed_graph() -> None:
    """A dangling reference is inspectable and repairable after a failed build."""
    builder = ManualBuilder(validate_on_add=False)
    builder.add_link(Link("tray"))
    builder.add_joint(Joint("mount", JointType.FIXED, "rack", "tray"))
    failed = builder.build()
    assert not failed.success and failed.urdf_xml is None
    assert failed.validation is not None and not failed.validation.is_valid
    assert failed.error_message and "rack" in failed.error_message
    assert failed.get_joint("mount") is not None
    assert builder.add_link(Link("rack")).build().success
    assert failed.get_link("rack") is None


def test_warnings_retain_components_for_later_review() -> None:
    """A tiny positive mass and a nonunit axis each carry their own warning."""
    builder = ManualBuilder().add_link(Link("stand"))
    builder.add_link(Link("marker", Inertia(1e-8, 1e-8, 1e-8, mass=1e-8)))
    builder.add_joint(
        Joint("rail", JointType.PRISMATIC, "stand", "marker", axis=(2, 0, 0))
    )
    validation = builder.validate()
    assert validation.is_valid
    assert {w.component for w in validation.warnings} == {"marker", "rail"}


def test_missing_names_and_output_arguments_fail_before_io() -> None:
    """Reject null lookups and explicit nulls in export options."""
    builder = ManualBuilder().add_link(Link("frame"))
    result = builder.build()
    missing: Any = None
    for lookup in (result.get_link, result.get_joint):
        with pytest.raises(ValueError, match="name"):
            lookup(missing)
    with pytest.raises(ValueError, match="path"):
        builder.save(missing)
    with pytest.raises(ValueError, match="pretty_print"):
        builder.to_urdf(pretty_print=missing)


def test_explicit_nulls_cannot_silently_use_builder_defaults() -> None:
    """Omitted options have defaults, but an explicit null is an invalid edit."""
    missing: Any = None
    with pytest.raises(ValueError, match="robot_name"):
        ManualBuilder(missing)
    builder = ManualBuilder().add_link(Link("stand"))
    for edit in (
        builder.add_segment,
        builder.remove_joint,
        builder.mirror,
        builder.get_mirrored,
    ):
        with pytest.raises(ValueError, match="must be provided"):
            edit(missing)
    assert builder.handedness is Handedness.RIGHT
    assert builder.get_link_names() == ["stand"]

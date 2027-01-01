"""Exercise the core collision generator on synthetic geometry."""

from pathlib import Path

import numpy as np
import pytest

from shared.python.humanoid_character_builder.mesh.collision_generator import (
    CollisionGeometryGenerator,
    SimplificationMethod,
)


def test_missing_mesh_reports_failure(tmp_path: Path) -> None:
    """A missing input must not produce a collision component."""
    result = CollisionGeometryGenerator().generate(tmp_path / "missing.stl")
    assert not result.success and result.errors
    assert result.components == []
    assert result.original_triangles == result.final_triangles == 0
    assert result.volume_preservation == 0


@pytest.mark.parametrize("method", ["auto", "hybrid", SimplificationMethod.DECIMATION])
def test_rotated_box_pose_and_volume(method: str | SimplificationMethod) -> None:
    """A box at the triangle budget retains its world-space surface."""
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")  # Trimesh uses the spatial index for proximity.
    box = trimesh.creation.box(extents=(1, 2, 4))
    box.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 6, [1, 1, 0]))
    box.apply_translation((3, -1, 5))
    original = box.vertices.copy()
    result = CollisionGeometryGenerator().generate(box, method, max_triangles=12)
    assert result.success, result.errors
    (component,) = result.components
    assert component is not box and component.is_watertight
    assert component.center_mass == pytest.approx((3, -1, 5))
    assert component.volume == pytest.approx(8.0)
    assert result.original_triangles == result.final_triangles == 12
    assert result.reduction_ratio == pytest.approx(0.0)
    assert result.volume_preservation == pytest.approx(1.0)
    # Check every original corner independently of the sampled distance metric.
    _, distances, _ = trimesh.proximity.closest_point_naive(component, original)
    np.testing.assert_allclose(distances, 0.0, atol=1e-12)
    assert result.hausdorff_distance < 1e-8
    np.testing.assert_array_equal(box.vertices, original)


def test_auto_keeps_two_separated_parts_within_budget() -> None:
    """An under-budget disjoint mesh should retain the gap between its parts."""
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    part = trimesh.creation.icosphere(subdivisions=1)
    pair = trimesh.util.concatenate([part, part.copy().apply_translation([5, 0, 0])])
    result = CollisionGeometryGenerator().generate(
        pair, max_primitives=1, max_triangles=160
    )
    assert result.success, result.errors
    (component,) = result.components
    assert component.body_count == 2
    assert component.volume == pytest.approx(2 * part.volume)

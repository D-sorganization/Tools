"""Geometry checks on small, generated meshes and temporary exports."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from shared.python.humanoid_character_builder.mesh.mesh_processor import (
    LODGenerator,
    MeshExportConfig,
    MeshProcessor,
    PrimitiveMeshGenerator,
)


def test_box_segmentation_centres_and_scales_only_selected_vertices(
    tmp_path: Path,
) -> None:
    """A translated 20 x 40 x 60 mm part becomes a centred mesh in metres."""
    trimesh = pytest.importorskip("trimesh")
    part = PrimitiveMeshGenerator().create_box(20, 40, 60)
    part.apply_translation((100, 50, 0))
    scene = trimesh.util.concatenate([part, trimesh.creation.box()])
    original = scene.vertices.copy()
    processor = MeshProcessor()
    boxes = {
        "part": (part.bounds[0], part.bounds[1]),
        "empty": (np.full(3, -10), np.full(3, -5)),
    }
    config = MeshExportConfig(format="ply", center_at_origin=True, scale=0.001)
    segments = processor.segment_by_bounding_boxes(scene, boxes, tmp_path, config)
    selected, empty = segments["part"], segments["empty"]
    assert selected.success and selected.is_watertight
    assert (selected.vertex_count, selected.face_count) == (8, 12)
    assert selected.volume == pytest.approx(0.000048)
    assert selected.center_of_mass == pytest.approx((0, 0, 0))
    assert selected.mesh_path == tmp_path / "part.ply"
    info = processor.get_mesh_info(processor.load_mesh(selected.mesh_path))
    assert info["bounding_box_min"] == pytest.approx((-0.01, -0.02, -0.03))
    assert info["bounding_box_max"] == pytest.approx((0.01, 0.02, 0.03))
    assert not empty.success and empty.mesh_path is None and empty.error_message
    np.testing.assert_array_equal(scene.vertices, original)


def test_original_lod_round_trip_and_size_estimate(tmp_path: Path) -> None:
    """The full-detail export keeps its shape, counts and memory baseline."""
    pytest.importorskip("trimesh")
    mesh = PrimitiveMeshGenerator().create_cylinder(0.1, 0.4, sections=12)
    processor = MeshProcessor()
    with pytest.raises(FileNotFoundError):
        processor.load_mesh(tmp_path / "missing.stl")
    source = processor.export_mesh(mesh, tmp_path / "input" / "part.obj")
    assert source.suffix == ".stl"
    generator = LODGenerator()
    result = generator.generate_lods(source, tmp_path / "levels", [1.0], "ply")
    assert result.success, result.error_message
    (level,) = result.levels
    restored = processor.load_mesh(level.mesh_path)
    assert (level.vertex_count, level.face_count) == (26, 48)
    assert restored.extents == pytest.approx((0.2, 0.2, 0.4))
    estimate = generator.estimate_memory_savings(result)
    assert estimate["levels"][0]["estimated_bytes"] == 12 * (26 + 48)
    assert estimate["total_potential_savings_percent"] == 0


def test_lods_without_optional_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unavailable geometry support must not emit a partial LOD set."""
    monkeypatch.setitem(sys.modules, "trimesh", None)
    generator = LODGenerator()
    source = tmp_path / "part.ply"
    for generate in (generator.generate_lods, generator.generate_collision_lods):
        result = generate(source, tmp_path)
        assert not result.success and result.levels == []
        assert result.error_message and "trimesh" in result.error_message
        assert "error" in generator.estimate_memory_savings(result)


def test_collision_lods_report_actual_counts_when_reduction_fails(
    tmp_path: Path,
) -> None:
    """Fallback metadata must describe the retained geometry."""
    trimesh = pytest.importorskip("trimesh")
    mesh = PrimitiveMeshGenerator().create_sphere(0.1, subdivisions=1)
    processor = MeshProcessor()
    source = processor.export_mesh(mesh, tmp_path / "head.stl")
    with (
        patch.object(
            trimesh.Trimesh, "simplify_quadric_decimation", side_effect=RuntimeError
        ),
        patch("trimesh.voxel.ops.points_to_marching_cubes", side_effect=ValueError),
    ):
        result = LODGenerator().generate_collision_lods(source, tmp_path / "lods")
    assert result.success, result.error_message
    assert [level.level for level in result.levels] == [0, 1, 2]
    for level in result.levels:
        exported = processor.load_mesh(level.mesh_path)
        assert level.face_count == len(exported.faces) == len(mesh.faces)
        assert level.reduction_ratio == 1.0

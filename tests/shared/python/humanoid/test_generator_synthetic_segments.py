"""Test SMPL-X dispatch and segmentation using only small invented arrays."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import Mock, call, patch, sentinel

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from shared.python.humanoid_character_builder.core import (
    anthropometry,
    segment_definitions,
)
from shared.python.humanoid_character_builder.core.body_parameters import (
    BodyParameters,
    GenderModel,
)
from shared.python.humanoid_character_builder.generators import (
    MeshGenerator,
    _smplx_generator,
    mesh_generator_smplx,
)

MODEL = Path("synthetic-model")
HOME = Path("synthetic-home")
OUTPUT = Path("synthetic-output")
VISUAL = OUTPUT / "visual"
COLLISION = OUTPUT / "collision"


def _backends() -> tuple[Any, ...]:
    # The separate compatibility module uses this name for its SMPL-X class.
    return (
        MeshGenerator.create("smplx", model_path=MODEL),
        mesh_generator_smplx.PrimitiveMeshGenerator(model_path=MODEL),
    )


def _tensor(array: np.ndarray) -> Mock:
    tensor = Mock()
    tensor.detach.return_value = tensor
    tensor.cpu.return_value = tensor
    tensor.numpy.return_value = array
    return tensor


def _synthetic_model() -> tuple[Mock, np.ndarray]:
    # Exactly ten vertices per exportable group, nine below the cutoff,
    # then an unmapped joint. Use a distinct face for each group.
    labels = np.repeat([0, 15, 1, 23], [10, 10, 9, 1])
    indices = np.arange(len(labels), dtype=float)
    vertices = np.column_stack([indices, np.linspace(0, 4, len(labels)), -indices])
    model = Mock()
    model.faces = np.array([[0, 1, 2], [12, 13, 14], [21, 22, 23]])
    model.lbs_weights = _tensor(np.eye(24)[labels])
    model.return_value.vertices = _tensor(vertices[None, ...].copy())
    return model, vertices


def _sliced_mesh() -> Mock:
    # The Y axis spans 3..13. Two opposing sets lie in its bottom 6%.
    mesh = Mock()
    mesh.bounds = np.array([[-1, 3, 0], [1, 13, 1]])
    mesh.vertices = np.repeat(
        [[1, 3.2, 0], [-1, 3.2, 0], [0, 3.2, 0], [0, 12.5, 0]],
        [10, 10, 10, 10],
        axis=0,
    )
    # The head group has enough vertices but no incident face.
    mesh.faces = np.array([[1, 2, 3], [12, 13, 14], [21, 22, 23]])
    return mesh


class TestSyntheticSegments(TestCase):
    """Exercise both implementations without optional backends or disk lookup."""

    def setUp(self) -> None:
        self.params = BodyParameters(height_m=2.0, mass_kg=70.0)
        self.mkdir = self.enterContext(patch.object(Path, "mkdir", autospec=True))
        self.home = self.enterContext(patch.object(Path, "home", return_value=HOME))
        self.exists = self.enterContext(
            patch.object(Path, "exists", autospec=True, return_value=False)
        )
        self.smplx = Mock()
        self.torch = Mock()
        self.trimesh = Mock()
        self.enterContext(
            patch.dict(
                sys.modules,
                {"smplx": self.smplx, "torch": self.torch, "trimesh": self.trimesh},
            )
        )

    def _check_export(self, result: Any, mesh: Mock, name: str) -> None:
        visual = VISUAL / f"{name}.stl"
        collision = COLLISION / f"{name}.stl"
        self.assertEqual(result.mesh_paths[name], visual)
        self.assertEqual(result.collision_paths[name], collision)
        mesh.export.assert_called_once_with(str(visual))
        mesh.convex_hull.export.assert_called_once_with(str(collision))

    def test_missing_inputs_precede_directory_creation(self) -> None:
        """Missing parameters and optional modules must stop generation early."""
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                self.assertEqual(backend.backend_name, "smplx")
                self.assertIn("pelvis", backend.get_supported_segments())
                self.assertTrue(backend.is_available)
                with self.assertRaisesRegex(ValueError, "params must be provided"):
                    backend.generate(None, OUTPUT)
                with patch.dict(sys.modules, {"smplx": None}):
                    self.assertFalse(backend.is_available)
                    result = backend.generate(self.params, OUTPUT)
                    self.assertFalse(result.success)
                    self.assertIn("smplx", result.error_message)
                with patch.dict(sys.modules, {"torch": None}):
                    result = backend.generate(self.params, OUTPUT)
                    self.assertFalse(result.success)
                    self.assertIn("Missing dependency", result.error_message)
        self.mkdir.assert_not_called()
        self.exists.assert_not_called()
        self.smplx.create.assert_not_called()

    def test_explicit_and_discovered_locations_are_cached(self) -> None:
        """All path predicates operate on an invented directory listing."""
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                self.home.reset_mock()
                self.exists.side_effect = {MODEL}.__contains__
                self.assertEqual(backend._find_model_path(), MODEL)
                self.home.assert_not_called()
                folder = HOME / "smplx"
                listing = {HOME / ".smplx", folder, folder / "SMPLX_MALE.npz"}
                self.exists.side_effect = listing.__contains__
                self.assertEqual(backend._find_model_path(), folder)
                self.assertEqual(backend.model_path, folder)
                self.home.reset_mock()
                self.assertEqual(backend._find_model_path(), folder)
                self.home.assert_not_called()
                self.exists.side_effect = None
                self.assertIsNone(backend._find_model_path())
        self.smplx.create.assert_not_called()

    def test_coefficients_are_centered_clipped_and_ordered(self) -> None:
        """Check independent scaling and the three reserved output positions."""
        neutral = BodyParameters(height_m=1.7, mass_kg=70.0)
        extremes = BodyParameters(
            height_m=3.0,
            mass_kg=200.0,
            muscularity=0.75,
            torso_length_factor=0.25,
            leg_length_factor=1.25,
            shoulder_width_factor=2.0,
            hip_width_factor=0.75,
        )
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                with self.assertRaisesRegex(ValueError, "params must be provided"):
                    backend._params_to_betas(None)
                assert_array_equal(backend._params_to_betas(neutral), np.zeros(10))
                assert_allclose(
                    backend._params_to_betas(extremes),
                    [3, 2, 0.25, -1, 0.5, 1, -0.5, 0, 0, 0],
                )

    def test_public_generation_scales_and_partitions_synthetic_vertices(self) -> None:
        """Generate, group and export using only in-memory provider doubles."""
        self.exists.side_effect = {MODEL}.__contains__
        self.params.gender_model = GenderModel.MALE
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                self.smplx.reset_mock()
                self.trimesh.reset_mock()
                self.torch.reset_mock()
                model, vertices = _synthetic_model()
                self.smplx.create.return_value = model
                self.torch.tensor.return_value.unsqueeze.return_value = sentinel.batch
                mesh = Mock(faces=model.faces)
                self.trimesh.Trimesh.return_value = mesh
                pelvis, head = Mock(), Mock()
                mesh.submesh.side_effect = [pelvis, head]
                result = backend.generate(self.params, OUTPUT)
                self.smplx.create.assert_called_once_with(
                    MODEL,
                    model_type="smplx",
                    gender="male",
                    use_pca=False,
                    flat_hand_mean=True,
                )
                self._check_model_input(model)
                self.trimesh.Trimesh.assert_called_once()
                arguments = self.trimesh.Trimesh.call_args.kwargs
                assert_allclose(arguments["vertices"], vertices / 2)
                assert_array_equal(arguments["faces"], model.faces)
                mesh.export.assert_called_once_with(str(VISUAL / "humanoid_full.obj"))
                self.assertTrue(result.success)
                self.assertEqual(
                    result.metadata, {"backend": "smplx", "num_segments": 2}
                )
                self.assertEqual(
                    result.vertex_groups,
                    {
                        "pelvis": list(range(10)),
                        "head": list(range(10, 20)),
                        "left_thigh": list(range(20, 29)),
                    },
                )
                self._check_faces(mesh)
                self._check_export(result, pelvis, "pelvis")
                self._check_export(result, head, "head")
        self.home.assert_not_called()

    def _check_model_input(self, model: Mock) -> None:
        self.torch.tensor.assert_called_once()
        params = self.torch.tensor.call_args
        self.assertIs(params.kwargs["dtype"], self.torch.float32)
        assert_allclose(params.args[0], [1.5] + [0] * 9)
        self.torch.tensor.return_value.unsqueeze.assert_called_once_with(0)
        model.assert_called_once_with(betas=sentinel.batch)

    def _check_faces(self, mesh: Mock) -> None:
        self.assertEqual(
            mesh.submesh.call_args_list,
            [call([[0]], append=True), call([[1]], append=True)],
        )

    def test_missing_model_uses_the_public_primitive_fallback(self) -> None:
        """The public factory must forward parameters and extra options."""
        backend = MeshGenerator.create("smplx")
        with (
            patch.object(
                _smplx_generator, "PrimitiveMeshGenerator", autospec=True
            ) as fallback,
            self.assertLogs(_smplx_generator.__name__, level="WARNING"),
        ):
            fallback.return_value.generate.return_value = sentinel.result
            result = backend.generate(self.params, OUTPUT, detail="low")
            self.assertIs(result, sentinel.result)
            fallback.return_value.generate.assert_called_once_with(
                self.params, OUTPUT, detail="low"
            )
        self.smplx.create.assert_not_called()

    def test_factory_fallback_exports_through_the_real_primitive_backend(self) -> None:
        """A missing model can still yield paired meshes for an invented block."""
        catalog = {"block": segment_definitions.SegmentDefinition("block")}
        with (
            patch.object(segment_definitions, "HUMANOID_SEGMENTS", catalog),
            patch.object(anthropometry, "estimate_segment_dimensions", return_value={}),
            self.assertLogs(_smplx_generator.__name__, level="WARNING"),
        ):
            result = MeshGenerator.create("smplx").generate(self.params, OUTPUT)
        self.assertTrue(result.success)
        self.assertEqual(result.metadata, {"backend": "primitive"})
        self.smplx.create.assert_not_called()
        self._check_export(result, self.trimesh.creation.box.return_value, "block")

    def test_model_failure_uses_the_public_primitive_fallback(self) -> None:
        """A rejected synthetic model should not reach mesh construction."""
        self.exists.side_effect = {MODEL}.__contains__
        self.smplx.create.side_effect = ValueError("no model")
        backend = MeshGenerator.create("smplx", model_path=MODEL)
        with (
            patch.object(
                _smplx_generator, "PrimitiveMeshGenerator", autospec=True
            ) as fallback,
            self.assertLogs(_smplx_generator.__name__, level="ERROR"),
        ):
            result = backend.generate(self.params, OUTPUT)
            self.assertIs(result, fallback.return_value.generate.return_value)
            fallback.return_value.generate.assert_called_once_with(self.params, OUTPUT)
        self.trimesh.Trimesh.assert_not_called()

    def test_sparse_and_faceless_groups_precede_local_extraction_failure(self) -> None:
        """Filter unsupported, sparse and faceless groups before submesh export."""
        groups = {
            "unknown": list(range(10)),
            "neck": list(range(9)),
            "pelvis": list(range(10, 20)),
            "left_foot": list(range(20, 30)),
            "right_foot": list(range(30, 40)),
        }
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                mesh = Mock(faces=np.array([[0, 1, 2], [20, 21, 22], [30, 31, 32]]))
                right = Mock()
                mesh.submesh.side_effect = [ValueError("no surface"), right]
                with self.assertLogs(type(backend).__module__, level="WARNING") as logs:
                    visual, collision = backend._extract_smplx_segments(
                        mesh,
                        VISUAL,
                        COLLISION,
                        groups,
                        backend.get_supported_segments(),
                    )
                self.assertIn("left_foot", logs.output[0])
                self.assertEqual(
                    mesh.submesh.call_args_list,
                    [call([[1]], append=True), call([[2]], append=True)],
                )
                self.assertEqual(visual, {"right_foot": VISUAL / "right_foot.stl"})
                self.assertEqual(
                    collision, {"right_foot": COLLISION / "right_foot.stl"}
                )

    def test_bad_assignment_array_falls_back_to_height_and_side(self) -> None:
        """Check translated Y bounds and opposite X signs using point clusters."""
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                model = SimpleNamespace(lbs_weights=_tensor(np.empty((2, 0))))
                mesh = _sliced_mesh()
                left, right = Mock(), Mock()
                mesh.submesh.side_effect = [left, right]
                with self.assertLogs(type(backend).__module__, level="WARNING"):
                    result = backend._segment_smplx_mesh(
                        mesh, model, VISUAL, COLLISION, self.params
                    )
                self.assertTrue(result.success)
                self.assertEqual(result.metadata["method"], "z_segmentation")
                self.assertEqual(set(result.mesh_paths), {"left_foot", "right_foot"})
                self._check_faces(mesh)
                self._check_export(result, left, "left_foot")
                self._check_export(result, right, "right_foot")

    def test_slice_failure_is_isolated_to_one_side(self) -> None:
        """Continue after a local slicing error and skip unsupported catalog entries."""
        catalog = {key: object() for key in ("left_foot", "right_foot")}
        self.enterContext(
            patch.object(segment_definitions, "HUMANOID_SEGMENTS", catalog)
        )
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                mesh = _sliced_mesh()
                right = Mock()
                mesh.submesh.side_effect = [TypeError("bad slice"), right]
                with self.assertLogs(type(backend).__module__, level="WARNING") as logs:
                    result = backend._fallback_z_segmentation(
                        mesh, VISUAL, COLLISION, self.params
                    )
                self.assertIn("left_foot", logs.output[0])
                self.assertTrue(result.success)
                self.assertEqual(set(result.mesh_paths), {"right_foot"})
                self._check_export(result, right, "right_foot")

    def test_missing_output_is_rejected_before_geometry_access(self) -> None:
        """Each segmentation helper must guard its visual destination."""
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                with self.assertRaisesRegex(ValueError, "visual_dir"):
                    backend._segment_smplx_mesh(
                        None, None, None, COLLISION, self.params
                    )
                with self.assertRaisesRegex(ValueError, "visual_dir"):
                    backend._extract_smplx_segments(None, None, COLLISION, {}, {})
                with self.assertRaisesRegex(ValueError, "visual_dir"):
                    backend._fallback_z_segmentation(None, None, COLLISION, self.params)
        self.mkdir.assert_not_called()

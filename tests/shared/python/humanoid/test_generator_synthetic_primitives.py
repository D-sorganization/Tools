"""Primitive mesh dispatch and export contracts with synthetic shapes only."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import Mock, call, patch

from shared.python.humanoid_character_builder.core import (
    anthropometry,
    segment_definitions,
)
from shared.python.humanoid_character_builder.core.body_parameters import BodyParameters
from shared.python.humanoid_character_builder.core.segment_definitions import (
    GeometrySpec,
    GeometryType,
    SegmentDefinition,
)
from shared.python.humanoid_character_builder.generators import (
    MeshGenerator,
    mesh_generator_primitive,
)

OUTPUT = Path("synthetic-output")


def _backends() -> tuple[Any, ...]:
    return (
        MeshGenerator.create("primitive"),
        mesh_generator_primitive.PrimitiveMeshGenerator(),
    )


def _segment(name: str, shape: GeometryType) -> SegmentDefinition:
    return SegmentDefinition(name=name, visual_geometry=GeometrySpec(shape))


class TestSyntheticPrimitives(TestCase):
    """Run both implementations with a controlled segment catalog."""

    def setUp(self) -> None:
        self.params = BodyParameters()
        self.catalog = {
            "round": _segment("round", GeometryType.SPHERE),
            "tube": _segment("tube", GeometryType.CYLINDER),
            "short": _segment("short", GeometryType.CAPSULE),
            "block": _segment("block", GeometryType.BOX),
        }
        self.enterContext(
            patch.object(segment_definitions, "HUMANOID_SEGMENTS", self.catalog)
        )
        self.mkdir = self.enterContext(patch.object(Path, "mkdir", autospec=True))
        self.estimate = self.enterContext(
            patch.object(anthropometry, "estimate_segment_dimensions", autospec=True)
        )
        self.estimate.return_value = {
            "round": {"length": 6.0, "width": 1.0, "depth": 1.0},
            "tube": {"length": 8.0, "width": 2.0, "depth": 4.0},
            "short": {"length": 1.0, "width": 2.0, "depth": 2.0},
            "block": {"length": 5.0, "width": 3.0, "depth": 4.0},
        }

    def _generate(self, backend: Any, creation: Mock) -> Any:
        fake = SimpleNamespace(creation=creation)
        with patch.dict(sys.modules, {"trimesh": fake}):
            self.assertTrue(backend.is_available)
            return backend.generate(self.params, OUTPUT)

    def _check_exports(self, result: Any, shape: Mock, name: str) -> None:
        self.assertEqual(result.mesh_paths[name], OUTPUT / "visual" / f"{name}.stl")
        self.assertEqual(
            result.collision_paths[name], OUTPUT / "collision" / f"{name}.stl"
        )
        self.assertEqual(
            shape.mock_calls,
            [
                call.export(str(result.mesh_paths[name])),
                call.convex_hull.export(str(result.collision_paths[name])),
            ],
        )

    def test_unavailable_dependency_and_missing_parameters(self) -> None:
        """Reject missing inputs before making directories or estimating sizes."""
        for backend in _backends():
            with (
                self.subTest(backend=type(backend)),
                patch.dict(sys.modules, {"trimesh": None}),
            ):
                self.assertFalse(backend.is_available)
                with self.assertRaisesRegex(ValueError, "params must be provided"):
                    backend.generate(None, OUTPUT)
                result = backend.generate(self.params, OUTPUT)
                self.assertFalse(result.success)
                self.assertIn("trimesh", result.error_message)
                self.assertEqual(result.mesh_paths, {})
        self.mkdir.assert_not_called()
        self.estimate.assert_not_called()

    def test_shapes_sizes_and_paired_exports(self) -> None:
        """Verify each constructor's axis order and the minimum capsule height."""
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                self.mkdir.reset_mock()
                factory = Mock()
                self.assertEqual(backend.backend_name, "primitive")
                self.assertEqual(backend.get_supported_segments(), list(self.catalog))
                result = self._generate(backend, factory)
                self.assertTrue(result.success)
                self.assertEqual(result.metadata, {"backend": "primitive"})
                self.assertEqual(set(result.mesh_paths), set(self.catalog))
                self.assertEqual(set(result.collision_paths), set(self.catalog))
                self.estimate.assert_called_with(
                    self.params.height_m, self.params.get_effective_gender_factor()
                )
                self.assertEqual(
                    self.mkdir.call_args_list,
                    [
                        call(OUTPUT / "visual", parents=True, exist_ok=True),
                        call(OUTPUT / "collision", parents=True, exist_ok=True),
                    ],
                )
                factory.icosphere.assert_called_once_with(radius=3.0, subdivisions=2)
                factory.cylinder.assert_called_once_with(
                    radius=1.5, height=8.0, sections=16
                )
                factory.capsule.assert_called_once_with(
                    radius=1.0, height=0.01, count=[8, 8]
                )
                factory.box.assert_called_once_with(extents=(3.0, 4.0, 5.0))
                self._check_exports(result, factory.icosphere.return_value, "round")
                self._check_exports(result, factory.cylinder.return_value, "tube")
                self._check_exports(result, factory.capsule.return_value, "short")
                self._check_exports(result, factory.box.return_value, "block")

    def test_default_sizes_and_unclamped_capsule(self) -> None:
        """Cover a missing dimension entry and a capsule with room for end caps."""
        self.estimate.return_value.pop("block")
        self.estimate.return_value["short"]["length"] = 6.0
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                factory = Mock()
                result = self._generate(backend, factory)
                self.assertTrue(result.success)
                factory.box.assert_called_once_with(extents=(0.05, 0.05, 0.1))
                factory.capsule.assert_called_once_with(
                    radius=1.0, height=4.0, count=[8, 8]
                )

    def test_bad_segment_is_omitted_without_losing_later_exports(self) -> None:
        """A local construction failure should not discard the other shapes."""
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                factory = Mock()
                factory.cylinder.side_effect = ValueError("no faces")
                with self.assertLogs(type(backend).__module__, level="WARNING") as logs:
                    result = self._generate(backend, factory)
                self.assertIn("tube", logs.output[0])
                self.assertTrue(result.success)
                expected = {"round", "short", "block"}
                self.assertEqual(set(result.mesh_paths), expected)
                self.assertEqual(set(result.collision_paths), expected)
                self._check_exports(result, factory.box.return_value, "block")

    def test_no_exportable_segment_is_a_failure(self) -> None:
        """Empty catalogs and all-failed requests must not report success."""
        self.catalog.clear()
        for backend in _backends():
            with self.subTest(backend=type(backend)):
                factory = Mock()
                self.assertFalse(self._generate(backend, factory).success)
                self.catalog["only"] = _segment("only", GeometryType.BOX)
                factory.box.side_effect = TypeError("bad dimensions")
                with self.assertLogs(type(backend).__module__, level="WARNING"):
                    result = self._generate(backend, factory)
                self.assertFalse(result.success)
                self.assertEqual(result.mesh_paths, {})
                self.assertEqual(result.collision_paths, {})
                self.catalog.clear()

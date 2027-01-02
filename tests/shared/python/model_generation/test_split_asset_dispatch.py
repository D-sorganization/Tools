"""Exercise the public split asset routes without a server or a backing store."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

import numpy as np

from shared.python.model_generation import editor, library
from shared.python.model_generation.api import (
    APIRequest,
    APIResponse,
    HTTPMethod,
    ModelGenerationAPI,
    rest_api_support,
)
from shared.python.model_generation.library import ModelCategory, ModelEntry

MESH = b"solid sample\nendsolid sample\n"
URDF = '<robot name="sample"><link name="base"/></robot>'
LIBRARY = "/api/v1/library/models"


class TestPrimitiveRequests(TestCase):
    """Exercise schema validation at the dispatch boundary."""

    def _calculate(self, body: dict[str, object]) -> APIResponse:
        request = APIRequest(HTTPMethod.POST, "/api/v1/inertia/calculate", body=body)
        return ModelGenerationAPI().handle_request(request)

    def test_missing_unknown_and_incomplete_shapes(self) -> None:
        """A wrong dimension count must fail before any shape is built."""
        for shape, dimensions, message in (
            ("", [], "Missing 'shape'"),
            ("oval", [1], "Unknown shape"),
            ("box", [1, 2], "3 dimensions"),
            ("cylinder", [1], "2 dimensions (radius, length)"),
            ("sphere", [1, 2], "1 dimension (radius)"),
            ("capsule", [], "2 dimensions (radius, length)"),
            ("box", None, "Calculation failed"),
        ):
            with self.subTest(shape=shape, dimensions=dimensions):
                result = self._calculate({"shape": shape, "dimensions": dimensions})
                self.assertEqual(result.status_code, 400)
                assert isinstance(result.body, dict)
                self.assertIn(message, result.body["error"])

    def test_shape_dispatch_and_tensor_order(self) -> None:
        """Use asymmetric dimensions to distinguish the axial components."""
        for shape, dimensions, axial in (
            ("box", [1, 2, 3], 5.0),
            ("cylinder", [1, 2], 6.0),
            ("sphere", [1], 4.8),
            ("capsule", [1, 2], 5.52),
        ):
            with self.subTest(shape=shape):
                body = {"shape": shape, "dimensions": dimensions, "mass": 12.0}
                response = self._calculate(body)
                self.assertEqual(response.status_code, 200)
                assert isinstance(response.body, dict)
                tensor = response.body["inertia"]
                self.assertAlmostEqual(tensor["izz"], axial)
                self.assertEqual([tensor[k] for k in ("ixy", "ixz", "iyz")], [0] * 3)
                self.assertTrue(response.body["is_positive_definite"])
                self.assertTrue(response.body["satisfies_triangle_inequality"])


class TestMeshRequests(TestCase):
    """Keep the real upload checks and temporary-file lifecycle in the path."""

    def setUp(self) -> None:
        self.loader = Mock()
        self.enterContext(patch.dict(sys.modules, {"trimesh": self.loader}))
        filesystem = self.enterContext(patch.object(rest_api_support, "tempfile"))
        self.temp = filesystem.NamedTemporaryFile
        self.handle = self.temp.return_value.__enter__.return_value
        self.handle.name = "synthetic.stl"
        self.unlink = self.enterContext(patch.object(Path, "unlink", autospec=True))

    def _upload(self, data: bytes = MESH, **fields: object) -> APIResponse:
        request = APIRequest(
            HTTPMethod.POST,
            "/api/v1/inertia/from-mesh",
            body=fields,
            files={"mesh": data},
        )
        return ModelGenerationAPI().handle_request(request)

    def test_invalid_uploads_never_reach_storage_or_parser(self) -> None:
        """Use a small test limit to verify the one-byte boundary."""
        with patch.object(rest_api_support, "MAX_MESH_UPLOAD_BYTES", len(MESH)):
            cases = (
                (b"", {"mass": 1}, 400, "Missing mesh"),
                (MESH, {}, 400, "mass"),
                (MESH, {"mass": 1, "filename": "sample.txt"}, 413, "Unsupported"),
                (MESH, {"mass": 1, "filename": "sample"}, 413, "Unsupported"),
                (MESH + b" ", {"mass": 1}, 413, "exceeds"),
            )
            for data, fields, status, message in cases:
                with self.subTest(fields=fields, size=len(data)):
                    response = self._upload(data, **fields)
                    self.assertEqual(response.status_code, status)
                    assert isinstance(response.body, dict)
                    self.assertIn(message, response.body["error"])
        self.temp.assert_not_called()
        self.loader.load.assert_not_called()

    def test_maximum_size_scales_all_six_components(self) -> None:
        """Check the full tensor, center and volume on a mixed-case suffix."""
        self.loader.load.return_value = SimpleNamespace(
            volume=3.0,
            mass=2.0,
            center_mass=np.array([1, 3, 5]),
            moment_inertia=np.array([[4, 1, -1], [1, 5, 2], [-1, 2, 6]]),
        )
        with patch.object(rest_api_support, "MAX_MESH_UPLOAD_BYTES", len(MESH)):
            response = self._upload(mass=4, filename="sample.StL")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.body,
            {
                "mass": 4,
                "volume": 3,
                "center_of_mass": [1, 3, 5],
                "inertia": {
                    "ixx": 8,
                    "iyy": 10,
                    "izz": 12,
                    "ixy": 2,
                    "ixz": -2,
                    "iyz": 4,
                },
            },
        )
        self.temp.assert_called_once_with(mode="wb", suffix=".stl", delete=False)
        self.handle.write.assert_called_once_with(MESH)
        self.loader.load.assert_called_once_with(Path(self.handle.name))
        self.unlink.assert_called_once_with(Path(self.handle.name), missing_ok=True)

    def test_density_is_forwarded_to_mesh(self) -> None:
        """Use a mesh whose mass is computed from the assigned density."""

        class Mesh:
            volume = 2.0
            density = 1.0
            center_mass = np.zeros(3)
            moment_inertia = np.eye(3)

            @property
            def mass(self) -> float:
                return self.volume * self.density

        self.loader.load.return_value = Mesh()
        response = self._upload(density=4)
        self.assertEqual(response.status_code, 200)
        assert isinstance(response.body, dict)
        self.assertEqual(response.body["mass"], 8)
        self.assertEqual(response.body["volume"], 2)

    def test_unavailable_reader_never_creates_a_file(self) -> None:
        """A missing optional library is distinct from malformed mesh data."""
        with patch.dict(sys.modules, {"trimesh": None}):
            response = self._upload(mass=2)
        self.assertEqual(response.status_code, 501)
        self.temp.assert_not_called()

    def test_reader_errors_close_and_unlink_the_payload(self) -> None:
        """The temporary path must be cleaned up for both reader error paths."""
        self.loader.load.side_effect = [ValueError("empty shape"), RuntimeError()]
        known = self._upload(mass=2)
        with self.assertLogs("shared.python.model_generation.api", level="WARNING"):
            unexpected = self._upload(mass=2)
        self.assertEqual(known.status_code, 400)
        self.assertEqual(known.body, {"error": "Mesh processing failed: empty shape"})
        self.assertEqual(unexpected.status_code, 400)
        self.assertEqual(unexpected.body, {"error": "Mesh processing failed"})
        self.assertEqual(self.temp.return_value.__exit__.call_count, 2)
        cleanup = call(Path(self.handle.name), missing_ok=True)
        self.assertEqual(self.unlink.call_args_list, [cleanup, cleanup])


class TestLibraryRequests(TestCase):
    """Use an isolated service double and real library metadata."""

    def setUp(self) -> None:
        self.api = ModelGenerationAPI()
        self.factory = self.enterContext(
            patch.object(library, "ModelLibrary", autospec=True)
        )
        self.store = self.factory.return_value

    def test_list_preserves_filters_and_public_fields(self) -> None:
        """Only the summary fields belong in the list response."""
        self.store.list_models.return_value = [
            ModelEntry(
                id="a",
                name="Arm",
                category=ModelCategory.ROBOT_ARM,
                tags=["blue"],
                urdf_path=Path("sample.urdf"),
            )
        ]
        query = {
            "category": "robot_arm",
            "source": "local",
            "search": "Arm",
            "tags": "blue,red",
        }
        request = APIRequest(HTTPMethod.GET, LIBRARY, query_params=query)
        result = self.api.handle_request(request)
        self.store.list_models.assert_called_once_with(
            category="robot_arm", source="local", search="Arm", tags=["blue", "red"]
        )
        summary = {
            "id": "a",
            "name": "Arm",
            "category": "robot_arm",
            "tags": ["blue"],
            "source": "local",
            "description": "",
        }
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.body, {"models": [summary], "count": 1})

    def test_empty_and_extra_path_parts_do_not_open_the_store(self) -> None:
        """Reject incomplete IDs, extra path segments and missing content."""
        for method, suffix, status in (
            (HTTPMethod.GET, "/", 400),
            (HTTPMethod.DELETE, "/", 400),
            (HTTPMethod.GET, "//download", 400),
            (HTTPMethod.GET, "/a/extra/download", 404),
            (HTTPMethod.POST, "", 400),
        ):
            with self.subTest(method=method, suffix=suffix):
                result = self.api.handle_request(APIRequest(method, LIBRARY + suffix))
                self.assertEqual(result.status_code, status)
                self.assertIn("error", result.body)
        self.factory.assert_not_called()

    def test_unknown_model_is_not_a_success(self) -> None:
        """Both metadata and download should report an unknown ID."""
        self.store.list_models.return_value = []
        self.store.load_model.return_value = None
        for suffix in ("/absent", "/absent/download"):
            with self.subTest(suffix=suffix):
                request = APIRequest(HTTPMethod.GET, LIBRARY + suffix)
                result = self.api.handle_request(request)
                self.assertEqual(result.status_code, 404)
                self.assertEqual(result.body, {"error": "Model not found: absent"})

    def test_download_uses_path_id_and_serializes_the_model(self) -> None:
        """Route parameters take precedence over an ordinary query parameter."""
        model = SimpleNamespace(name="display", to_urdf=Mock(return_value=URDF))
        self.store.load_model.return_value = model
        request = APIRequest(
            HTTPMethod.GET, LIBRARY + "/a/download", query_params={"model_id": "b"}
        )
        result = self.api.handle_request(request)
        self.store.load_model.assert_called_once_with("a")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.body, URDF.encode())
        self.assertEqual(result.content_type, "application/xml")
        self.assertEqual(
            result.headers["Content-Disposition"], 'attachment; filename="display.urdf"'
        )

    def test_removal_defaults_to_preserving_cached_files(self) -> None:
        """Flags are handed only to the in-memory service double."""
        cases = (({}, False, True), ({"delete_files": "YES"}, True, False))
        for query, flag, removed in cases:
            with self.subTest(query=query):
                self.store.remove_model.return_value = removed
                request = APIRequest(
                    HTTPMethod.DELETE, LIBRARY + "/a", query_params=query
                )
                result = self.api.handle_request(request)
                self.store.remove_model.assert_called_with("a", delete_files=flag)
                self.assertEqual(result.status_code, 200 if removed else 404)
                if removed:
                    self.assertEqual(result.body, {"removed": True, "id": "a"})

    def test_failed_import_maps_category_and_cleans_up(self) -> None:
        """An unrecognized category falls back to OTHER before storage."""
        self.store.add_local_model.return_value = None
        cases = (("robot_arm", ModelCategory.ROBOT_ARM), ("new", ModelCategory.OTHER))
        for value, category in cases:
            with (
                self.subTest(value=value),
                patch.object(rest_api_support, "tempfile") as filesystem,
                patch.object(Path, "unlink", autospec=True) as unlink,
            ):
                temp = filesystem.NamedTemporaryFile
                handle = temp.return_value.__enter__.return_value
                handle.name = "local.urdf"
                request = APIRequest(
                    HTTPMethod.POST,
                    LIBRARY,
                    body={"category": value, "name": "Arm", "tags": ["blue"]},
                    files={"file": URDF.encode()},
                )
                result = self.api.handle_request(request)
                self.assertEqual(result.status_code, 400)
                self.assertEqual(result.body, {"error": "Failed to add model"})
                temp.assert_called_once_with(mode="w", suffix=".urdf", delete=False)
                handle.write.assert_called_once_with(URDF)
                self.store.add_local_model.assert_called_with(
                    urdf_path=Path(handle.name),
                    name="Arm",
                    category=category,
                    tags=["blue"],
                )
                unlink.assert_called_once_with(Path(handle.name), missing_ok=True)


class TestCompositionDispatch(TestCase):
    """Check the handler's service calls without executing any editor operations."""

    def _compose(self, **body: object) -> APIResponse:
        request = APIRequest(HTTPMethod.POST, "/api/v1/editor/compose", body=body)
        return ModelGenerationAPI().handle_request(request)

    def test_missing_or_invalid_source_stops_before_output(self) -> None:
        """A rejected source must not create an output model."""
        with patch.object(editor, "FrankensteinEditor", autospec=True) as factory:
            self.assertEqual(self._compose().status_code, 400)
            factory.assert_not_called()
            service = factory.return_value
            service.load_model_string.side_effect = ValueError("missing root")
            result = self._compose(sources={"part": URDF})
            self.assertEqual(result.status_code, 400)
            self.assertEqual(
                result.body, {"error": "Failed to load model 'part': missing root"}
            )
            service.create_model.assert_not_called()

    def test_ordered_operation_handoff_and_counts(self) -> None:
        """Preserve order and scope all mutations to the synthetic output."""
        operations = [
            {"type": "copy_subtree", "source": "part", "link": "base"},
            {"type": "paste", "attach_to": "root", "prefix": "new_"},
            {"type": "rename", "old_name": "new_base", "new_name": "tip"},
            {"type": "delete_subtree", "link": "old"},
        ]
        with patch.object(editor, "FrankensteinEditor", autospec=True) as factory:
            service = factory.return_value
            service.export_model.return_value = URDF
            service.get_model_statistics.return_value = {
                "link_count": 2,
                "joint_count": 1,
            }
            response = self._compose(
                sources={"part": URDF}, operations=operations, name="sample"
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.body, {"name": "sample", "links": 2, "joints": 1, "urdf": URDF}
        )
        self.assertEqual(
            service.method_calls,
            [
                call.load_model_string("part", URDF, read_only=True),
                call.create_model("output", "sample"),
                call.copy_subtree("part", "base"),
                call.paste("output", attach_to="root", prefix="new_"),
                call.rename_link("output", "new_base", "tip"),
                call.delete_subtree("output", "old"),
                call.export_model("output"),
                call.get_model_statistics("output"),
            ],
        )

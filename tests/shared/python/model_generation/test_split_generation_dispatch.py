"""Exercise split generation handlers through the framework-neutral public API."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from shared.python.model_generation.api import (
    APIRequest,
    APIResponse,
    HTTPMethod,
    ModelGenerationAPI,
    rest_api_support,
)
from shared.python.model_generation.builders import parametric_builder
from shared.python.model_generation.builders.base_builder import BuildResult
from shared.python.model_generation.converters import mjcf_converter, simscape
from shared.python.model_generation.converters.urdf_parser import (
    ParsedModel,
    URDFParser,
)
from shared.python.model_generation.core.types import Joint, Link, Material
from shared.python.model_generation.editor import text_editor
from shared.python.model_generation.editor.text_editor import (
    ValidationMessage,
    ValidationSeverity,
)

URDF = '<robot name="kit"><link name="base"/></robot>'
MJCF = '<mujoco model="kit"/>'
BASE = {"name": "base"}
TIP = {"name": "tip"}
JOINT = {"name": "mount", "parent": "base", "child": "tip", "type": "fixed"}


class TestGenerationDispatch(TestCase):
    """Verify request selection, reported failures and output contracts."""

    def setUp(self) -> None:
        self.api = ModelGenerationAPI(prefix="/local")

    def _post(self, route: str, **fields: Any) -> APIResponse:
        request = APIRequest(HTTPMethod.POST, f"/local/{route}", **fields)
        return self.api.handle_request(request)

    def _check_file(self, response: APIResponse, filename: str, text: str) -> None:
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.body, text.encode("utf-8"))
        self.assertEqual(response.content_type, "application/xml")
        self.assertEqual(
            response.headers["Content-Disposition"],
            f'attachment; filename="{filename}"',
        )

    def test_missing_payloads(self) -> None:
        """Empty uploads and absent fields are rejected at the local boundary."""
        for route, missing in (
            ("generate/from-params", "links"),
            ("convert/simscape-to-urdf", "model content or file"),
            ("convert/mjcf-to-urdf", "MJCF content"),
            ("convert/urdf-to-mjcf", "URDF content"),
            ("validate", "URDF content"),
            ("parse", "URDF content"),
            ("editor/diff", "content_a or content_b"),
        ):
            with self.subTest(route=route):
                result = self._post(route, files={"file": b""})
                self.assertEqual(result.status_code, 400)
                assert isinstance(result.body, dict)
                self.assertIn(missing, result.body["error"])

    def test_empty_graph_is_rejected_by_the_real_builder(self) -> None:
        """A links list is required to contain a root."""
        result = self._post("generate/from-params", body={"links": []})
        self.assertEqual(result.status_code, 400)
        assert isinstance(result.body, dict)
        self.assertIn("root", result.body["error"].lower())

    def test_manual_graph_build_and_download_agree(self) -> None:
        """The same small model must serialize to identical bytes in either form."""
        graph = {"name": "kit", "links": [BASE, TIP], "joints": [JOINT]}
        result = self._post("generate/from-params", body=graph)
        self.assertEqual(result.status_code, 200)
        assert isinstance(result.body, dict)
        self.assertEqual(result.body["robot_name"], "kit")
        self.assertEqual((result.body["links"], result.body["joints"]), (2, 1))
        xml = result.body["urdf"]
        self.assertIn('<joint name="mount" type="fixed">', xml)
        self.assertIn('<child link="tip"', xml)
        download = self._post(
            "generate/from-params", body=graph, query_params={"download": "true"}
        )
        self._check_file(download, "kit.urdf", xml)

    def test_parametric_build_forwards_proportions(self) -> None:
        """Translate the public keys into the builder's units."""
        body = {
            "name": "kit",
            "height": 1.0,
            "mass": 2.0,
            "proportions": {"scale": 1.0},
        }
        with patch.object(
            parametric_builder, "ParametricBuilder", autospec=True
        ) as factory:
            builder = factory.return_value
            builder.build.return_value = BuildResult(success=True, urdf_xml=URDF)
            result = self._post(
                "generate/humanoid", body=body, query_params={"download": "true"}
            )
            factory.assert_called_once_with(robot_name="kit")
            builder.set_parameters.assert_called_once_with(
                height_m=1.0, mass_kg=2.0, scale=1.0
            )
            builder.add_humanoid_segments.assert_called_once_with()
        self._check_file(result, "kit.urdf", URDF)

    def test_failed_build_never_becomes_a_download(self) -> None:
        """Use a stable fallback when a service supplies no diagnostic."""
        with patch.object(
            parametric_builder, "ParametricBuilder", autospec=True
        ) as factory:
            builder = factory.return_value
            for detail in ("incomplete model", None):
                with self.subTest(detail=detail):
                    builder.build.return_value = BuildResult(
                        False, error_message=detail
                    )
                    result = self._post(
                        "generate/humanoid", query_params={"download": "true"}
                    )
                    self.assertEqual(result.status_code, 400)
                    self.assertEqual(result.body, {"error": detail or "Build failed"})
                    self.assertNotIn("Content-Disposition", result.headers)

    def test_simscape_detects_uploaded_xml_and_preserves_warnings(self) -> None:
        """A leading space must not turn uploaded XML into an MDL request."""
        source = "  <Model/>"
        converted = simscape.ConversionResult(
            success=True,
            robot_name="kit",
            urdf_string=URDF,
            links=[Link.from_dict(BASE)],
            warnings=["no joints"],
        )
        with patch.object(
            simscape, "SimscapeToURDFConverter", autospec=True
        ) as factory:
            service = factory.return_value
            service.convert_string.return_value = converted
            result = self._post(
                "convert/simscape-to-urdf",
                files={"file": source.encode()},
                body={"robot_name": "kit"},
            )
            factory.assert_called_once_with(simscape.ConversionConfig(robot_name="kit"))
            service.convert_string.assert_called_once_with(source, "xml")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(
            result.body,
            {
                "success": True,
                "robot_name": "kit",
                "links": 1,
                "joints": 0,
                "warnings": ["no joints"],
                "urdf": URDF,
            },
        )

    def test_simscape_collects_all_service_errors(self) -> None:
        """Two ordinary validation errors should arrive in order."""
        failed = simscape.ConversionResult(False, errors=["no parts", "no joints"])
        with patch.object(
            simscape, "SimscapeToURDFConverter", autospec=True
        ) as factory:
            convert = factory.return_value.convert_string
            convert.return_value = failed
            result = self._post(
                "convert/simscape-to-urdf", body={"content": "Model {}"}
            )
            convert.assert_called_once_with("Model {}", "mdl")
        self.assertEqual(result.status_code, 422)
        self.assertEqual(result.body, {"error": "no parts; no joints"})

    def test_mjcf_body_precedence_and_upload_fallback(self) -> None:
        """Prefer a supplied body, otherwise decode the uploaded UTF-8 text."""
        model = ParsedModel(name="kit")
        with (
            patch.object(URDFParser, "parse_string", return_value=model) as parse,
            patch.object(mjcf_converter, "MJCFConverter", autospec=True) as factory,
        ):
            service = factory.return_value
            service.mjcf_string_to_urdf.return_value = URDF
            service.urdf_to_mjcf.return_value = MJCF
            result = self._post(
                "convert/mjcf-to-urdf",
                body={"content": MJCF},
                files={"file": b"<other/>"},
            )
            service.mjcf_string_to_urdf.assert_called_once_with(MJCF)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.body, {"urdf": URDF})
            upload = URDF.replace("kit", "café")
            download = self._post(
                "convert/urdf-to-mjcf",
                files={"file": upload.encode()},
                body={"robot_name": "kit"},
                query_params={"download": "true"},
            )
            parse.assert_called_once_with(upload)
            service.urdf_to_mjcf.assert_called_once_with(model)
        self._check_file(download, "kit.xml", MJCF)

    def test_conversion_errors_are_unprocessable(self) -> None:
        """A rejected input is distinct from a missing input."""
        with patch.object(mjcf_converter, "MJCFConverter", autospec=True) as factory:
            service = factory.return_value
            service.mjcf_string_to_urdf.side_effect = ValueError("missing body")
            service.urdf_to_mjcf.side_effect = ValueError("missing link")
            for route, source, detail in (
                ("mjcf-to-urdf", MJCF, "missing body"),
                ("urdf-to-mjcf", URDF, "missing link"),
            ):
                with self.subTest(route=route):
                    result = self._post(f"convert/{route}", body={"content": source})
                    self.assertEqual(result.status_code, 422)
                    self.assertEqual(
                        result.body, {"error": f"Conversion failed: {detail}"}
                    )

    def test_validation_reports_locations_and_separate_counts(self) -> None:
        """Warnings alone do not make a document invalid."""
        warning = ValidationMessage(ValidationSeverity.WARNING, 1, 3, "unused", "link")
        error = ValidationMessage(ValidationSeverity.ERROR, 2, 7, "unnamed", "joint")
        with patch.object(text_editor, "URDFTextEditor", autospec=True) as factory:
            service = factory.return_value
            service.validate.side_effect = [[warning], [warning, error]]
            warning_only = self._post("validate", files={"file": URDF.encode()})
            result = self._post("validate", body={"content": URDF})
            service.load_string.assert_called_with(URDF)
        self.assertEqual(warning_only.status_code, 200)
        assert isinstance(warning_only.body, dict)
        self.assertTrue(warning_only.body["valid"])
        self.assertEqual(result.status_code, 200)
        assert isinstance(result.body, dict)
        self.assertFalse(result.body["valid"])
        self.assertEqual(result.body["error_count"], 1)
        self.assertEqual(result.body["warning_count"], 1)
        self.assertEqual(
            result.body["messages"][1],
            {
                "severity": "error",
                "line": 2,
                "column": 7,
                "message": "unnamed",
                "element": "joint",
            },
        )

    def test_parse_serializes_the_root_and_nested_records(self) -> None:
        """An out-of-order link list still yields the graph root."""
        model = ParsedModel(
            name="kit",
            links=[Link.from_dict(TIP), Link.from_dict(BASE)],
            joints=[Joint.from_dict(JOINT)],
            materials={"blue": Material(name="blue", color=(0, 0, 1, 1))},
            warnings=["sample"],
        )
        with patch.object(URDFParser, "parse_string", return_value=model) as parse:
            result = self._post("parse", files={"file": URDF.encode()})
            parse.assert_called_once_with(URDF)
        self.assertEqual(result.status_code, 200)
        assert isinstance(result.body, dict)
        self.assertEqual(result.body["name"], "kit")
        self.assertEqual(result.body["root_link"], "base")
        names = [part["name"] for part in result.body["links"]]
        self.assertEqual(names, ["tip", "base"])
        self.assertEqual(result.body["joints"][0]["child"], "tip")
        self.assertEqual(result.body["materials"]["blue"]["color"], [0, 0, 1, 1])
        self.assertEqual(result.body["warnings"], ["sample"])

    def test_missing_local_path_is_rejected_without_reading(self) -> None:
        """A path-like string is rejected and no file content is read.

        The path lookup and the echoed path are deliberately not asserted: the
        API should not treat client content as a server-side filename.
        """
        with (
            patch.object(Path, "exists", autospec=True, return_value=False),
            patch.object(Path, "read_text", autospec=True) as read,
        ):
            result = self._post("parse", body={"content": "absent.urdf"})
        read.assert_not_called()
        self.assertEqual(result.status_code, 422)
        assert isinstance(result.body, dict)
        self.assertTrue(result.body["error"].startswith("Parse failed: "))

    def test_diff_counts_are_returned_with_the_text(self) -> None:
        """Keep the comparison in memory and check a single line replacement."""
        result = self._post(
            "editor/diff",
            body={"content_a": URDF, "content_b": URDF.replace("kit", "part")},
        )
        self.assertEqual(result.status_code, 200)
        assert isinstance(result.body, dict)
        self.assertTrue(result.body["has_changes"])
        self.assertEqual(result.body["additions"], 1)
        self.assertEqual(result.body["deletions"], 1)
        self.assertEqual(result.body["hunks"], 1)
        self.assertIn("-" + URDF, result.body["unified_diff"])


class TestRequestSupport(TestCase):
    """Check guards that run before parser services or dispatch."""

    def test_absent_request_and_empty_mesh(self) -> None:
        """Helpers must raise a meaningful error for absent input."""
        with self.assertRaisesRegex(ValueError, "request must be provided"):
            rest_api_support.ensure_request(None)
        with self.assertRaisesRegex(ValueError, "Mesh file is empty"):
            rest_api_support.validate_mesh_upload(payload=b"", filename="empty.stl")

    def test_custom_body_and_file_keys(self) -> None:
        """An empty body value permits fallback to a named upload."""
        request = APIRequest(
            HTTPMethod.POST, "/local/parse", body={"xml": ""}, files={"doc": b"<kit/>"}
        )
        self.assertEqual(
            rest_api_support.request_content(request, body_key="xml", file_key="doc"),
            "<kit/>",
        )

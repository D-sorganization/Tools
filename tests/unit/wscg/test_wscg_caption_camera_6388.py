"""Tests for WSCG caption provenance, camera presets, and offline gate (#6388)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts.wscg.verify_wscg_caption_and_camera_presets import (
    CANONICAL_CAMERA_PRESETS,
    REQUIRED_PRESET_NAMES,
    CameraPreset,
    WscgVerificationError,
    main,
    verify_all_camera_presets,
    verify_camera_preset,
    verify_caption_provenance,
    verify_no_network_or_cdn,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "wscg_explorer" / "a1_141_reference.v1.json"
)
WSCG_WEB_DIR = REPO_ROOT / "src" / "web" / "wscg_explorer"


def test_canonical_camera_presets_are_orthonormal_z_up_right_handed() -> None:
    """All three presets must be orthonormal z-up right-handed with det=+1."""
    assert set(CANONICAL_CAMERA_PRESETS) == set(REQUIRED_PRESET_NAMES)
    bases = verify_all_camera_presets(CANONICAL_CAMERA_PRESETS.values())
    for name, basis in bases.items():
        r, u, b = basis
        # Unit length
        for vec in (r, u, b):
            assert math.sqrt(sum(c * c for c in vec)) == pytest.approx(
                1.0, abs=1e-12
            ), name
        # Pairwise orthogonal
        assert sum(x * y for x, y in zip(r, u, strict=True)) == pytest.approx(
            0.0, abs=1e-12
        )
        assert sum(x * y for x, y in zip(r, b, strict=True)) == pytest.approx(
            0.0, abs=1e-12
        )
        assert sum(x * y for x, y in zip(u, b, strict=True)) == pytest.approx(
            0.0, abs=1e-12
        )
        # Right-handed determinant = +1
        det = (
            r[0] * (u[1] * b[2] - u[2] * b[1])
            - r[1] * (u[0] * b[2] - u[2] * b[0])
            + r[2] * (u[0] * b[1] - u[1] * b[0])
        )
        assert det == pytest.approx(1.0, abs=1e-12), name


def test_camera_preset_rejects_collinear_up_zero_forward_and_missing_preset() -> None:
    """Degenerate or missing camera presets must fail closed."""
    with pytest.raises(WscgVerificationError, match="collinear|zero"):
        verify_camera_preset(
            CameraPreset("face-on", (0.0, 0.0, 5.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        )
    with pytest.raises(WscgVerificationError, match="zero"):
        verify_camera_preset(
            CameraPreset("face-on", (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        )
    with pytest.raises(WscgVerificationError, match="missing"):
        verify_all_camera_presets([CANONICAL_CAMERA_PRESETS["face-on"]])


def test_caption_provenance_passes_on_a1_fixture_and_fails_when_missing(
    tmp_path: Path,
) -> None:
    """Caption provenance validates A1 fixture and rejects missing fields."""
    info = verify_caption_provenance(FIXTURE_PATH)
    assert info["frame_count"] == 141
    assert len(str(info["payload_sha256"])) == 64

    bad = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    bad["fixture"]["approved_caption"] = "   "
    bad_path = tmp_path / "bad_fixture.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(WscgVerificationError, match="approved_caption"):
        verify_caption_provenance(bad_path)


def test_no_network_or_cdn_passes_on_wscg_web_and_rejects_cdn(tmp_path: Path) -> None:
    """Offline check passes on wscg_explorer and refuses network/CDN."""
    web_files = sorted(p for p in WSCG_WEB_DIR.rglob("*") if p.is_file())
    assert web_files
    verify_no_network_or_cdn(web_files)

    cdn_file = tmp_path / "bad.html"
    cdn_file.write_text(
        '<script src="https://cdn.example.com/lib.js"></script>', encoding="utf-8"
    )
    with pytest.raises(WscgVerificationError, match="network|CDN"):
        verify_no_network_or_cdn([cdn_file])


def test_cli_main_passes_on_repo_and_fails_closed_on_missing_fixture(
    tmp_path: Path,
) -> None:
    assert main(["--repo-root", str(REPO_ROOT)]) == 0
    assert main(["--repo-root", str(tmp_path)]) == 1


@pytest.mark.parametrize(
    "content",
    [
        '<script src="//unpkg.com/three@0.160.0/build/three.module.js"></script>',
        'import * as THREE from "//esm.sh/three";',
        'const u = "HTTPS://example.com/x.js";',
        "const s = new WebSocket(url);",
        "navigator.sendBeacon(endpoint, data);",
        "const es = new EventSource(streamUrl);",
        'const mod = await import("./remote-" + name);',
        '<link rel="stylesheet" href="//fonts.example.org/a.css">',
        ".hero { background: url(//img.example.net/bg.png); }",
        'importScripts("//unpkg.com/three/build/three.js");',
        'new Worker("//esm.sh/worker.js");',
        '<img srcset="//img.example.net/a.png 1x">',
        '<video poster="//img.example.net/p.png">',
        '<form action="//collect.example.com/">',
    ],
    ids=[
        "proto-relative-unpkg-script",
        "proto-relative-esm-import",
        "upper-case-https",
        "websocket",
        "send-beacon",
        "event-source",
        "dynamic-import",
        "proto-relative-link-href",
        "proto-relative-css-url",
        "proto-relative-import-scripts",
        "proto-relative-worker",
        "proto-relative-img-srcset",
        "proto-relative-video-poster",
        "proto-relative-form-action",
    ],
)
def test_no_network_or_cdn_rejects_review_bypasses(
    tmp_path: Path, content: str
) -> None:
    """Every network/CDN form the #6388 review found accepted must now fail closed."""
    target = tmp_path / "bad.tsx"
    target.write_text(content, encoding="utf-8")
    with pytest.raises(WscgVerificationError, match="network|CDN"):
        verify_no_network_or_cdn([target])


def test_no_network_or_cdn_keeps_local_relative_references(tmp_path: Path) -> None:
    """Local relative imports, comments with // and same-origin paths stay allowed."""
    target = tmp_path / "ok.tsx"
    target.write_text(
        'import { solve } from "./kkt";\n'
        'import data from "../fixtures/a1.json";\n'
        "// single-line comment, not a host\n"
        "const ratio = a / b; // inline comment\n"
        '<img src="./img/local.png" />\n',
        encoding="utf-8",
    )
    verify_no_network_or_cdn([target])


def test_payload_sha256_rejects_trailing_newline(tmp_path: Path) -> None:
    """A 64-hex digest followed by a newline is not a valid payload_sha256."""
    bad = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    manifest = bad["manifest"] if isinstance(bad.get("manifest"), dict) else bad
    manifest["payload_sha256"] = "a" * 64 + "\n"
    bad_path = tmp_path / "newline_sha.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(WscgVerificationError, match="payload_sha256"):
        verify_caption_provenance(bad_path)


@pytest.mark.parametrize(
    "preset",
    [
        CameraPreset("face-on", (0.0, -3.5, 1.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),
        CameraPreset("face-on", (0.0, -3.5, 1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        CameraPreset(
            "down-the-line", (-3.5, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)
        ),
        CameraPreset(
            "down-the-line", (-3.5, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)
        ),
    ],
    ids=[
        "face-on-upside-down",
        "face-on-rolled-90",
        "dtl-upside-down",
        "dtl-rolled-90",
    ],
)
def test_side_presets_must_be_z_up(preset: CameraPreset) -> None:
    """Face-on and down-the-line cameras must keep world +Z as screen up."""
    with pytest.raises(WscgVerificationError, match="Z-up"):
        verify_camera_preset(preset)


def test_overhead_preset_must_look_along_negative_z() -> None:
    """The overhead camera must look down the world -Z axis."""
    looking_up = CameraPreset(
        "overhead", (0.0, 0.0, 0.5), (0.0, 0.0, 4.5), (0.0, 1.0, 0.0)
    )
    with pytest.raises(WscgVerificationError, match="-Z"):
        verify_camera_preset(looking_up)
    looking_sideways = CameraPreset(
        "overhead", (0.0, -3.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)
    )
    with pytest.raises(WscgVerificationError, match="-Z"):
        verify_camera_preset(looking_sideways)

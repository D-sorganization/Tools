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

"""Failing-first (RED) pytest suite for Tools#6388:
Archived 141-frame payload & provenance header validator.
"""

from __future__ import annotations

import ast
import copy
import re
from pathlib import Path

import pytest

from wscg_explorer.archived_frame_payload import (
    ARCHIVE_FRAME_COUNT,
    SUPPORTED_SCHEMA_VERSION,
    ArchivedFramePayloadError,
    validate_archived_frame_payload,
)

MODULE_PATH = Path("src/wscg_explorer/archived_frame_payload.py")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _make_valid_payload(frame_index: int = 70) -> dict:
    return {
        "frame_index": frame_index,
        "joint_angles_rad": {
            "hip_yaw": 0.125,
            "thorax_pitch": -0.25,
            "club_hinge": 1.0,
        },
        "pose_xyz_m": [0.1, -0.2, 0.95],
        "provenance": {
            "schema_version": SUPPORTED_SCHEMA_VERSION,
            "source_tag": "wscg-a1-v1.0.0",
            "dt_s": 0.01,
        },
    }


def test_valid_payload_returns_frozen_model_deterministic_digest_and_no_mutation() -> (
    None
):
    raw_a = _make_valid_payload(0)
    raw_b = _make_valid_payload(0)
    raw_b["joint_angles_rad"] = {
        "club_hinge": 1.0,
        "hip_yaw": 0.125,
        "thorax_pitch": -0.25,
    }
    snap = copy.deepcopy(raw_a)

    res_a = validate_archived_frame_payload(raw_a)
    res_b = validate_archived_frame_payload(raw_b, expected_sha256=res_a.payload_sha256)

    assert ARCHIVE_FRAME_COUNT == 141
    assert res_a.frame_index == 0
    assert HEX64_RE.match(res_a.payload_sha256)
    assert res_a.payload_sha256 == res_b.payload_sha256
    assert raw_a == snap
    with pytest.raises((AttributeError, TypeError)):
        res_a.frame_index = 1  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        res_a.provenance.dt_s = 0.02  # type: ignore[misc]


@pytest.mark.parametrize("bad_index", [-1, 141, True, False, 0.0, "0", None])
def test_rejects_invalid_or_bool_frame_index(bad_index: object) -> None:
    payload = _make_valid_payload()
    payload["frame_index"] = bad_index
    with pytest.raises(ArchivedFramePayloadError, match="INVALID_FRAME_INDEX"):
        validate_archived_frame_payload(payload)


@pytest.mark.parametrize(
    "bad_val", [True, False, float("nan"), float("inf"), float("-inf"), -0.0, "1.0"]
)
def test_rejects_bool_nan_inf_and_neg_zero_in_vectors(bad_val: object) -> None:
    p_joint = _make_valid_payload()
    p_joint["joint_angles_rad"]["hip_yaw"] = bad_val
    with pytest.raises(ArchivedFramePayloadError, match="INVALID_SCALAR"):
        validate_archived_frame_payload(p_joint)

    p_pose = _make_valid_payload()
    p_pose["pose_xyz_m"][2] = bad_val
    with pytest.raises(ArchivedFramePayloadError, match="INVALID_SCALAR"):
        validate_archived_frame_payload(p_pose)


def test_rejects_malformed_vectors_and_provenance_headers() -> None:
    bad_pose = _make_valid_payload()
    bad_pose["pose_xyz_m"] = [0.0, 1.0]
    with pytest.raises(ArchivedFramePayloadError, match="INVALID_VECTOR"):
        validate_archived_frame_payload(bad_pose)

    for key, bad_val in (
        ("schema_version", "wscg-frame-payload/v99"),
        ("source_tag", "main"),
        ("source_tag", "HEAD"),
        ("dt_s", True),
        ("dt_s", 0.0),
        ("dt_s", float("inf")),
    ):
        p = _make_valid_payload()
        p["provenance"][key] = bad_val
        with pytest.raises(ArchivedFramePayloadError, match="INVALID_PROVENANCE"):
            validate_archived_frame_payload(p)


def test_rejects_digest_mismatch_and_malformed_expected_sha256() -> None:
    payload = _make_valid_payload(140)
    with pytest.raises(ArchivedFramePayloadError, match="PAYLOAD_DIGEST_MISMATCH"):
        validate_archived_frame_payload(payload, expected_sha256="0" * 64)
    with pytest.raises(ArchivedFramePayloadError, match="PAYLOAD_DIGEST_MISMATCH"):
        validate_archived_frame_payload(payload, expected_sha256="not-a-hex-digest")


def test_ast_has_zero_bare_assert_and_zero_print() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "Bare assert forbidden under python -O"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden in library module"

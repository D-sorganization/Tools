"""Fail-closed input types and recomputed verdicts for screw analysis (#6391).

Slice 2934: the Python reference must reject bool / complex / string /
huge-int inputs instead of coercing them, must refuse a finite screw whose
derived quantities overflow float64 (the TS kernel already fails closed
there), and must offer a verifier that recomputes a claimed
:class:`ScrewMotion` from the raw twist so a forged record cannot pass.
"""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rate_of_closure
from rate_of_closure._contracts import PostconditionError, PreconditionError
from rate_of_closure.simulation.screw_analysis import (
    MotionKind,
    ScrewMotion,
    analyze_joint_motion,
    analyze_twist,
    build_screw_glyph,
    project_motion,
)
from rate_of_closure.simulation.screw_verification import verify_screw_motion

pytestmark = pytest.mark.unit

_REF = np.array([0.1, -0.2, 0.3])
_TWIST = np.array([0.3, -0.4, 0.5, 1.0, 2.0, -1.0])


@pytest.mark.parametrize(
    "twist",
    [
        [True, 0.0, 0.0, 1.0, 0.0, 0.0],
        np.array([0.0, 0.0, 1.0 + 1.0j, 0.0, 0.0, 0.0]),
        ["0.0", "0.0", "2.0", "1.0", "0.0", "0.0"],
        [10**400, 0, 0, 0, 0, 0],
        "123456",
        None,
    ],
    ids=["bool", "complex", "numeric-strings", "huge-int", "bare-string", "none"],
)
def test_analyze_twist_rejects_wrong_types(twist: object) -> None:
    with pytest.raises(PreconditionError):
        analyze_twist(twist, _REF)


@pytest.mark.parametrize(
    "reference",
    [
        [False, 0.0, 0.0],
        np.array([0.0, 1.0j, 0.0]),
        [10**400, 0, 0],
    ],
    ids=["bool", "complex", "huge-int"],
)
def test_analyze_twist_rejects_wrong_type_reference(reference: object) -> None:
    with pytest.raises(PreconditionError):
        analyze_twist(_TWIST, reference)


def test_overflow_twist_fails_closed_instead_of_nan_scalars() -> None:
    twist = np.array([1e200, 0.0, 0.0, 1e200, 0.0, 0.0])
    with pytest.raises(PostconditionError):
        analyze_twist(twist, _REF)


def test_glyph_and_projection_reject_forged_nonfinite_motion() -> None:
    motion = analyze_twist(_TWIST, _REF)
    forged = dataclasses.replace(motion, axis_point_m=np.array([math.nan, 0.0, 0.0]))
    with pytest.raises(PreconditionError):
        build_screw_glyph(forged, 1.0)
    with pytest.raises(PreconditionError):
        build_screw_glyph("not-a-motion", 1.0)
    forged_velocity = dataclasses.replace(
        motion, reference_velocity_m_s=np.array([math.inf, 0.0, 0.0])
    )
    with pytest.raises(PreconditionError):
        project_motion(forged_velocity)


@pytest.mark.parametrize("extent", [True, "1.0", None, 10**400])
def test_glyph_rejects_wrong_type_scene_extent(extent: object) -> None:
    motion = analyze_twist(_TWIST, _REF)
    with pytest.raises(PreconditionError):
        build_screw_glyph(motion, extent)


def test_project_motion_rejects_non_string_direction_name() -> None:
    motion = analyze_twist(_TWIST, _REF)
    with pytest.raises(PreconditionError):
        project_motion(motion, {1: np.array([1.0, 0.0, 0.0])})


def _planar_arm() -> tuple[np.ndarray, np.ndarray]:
    times = np.linspace(0.0, 0.4, 5)
    angle = 0.5 * times
    shoulder = np.zeros((5, 3))
    elbow = np.stack([np.cos(angle), np.sin(angle), np.zeros(5)], axis=1)
    wrist = elbow + np.stack(
        [np.cos(2 * angle), np.sin(2 * angle), np.zeros(5)], axis=1
    )
    return times, np.stack([shoulder, elbow, wrist], axis=1)


@pytest.mark.parametrize(
    "joint_ids",
    ["ab", ("shoulder", "  "), ("shoulder", 2), ("shoulder", "")],
    ids=["bare-string", "blank", "non-string", "empty"],
)
def test_joint_motion_rejects_bad_joint_ids(joint_ids: object) -> None:
    times, points = _planar_arm()
    with pytest.raises(PreconditionError):
        analyze_joint_motion(times, points, joint_ids)


def test_joint_motion_rejects_bool_times() -> None:
    times, points = _planar_arm()
    bool_times = np.array([True, True, True, True, True])
    with pytest.raises(PreconditionError):
        analyze_joint_motion(bool_times, points, ("shoulder", "elbow"))


@pytest.mark.parametrize(
    "twist",
    [
        _TWIST,
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        np.zeros(6),
    ],
    ids=["finite", "translation", "stationary"],
)
def test_verifier_accepts_genuine_records(twist: np.ndarray) -> None:
    motion = analyze_twist(twist, _REF)
    verified = verify_screw_motion(twist, _REF, motion)
    assert verified is not motion
    assert verified.kind is motion.kind
    assert np.allclose(verified.axis_direction, motion.axis_direction)
    assert np.allclose(verified.reference_velocity_m_s, motion.reference_velocity_m_s)
    assert verified.angular_rate_rad_s == pytest.approx(motion.angular_rate_rad_s)
    if motion.pitch_m_rad is None:
        assert verified.pitch_m_rad is None
    else:
        assert verified.pitch_m_rad == pytest.approx(motion.pitch_m_rad)


def test_verifier_rejects_forged_record() -> None:
    motion = analyze_twist(_TWIST, _REF)
    assert motion.pitch_m_rad is not None
    forged = dataclasses.replace(motion, pitch_m_rad=motion.pitch_m_rad + 1.0)
    with pytest.raises(PreconditionError):
        verify_screw_motion(_TWIST, _REF, forged)


def test_verifier_rejects_forged_kind_and_nan_field() -> None:
    motion = analyze_twist(_TWIST, _REF)
    with pytest.raises(PreconditionError):
        verify_screw_motion(
            _TWIST, _REF, dataclasses.replace(motion, kind=MotionKind.TRANSLATION)
        )
    with pytest.raises(PreconditionError):
        verify_screw_motion(
            _TWIST,
            _REF,
            dataclasses.replace(motion, angular_rate_rad_s=math.nan),
        )
    with pytest.raises(PreconditionError):
        verify_screw_motion(_TWIST, _REF, "not-a-record")


def test_verifier_uses_relative_tolerance() -> None:
    scaled = _TWIST * 1e6
    motion = analyze_twist(scaled, _REF)
    assert motion.pitch_m_rad is not None
    near = dataclasses.replace(motion, pitch_m_rad=motion.pitch_m_rad * (1.0 + 1e-12))
    verify_screw_motion(scaled, _REF, near)
    far = dataclasses.replace(motion, pitch_m_rad=motion.pitch_m_rad * (1.0 + 1e-6))
    with pytest.raises(PreconditionError):
        verify_screw_motion(scaled, _REF, far)


def test_verifier_rejects_bool_tolerance() -> None:
    motion = analyze_twist(_TWIST, _REF)
    with pytest.raises(PreconditionError):
        verify_screw_motion(_TWIST, _REF, motion, rel_tol=True)


def test_screw_motion_type_is_exported() -> None:
    assert isinstance(analyze_twist(_TWIST, _REF), ScrewMotion)


def test_analyze_joint_motion_overflow_fails_closed() -> None:
    times = np.array([0.0, 0.1, 0.2])
    points = np.array(
        [
            [[0.0, 0.0, 0.0], [1e200, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1e200, 1e199, 0.0]],
            [[0.0, 0.0, 0.0], [1e200, 2e199, 0.0]],
        ]
    )
    with pytest.raises(PostconditionError):
        analyze_joint_motion(times, points, ("shoulder",))


def test_glyph_and_projection_reject_forged_kind() -> None:
    forged = dataclasses.replace(analyze_twist(_TWIST, _REF), kind="FINITE")
    with pytest.raises(PreconditionError):
        build_screw_glyph(forged, 1.0)
    with pytest.raises(PreconditionError):
        project_motion(forged)


def test_verifier_rejects_forged_zero_scalar_at_unit_rel_tol() -> None:
    twist = np.zeros(6)
    motion = analyze_twist(twist, _REF)
    forged = dataclasses.replace(motion, angular_rate_rad_s=1e300)
    with pytest.raises(PreconditionError):
        verify_screw_motion(twist, _REF, forged, rel_tol=1.0, abs_tol=0.0)


@pytest.mark.parametrize(
    "twist",
    [bytearray(b"123456"), memoryview(b"123456")],
    ids=["bytearray", "memoryview"],
)
def test_analyze_twist_rejects_byte_buffers(twist: object) -> None:
    with pytest.raises(PreconditionError):
        analyze_twist(twist, _REF)


def test_analyze_twist_rejects_cyclic_list_without_hanging() -> None:
    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(PreconditionError):
        analyze_twist(cyclic, _REF)


def test_contracts_hold_under_python_dash_o_and_verifier_matches_fields() -> None:
    src_root = str(Path(rate_of_closure.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": src_root}
    code = (
        "import numpy as np\n"
        "from rate_of_closure._contracts import PreconditionError\n"
        "from rate_of_closure.simulation.screw_analysis import analyze_twist\n"
        "try:\n"
        "    analyze_twist([True, 0, 0, 1, 0, 0], np.zeros(3))\n"
        "except PreconditionError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", code], check=False, env=env, capture_output=True
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    motion = analyze_twist(_TWIST, _REF)
    verified = verify_screw_motion(_TWIST, _REF, motion)
    assert verified is not motion
    assert np.allclose(verified.axis_direction, motion.axis_direction)
    assert motion.pitch_m_rad is not None
    assert verified.pitch_m_rad == pytest.approx(motion.pitch_m_rad)

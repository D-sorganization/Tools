"""Closed-form check of the fixed-screw point path (#6393).

``analyze_body_point_path`` names a curve, and a name is not arithmetic. This
module computes, in closed form, the path a *fixed screw* gives a material point
and requires the kernel to land on it. A fixed screw is one twist held constant
in one specified spatial frame, and with pitch ``h``, unit axis direction ``a``
and swept angle ``theta`` the point sits at

    p(theta) = q + Rot(a, theta) (p0 - q) + h * theta * a

where ``q`` is a point on the screw axis and ``p0`` the position at ``theta = 0``.
Two consequences are asserted below because they are what the documentation
claims: the perpendicular distance to the axis is invariant, and the axial rise
is exactly linear in the swept angle. Neither is a rolling-axis trochoid, and the
assertions are written so a trochoid could not satisfy them.

Nothing here is measured: the screw is prescribed, so this is arithmetic against
a closed form, not agreement with an observed trajectory.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from itertools import combinations

import pytest

from rate_of_closure import screw_axis_kernel_ref as kernel
from rate_of_closure.screw_axis_kernel_ref import (
    ComTwistResult,
    analyze_body_point_path,
    analyze_com_twist_checked,
    fixed_screw_point_path,
)

# Rodrigues rotation of the initial radius vector and the kernel's trig form are
# two different expressions of one helix: one sin/cos pair, one cross product and
# a 3x3 product per component cost a few ulp, so 1e-12 m on metre-scale radii
# keeps four decades of margin while still failing a wrong rotation sense or a
# radius that drifts with the angle.
CLOSED_FORM_ATOL_M = 1e-12

# Angles are swept from one reference radius, and an eighth of a turn plus one and
# two full turns are included so no sample can agree by landing on a symmetry of
# the wrong construction.
SWEEP_ANGLES_RAD = (0.0, math.pi / 8.0, math.pi / 3.0, 2.0 * math.pi, 4.0 * math.pi)

TRACER_RADIUS_M = 0.15


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _cross(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _rotate(
    axis: tuple[float, ...], angle: float, vector: tuple[float, ...]
) -> tuple[float, float, float]:
    """Rotate ``vector`` about the unit ``axis`` by ``angle`` (Rodrigues)."""
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    axial = _dot(axis, vector) * (1.0 - cos_a)
    cross = _cross(axis, vector)
    return (
        vector[0] * cos_a + cross[0] * sin_a + axis[0] * axial,
        vector[1] * cos_a + cross[1] * sin_a + axis[1] * axial,
        vector[2] * cos_a + cross[2] * sin_a + axis[2] * axial,
    )


def _norm_tuple(a: tuple[float, ...]) -> float:
    return math.hypot(*a)


def _expected_position(
    twist: ComTwistResult, angle_rad: float, start: tuple[float, ...]
) -> tuple[float, float, float]:
    """Closed form of the fixed-screw path, from the twist and the start point."""
    axis = twist.axis_hat
    origin = twist.offset_from_com_m
    pitch = twist.pitch_m_per_rad
    if pitch is None:
        raise TypeError("the closed form needs a screw twist")
    radial = tuple(start[k] - origin[k] for k in range(3))
    rotated = _rotate(axis, angle_rad, radial)
    return tuple(origin[k] + rotated[k] + pitch * angle_rad * axis[k] for k in range(3))


def _perpendicular_radius(
    position: tuple[float, ...], axis: tuple[float, ...], origin: tuple[float, ...]
) -> float:
    """Distance from ``position`` to the axis line through ``origin``."""
    radial = tuple(position[k] - origin[k] for k in range(3))
    axial = _dot(radial, axis)
    return math.hypot(*(radial[k] - axial * axis[k] for k in range(3)))


def _screws() -> tuple[tuple[str, ComTwistResult], ...]:
    """A fixed-axis screw, an offset screw, and a zero-pitch offset screw."""
    return (
        ("fixed-axis", analyze_com_twist_checked((0.0, 0.0, 2.0), (0.0, 0.0, 1.0))),
        ("offset", analyze_com_twist_checked((0.0, 0.0, 2.0), (0.4, 0.0, 1.0))),
        ("zero-pitch", analyze_com_twist_checked((0.0, 0.0, 2.0), (0.4, 0.0, 0.0))),
    )


@pytest.mark.parametrize(("label", "twist"), _screws())
def test_fixed_screw_point_path_lands_on_the_closed_form(
    label: str, twist: ComTwistResult
) -> None:
    # One twist held fixed moves the point on a helix about the screw axis, and
    # the kernel's positions must be that helix -- not a trochoid, whose distance
    # to the axis and planar speed both vary through the turn.
    assert twist.kind == kernel.MOTION_SCREW
    positions = fixed_screw_point_path(twist, TRACER_RADIUS_M, SWEEP_ANGLES_RAD)
    assert len(positions) == len(SWEEP_ANGLES_RAD)
    start = positions[0]
    for angle, position in zip(SWEEP_ANGLES_RAD, positions, strict=True):
        expected = _expected_position(twist, angle, start)
        assert position == pytest.approx(expected, abs=CLOSED_FORM_ATOL_M), label
        # Invariant perpendicular radius: the point never leaves the cylinder of
        # radius r about the axis, whatever label a trochoid classifier gives.
        assert _perpendicular_radius(
            position, twist.axis_hat, twist.offset_from_com_m
        ) == pytest.approx(TRACER_RADIUS_M, abs=CLOSED_FORM_ATOL_M), label
        # The axial rise is one pitch per radian, measured from the start point,
        # which sits at angle zero and therefore at axial coordinate zero.
        rise = _dot(position, twist.axis_hat) - _dot(start, twist.axis_hat)
        assert rise == pytest.approx(
            twist.pitch_m_per_rad * angle, abs=CLOSED_FORM_ATOL_M
        ), label


@pytest.mark.parametrize(("label", "twist"), _screws())
def test_fixed_screw_chord_length_is_the_helix_closed_form(
    label: str, twist: ComTwistResult
) -> None:
    # A chord between two samples of a helix of radius r and pitch h is
    # sqrt((2 r sin(dtheta/2))**2 + (h dtheta)**2) exactly. A trochoid's samples do
    # not obey that for every pair, so this pins the shape and not the name.
    pitch = twist.pitch_m_per_rad
    if pitch is None:
        raise TypeError("the chord law needs a screw twist")
    positions = fixed_screw_point_path(twist, TRACER_RADIUS_M, SWEEP_ANGLES_RAD)
    for first, second in combinations(range(len(SWEEP_ANGLES_RAD)), 2):
        step = SWEEP_ANGLES_RAD[second] - SWEEP_ANGLES_RAD[first]
        chord = math.hypot(
            *(positions[second][k] - positions[first][k] for k in range(3))
        )
        expected = math.hypot(
            2.0 * TRACER_RADIUS_M * abs(math.sin(step / 2.0)), pitch * step
        )
        assert chord == pytest.approx(expected, abs=CLOSED_FORM_ATOL_M), label


def test_zero_pitch_screw_traces_a_circle_at_the_helix_limit() -> None:
    # A zero-pitch screw gives a circle, and the circle is the helix with no rise:
    # same perpendicular radius, same chord law with h = 0, and the path closes on
    # itself after one turn. That is the limit of the helix, so the documentation
    # may not describe it as a trochoid that degenerates into it.
    on_axis = analyze_com_twist_checked((0.0, 0.0, 2.0), (0.0, 0.0, 0.0))
    assert on_axis.pitch_m_per_rad == 0.0
    assert on_axis.offset_d_m == 0.0
    positions = fixed_screw_point_path(on_axis, TRACER_RADIUS_M, SWEEP_ANGLES_RAD)
    one_turn = fixed_screw_point_path(on_axis, TRACER_RADIUS_M, (0.0, 2.0 * math.pi))
    assert one_turn[1] == pytest.approx(positions[0], abs=CLOSED_FORM_ATOL_M)
    planes = {round(_dot(p, on_axis.axis_hat), 15) for p in positions}
    assert len(planes) == 1  # planar: one axial coordinate throughout
    chord = math.hypot(*(positions[3][k] - positions[0][k] for k in range(3)))
    assert chord == pytest.approx(
        2.0 * TRACER_RADIUS_M * abs(math.sin(math.pi)), abs=CLOSED_FORM_ATOL_M
    )
    # With the axis fixed and the pitch zero the classifier and the closed form
    # agree: the point circles the axis.
    assert analyze_body_point_path(on_axis, TRACER_RADIUS_M).curve == kernel.CURVE_HELIX
    # The offset zero-pitch screw traces the same circle about its own axis, but
    # the classifier answers with the trochoid illustration's name there. The two
    # objects are different, which is why the label is documented as an
    # illustration name and this closed form as the path.
    offset = dict(_screws())["zero-pitch"]
    assert offset.offset_d_m == pytest.approx(0.2, abs=CLOSED_FORM_ATOL_M)
    for position in fixed_screw_point_path(offset, TRACER_RADIUS_M, SWEEP_ANGLES_RAD):
        assert _perpendicular_radius(
            position, offset.axis_hat, offset.offset_from_com_m
        ) == pytest.approx(TRACER_RADIUS_M, abs=CLOSED_FORM_ATOL_M)
    assert analyze_body_point_path(offset, TRACER_RADIUS_M).curve == (
        kernel.CURVE_CURTATE
    )


def test_fixed_screw_speed_is_constant_where_a_trochoid_would_modulate() -> None:
    # The trochoid illustration moves the axis: its planar speed runs from
    # omega*|d - r| up to omega*(d + r) through a turn, so the chord over a fixed
    # angular step depends on where in the turn the step starts. A helix has one
    # speed, sqrt(r**2 + h**2) per radian, so every equal step gives one chord.
    # That is the difference between the two constructions.
    twist = dict(_screws())["offset"]
    pitch = twist.pitch_m_per_rad
    if pitch is None:
        raise TypeError("this check needs a screw twist")
    step = 0.3
    starts = (0.0, 0.7, math.pi / 2.0, 4.0, 5.5)
    expected = math.hypot(2.0 * TRACER_RADIUS_M * math.sin(step / 2.0), pitch * step)
    for start in starts:
        first, second = fixed_screw_point_path(
            twist, TRACER_RADIUS_M, (start, start + step)
        )
        chord = math.hypot(*(second[k] - first[k] for k in range(3)))
        assert chord == pytest.approx(expected, abs=CLOSED_FORM_ATOL_M)
    # The per-radian arc speed the chords approach, sqrt(r**2 + h**2); a curtate
    # trochoid of this twist would instead modulate by 2*omega*r.
    small = 1e-6
    tiny = fixed_screw_point_path(twist, TRACER_RADIUS_M, (1.3, 1.3 + small))
    arc = math.hypot(*(tiny[1][k] - tiny[0][k] for k in range(3))) / small
    assert arc == pytest.approx(math.hypot(TRACER_RADIUS_M, pitch), abs=1e-9)


def _with_axis(
    twist: ComTwistResult, axis: tuple[float, float, float]
) -> ComTwistResult:
    return replace(twist, axis_hat=axis)


def test_fixed_screw_point_path_refusals_are_typed_and_a_valid_screw_traces() -> None:
    screw = dict(_screws())["offset"]
    translated = analyze_com_twist_checked((0.0, 0.0, 1e-13), (1.0, 0.0, 0.0))
    at_rest = analyze_com_twist_checked((0.0, 0.0, 1e-13), (1e-13, 0.0, 0.0))
    refusals: tuple[tuple[Callable[[], object], str], ...] = (
        (lambda: fixed_screw_point_path(screw, -1e-3, (0.0,)), "BAD_TRACER_RADIUS"),
        (
            lambda: fixed_screw_point_path(screw, math.nan, (0.0,)),
            "NON_FINITE_SCALAR",
        ),
        (lambda: fixed_screw_point_path(screw, True, (0.0,)), "BOOL_NOT_ALLOWED"),
        (
            lambda: fixed_screw_point_path(screw, TRACER_RADIUS_M, (0.0, math.nan)),
            "NON_FINITE_SCALAR",
        ),
        (
            lambda: fixed_screw_point_path(screw, TRACER_RADIUS_M, (0.0, math.inf)),
            "NON_FINITE_SCALAR",
        ),
        (
            lambda: fixed_screw_point_path(screw, TRACER_RADIUS_M, "0.0"),
            "BAD_ANGLES",
        ),
        # A twist with no rotation sweeps no angle, so a swept-angle path cannot be
        # drawn from it; its point path is a straight line, not a helix.
        (
            lambda: fixed_screw_point_path(translated, TRACER_RADIUS_M, (0.0,)),
            "BAD_TWIST_STATE",
        ),
        (
            lambda: fixed_screw_point_path(at_rest, TRACER_RADIUS_M, (0.0,)),
            "BAD_TWIST_STATE",
        ),
        # The rise per radian is the pitch only for a unit axis direction, so a
        # non-unit axis is refused instead of silently rescaling the rise.
        (
            lambda: fixed_screw_point_path(
                _with_axis(screw, (0.0, 0.0, 2.0)), TRACER_RADIUS_M, (0.0,)
            ),
            "BAD_TWIST_STATE",
        ),
        (
            lambda: fixed_screw_point_path(
                _with_axis(screw, (0.0, 0.0, math.nan)), TRACER_RADIUS_M, (0.0,)
            ),
            "NON_FINITE_SCALAR",
        ),
    )
    for call, code in refusals:
        with pytest.raises(kernel.ScrewKernelContractError) as excinfo:
            call()
        assert excinfo.value.code == code
    # The guard must not refuse everything: an honest screw still traces.
    assert len(fixed_screw_point_path(screw, TRACER_RADIUS_M, (0.0, math.pi))) == 2


def test_the_scalar_offset_and_axis_origin_must_describe_one_axis() -> None:
    # A caller-constructed ComTwistResult reports the axis position twice: the
    # vector ``offset_from_com_m`` and the scalar ``offset_d_m`` that is supposed
    # to be its length. The producer always emits them as one quantity, so a twist
    # in which they disagree is not a state the kernel can be in. Left unchecked,
    # the closed form draws the helix about the axis named by whichever field it
    # happens to read and silently ignores the other, so the pair is refused.
    screw = dict(_screws())["offset"]
    assert screw.offset_d_m == pytest.approx(0.2, abs=CLOSED_FORM_ATOL_M)
    assert _norm_tuple(screw.offset_from_com_m) == pytest.approx(
        screw.offset_d_m, abs=CLOSED_FORM_ATOL_M
    )
    forged_cases: tuple[tuple[ComTwistResult, str], ...] = (
        # The scalar offset is the one moved: the axis really sits 0.2 m from the
        # frame origin, and a twist that claims 0.05 m cannot describe it.
        (replace(screw, offset_d_m=0.05), "offset_d_m"),
        # The vector origin is the one moved: the same claim seen from the other
        # field, an axis 0.4 m out under a twist that reports 0.2 m.
        (replace(screw, offset_from_com_m=(0.0, 0.4, 0.0)), "offset_from_com_m"),
    )
    for forged, field in forged_cases:
        with pytest.raises(kernel.ScrewKernelContractError) as path_excinfo:
            fixed_screw_point_path(forged, TRACER_RADIUS_M, (0.0, math.pi))
        assert path_excinfo.value.code == "BAD_TWIST_STATE", field
        assert field in str(path_excinfo.value), field
        with pytest.raises(kernel.ScrewKernelContractError) as class_excinfo:
            analyze_body_point_path(forged, TRACER_RADIUS_M)
        assert class_excinfo.value.code == "BAD_TWIST_STATE", field
    # An honest twist is still drawn, and still on its own axis.
    positions = fixed_screw_point_path(screw, TRACER_RADIUS_M, (0.0, math.pi))
    assert len(positions) == 2
    for position in positions:
        assert _perpendicular_radius(
            position, screw.axis_hat, screw.offset_from_com_m
        ) == pytest.approx(TRACER_RADIUS_M, abs=CLOSED_FORM_ATOL_M)


def test_a_non_unit_direction_is_refused_not_renormalised() -> None:
    # ``axis_hat`` is emitted already normalised, which is what makes the rise per
    # radian equal the pitch and the perpendicular offset equal ``offset_d_m``. A
    # caller can hand-build any direction; renormalising it would quietly move the
    # axis the point is supposed to circle, so a direction outside the round-off
    # band is refused. The classifier read neither the direction nor the origin, so
    # it used to classify a twist whose axis was nonsense as though it were sound.
    screw = dict(_screws())["offset"]
    assert _norm_tuple(screw.axis_hat) == pytest.approx(1.0, abs=CLOSED_FORM_ATOL_M)
    for axis in ((0.0, 0.0, 2.0), (1.0, 1.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.5)):
        forged = _with_axis(screw, axis)
        with pytest.raises(kernel.ScrewKernelContractError) as path_excinfo:
            fixed_screw_point_path(forged, TRACER_RADIUS_M, (0.0, math.pi))
        assert path_excinfo.value.code == "BAD_TWIST_STATE", axis
        assert "axis_hat" in str(path_excinfo.value), axis
        with pytest.raises(kernel.ScrewKernelContractError) as class_excinfo:
            analyze_body_point_path(forged, TRACER_RADIUS_M)
        assert class_excinfo.value.code == "BAD_TWIST_STATE", axis
    # The band is round-off, not a second normalisation: a direction one ulp off
    # unit length is still the direction the kernel emits.
    nearly_unit = _with_axis(screw, (0.0, 0.0, 1.0 + 1e-15))
    assert len(fixed_screw_point_path(nearly_unit, TRACER_RADIUS_M, (0.0,))) == 1
    assert analyze_body_point_path(screw, TRACER_RADIUS_M).curve == kernel.CURVE_CURTATE


def test_public_wording_states_both_constructions_and_names_the_frame() -> None:
    # The audit found the public prose calling the trochoid the path of one fixed
    # twist. A fixed screw gives the helix above; the trochoid comes from a
    # translating axis under an explicit roll relation. The dataclass and the
    # classifier docstring must both say so, and neither may imply a measurement.
    path_doc = " ".join((kernel.BodyPointPath.__doc__ or "").split())
    entry_doc = " ".join((kernel.analyze_body_point_path.__doc__ or "").split())
    for doc in (path_doc, entry_doc):
        for phrase in (
            "fixed screw",
            "helix",
            "circle",
            "rolls without slipping",
            "modelled illustration",
        ):
            assert phrase in doc, phrase
        assert "not a measurement" in doc
        assert "one measured twist" not in doc

"""Numeric seams of the screw-axis contract (#6393, follow-up to #6474).

Three claims are pinned here that the accuracy contract and the closed-form path
tests leave open.

1. The axis-origin agreement check compares a length against a tolerance, so it is
   only sound once that length is a number. Each component of
   ``offset_from_com_m`` is finite before the length is taken, and a finite
   3-vector can still have no float64 length: the squares overflow, and so does
   the scaled sum behind them. An infinite length then makes the tolerance
   infinite, and ``inf > inf`` is false, so a disagreement that cannot be measured
   reads as agreement. The length is therefore validated before it is compared.

2. ``offset_d_m`` is the length of ``offset_from_com_m``, and the contract checks
   exactly that — one scalar against one magnitude. A twist whose offset points
   along the axis instead of away from it has the right length and the wrong axis,
   and so does a twist whose unit direction has been skewed away from a correct
   offset. Neither is a state ``analyze_com_twist_checked`` can emit, because the
   producer takes the offset as a cross product with the direction. The vector
   relation is checked, not only the magnitude.

3. A tracer radius below ``eps_rel * d`` is labelled ``straight-line``. The point
   is not on the axis, it is close to it, so the label is a statement about what
   the model resolves while the measured ratio is a statement about the point. The
   measured ratio is what the path reports, and the band that produces the label is
   pinned from both sides.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest

from rate_of_closure import screw_axis_kernel_ref as kernel
from rate_of_closure.screw_axis_kernel_contract import validated_twist_state
from rate_of_closure.screw_axis_kernel_ref import (
    ComTwistResult,
    ThresholdConfig,
    analyze_body_point_path,
    analyze_com_twist_checked,
    fixed_screw_point_path,
)

# Each component is finite and its square is not: 1.4e308**2 overflows float64,
# and the length the contract wants (sqrt(2)*1.4e308) is past the largest finite
# double, so no scaling recovers it. This is the input that must fail as a typed
# non-finite magnitude rather than as a matching pair.
UNREPRESENTABLE_ORIGIN: tuple[float, float, float] = (1.4e308, 1.4e308, 0.0)

# Same failure of the squares, recoverable length: math.hypot scales past it and
# returns 1.414e200. A guard that refused every large component would refuse this
# too, so it is the control that keeps the first test honest.
OVERFLOWED_SQUARES_REPRESENTABLE_ORIGIN: tuple[float, float, float] = (
    1e200,
    1e200,
    0.0,
)

# The honest twist used by the axis-direction cases: an axis along +z and a
# perpendicular offset of 0.2 m along +y.
BASE_OMEGA: tuple[float, float, float] = (0.0, 0.0, 2.0)
BASE_V_CM: tuple[float, float, float] = (0.4, 0.0, 1.0)
BASE_OFFSET_D_M = 0.2

# Rotating the unit direction about +x tilts it onto the offset it is supposed to
# sit normal to. The direction stays unit, the offset keeps its magnitude and the
# scalar offset still equals that magnitude, so only the vector relation notices.
SKEW_ANGLE_RAD = 0.05
SKEWED_AXIS_HAT: tuple[float, float, float] = (
    0.0,
    -math.sin(SKEW_ANGLE_RAD),
    math.cos(SKEW_ANGLE_RAD),
)

# A twist whose axis is not a coordinate axis: the offset then has three
# non-trivial components, so a magnitude check cannot stand in for the vector.
GENERAL_OMEGA: tuple[float, float, float] = (1.7, -0.9, 2.3)
GENERAL_V_CM: tuple[float, float, float] = (0.4, -1.2, 0.6)

# float64 round-off is ~1e-16 relative; 1e-12 on metre-scale vectors leaves four
# decades of margin and still fails an offset that is wrong in direction.
OFFSET_VECTOR_ATOL_M = 1e-12

# Band probe for the small-radius transition: the label flips at
# ``radius == eps_rel * d``, so the probes sit one representable step on either
# side of the threshold instead of relying on an arbitrary margin.
BAND_EPS_REL = 1e-9
BAND_PROBE_FACTOR = 1.0 + 2.0**-40


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _cross(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: tuple[float, ...]) -> float:
    return math.hypot(*a)


def _unit(a: tuple[float, ...]) -> tuple[float, ...]:
    scale = _norm(a)
    return tuple(c / scale for c in a)


def _honest_twist() -> ComTwistResult:
    return analyze_com_twist_checked(BASE_OMEGA, BASE_V_CM)


def _codes(*calls: Any) -> list[str]:
    """Return the contract code each call raises, failing if any call returns."""
    codes: list[str] = []
    for call in calls:
        with pytest.raises(kernel.ScrewKernelContractError) as excinfo:
            call()
        codes.append(excinfo.value.code)
    return codes


def test_an_unrepresentable_axis_origin_length_fails_as_a_typed_magnitude() -> None:
    # The two fields agree only if their difference can be computed. Here the
    # vector length is +inf, which makes the comparison's tolerance +inf, and an
    # infinite difference is not greater than an infinite tolerance, so the check
    # silently passes and a twist with a 0.2 m claim about an unrepresentable
    # offset reaches the classifier.
    honest = _honest_twist()
    assert _norm(honest.offset_from_com_m) == pytest.approx(
        BASE_OFFSET_D_M, abs=OFFSET_VECTOR_ATOL_M
    )
    forged = replace(
        honest,
        offset_from_com_m=UNREPRESENTABLE_ORIGIN,
        offset_d_m=BASE_OFFSET_D_M,
    )
    assert all(math.isfinite(c) for c in forged.offset_from_com_m)
    assert not math.isfinite(_norm(forged.offset_from_com_m))
    assert (
        _codes(
            lambda: validated_twist_state(forged),
            lambda: analyze_body_point_path(forged, 0.1),
            lambda: fixed_screw_point_path(forged, 0.1, (0.0, math.pi)),
        )
        == ["NON_FINITE_SCALAR"] * 3
    )


def test_a_recoverable_large_origin_still_validates_and_mismatch_fails() -> None:
    # The refusal above is about a length that does not exist, not about large
    # numbers: these components overflow when squared but their length is finite,
    # so a twist that reports that length is admitted, and a twist that reports a
    # different one is still refused as a mismatch and not as a magnitude failure.
    honest = _honest_twist()
    length = _norm(OVERFLOWED_SQUARES_REPRESENTABLE_ORIGIN)
    squared_component = (
        OVERFLOWED_SQUARES_REPRESENTABLE_ORIGIN[0]
        * OVERFLOWED_SQUARES_REPRESENTABLE_ORIGIN[0]
    )
    assert math.isfinite(length) and not math.isfinite(squared_component)
    agreeing = replace(
        honest,
        offset_from_com_m=OVERFLOWED_SQUARES_REPRESENTABLE_ORIGIN,
        offset_d_m=length,
    )
    state = validated_twist_state(agreeing)
    assert state.offset_d_m == pytest.approx(length, rel=0.0, abs=1e-185)
    disagreeing = replace(agreeing, offset_d_m=BASE_OFFSET_D_M)
    assert (
        _codes(
            lambda: validated_twist_state(disagreeing),
            lambda: analyze_body_point_path(disagreeing, 0.1),
        )
        == ["BAD_TWIST_STATE"] * 2
    )


def test_a_skewed_direction_is_refused_although_every_magnitude_still_agrees() -> None:
    # The offset is the perpendicular from the centre of mass to the axis, so it
    # must be normal to the direction it is measured against. Tilting the
    # direction about +x leaves it unit, leaves the offset at 0.2 m and leaves
    # ``offset_d_m`` equal to that length, so the scalar contract cannot see the
    # skew while the axis it describes is no longer the axis of the offset.
    honest = _honest_twist()
    assert honest.axis_hat == (0.0, 0.0, 1.0)
    assert _norm(honest.offset_from_com_m) == pytest.approx(
        honest.offset_d_m, abs=OFFSET_VECTOR_ATOL_M
    )
    skewed = replace(honest, axis_hat=SKEWED_AXIS_HAT)
    assert _norm(skewed.axis_hat) == pytest.approx(1.0, abs=OFFSET_VECTOR_ATOL_M)
    assert _norm(skewed.offset_from_com_m) == pytest.approx(
        skewed.offset_d_m, abs=OFFSET_VECTOR_ATOL_M
    )
    assert abs(_dot(skewed.axis_hat, skewed.offset_from_com_m)) > OFFSET_VECTOR_ATOL_M
    assert (
        _codes(
            lambda: validated_twist_state(skewed),
            lambda: analyze_body_point_path(skewed, 0.1),
            lambda: fixed_screw_point_path(skewed, 0.1, (0.0, math.pi)),
        )
        == ["BAD_TWIST_STATE"] * 3
    )
    # The guard must not refuse the honest twist it is meant to accept.
    assert validated_twist_state(honest).offset_d_m == pytest.approx(
        BASE_OFFSET_D_M, abs=OFFSET_VECTOR_ATOL_M
    )
    assert len(fixed_screw_point_path(honest, 0.1, (0.0, math.pi))) == 2


def test_the_general_perpendicular_offset_is_verified_as_a_vector() -> None:
    # Off a coordinate axis the offset has three non-trivial components, so this
    # is the case a magnitude check could not falsify: the vector must be the
    # producer's (omega x v_P)/|omega|^2 at the centre of mass, it must be normal
    # to the reported direction, and it must reconstruct the perpendicular
    # velocity it is claimed to explain. Flipping the cross product, or using the
    # velocity direction as the axis, keeps the length and breaks all three.
    twist = analyze_com_twist_checked(GENERAL_OMEGA, GENERAL_V_CM)
    squared_rate = _dot(GENERAL_OMEGA, GENERAL_OMEGA)
    expected = tuple(c / squared_rate for c in _cross(GENERAL_OMEGA, GENERAL_V_CM))
    assert twist.offset_from_com_m == pytest.approx(expected, abs=OFFSET_VECTOR_ATOL_M)
    assert abs(_dot(twist.axis_hat, twist.offset_from_com_m)) <= OFFSET_VECTOR_ATOL_M
    assert _norm(twist.offset_from_com_m) == pytest.approx(
        twist.offset_d_m, abs=OFFSET_VECTOR_ATOL_M
    )
    assert twist.pitch_m_per_rad is not None
    reconstructed = tuple(
        twist.pitch_m_per_rad * w - cross_component
        for w, cross_component in zip(
            GENERAL_OMEGA, _cross(GENERAL_OMEGA, twist.offset_from_com_m), strict=True
        )
    )
    assert reconstructed == pytest.approx(GENERAL_V_CM, abs=OFFSET_VECTOR_ATOL_M)
    # The offset is genuinely three-dimensional here: it is neither parallel to the
    # axis nor to the velocity, so no single magnitude describes it.
    assert _dot(_unit(twist.offset_from_com_m), GENERAL_V_CM) < 0.999


def test_a_radius_inside_the_resolved_band_keeps_its_measured_ratio() -> None:
    # The producer's own threshold decides the label, not the geometry: a point
    # this close to the translating axis still rides a curtate trochoid, with a
    # peak-to-peak departure of 2 * radius from the line the label reports. The
    # ratio is the measurement, so it survives the approximation instead of being
    # flattened to zero, and the label band keeps its documented edge.
    twist = _honest_twist()
    cfg = ThresholdConfig(eps_rel=BAND_EPS_REL)
    assert twist.offset_d_m == pytest.approx(BASE_OFFSET_D_M, abs=OFFSET_VECTOR_ATOL_M)
    inside = BAND_EPS_REL * twist.offset_d_m
    path = analyze_body_point_path(twist, inside, thresholds=cfg)
    assert path.curve == kernel.CURVE_STRAIGHT_LINE
    assert path.radial_ratio == pytest.approx(BAND_EPS_REL, rel=1e-12)
    assert path.radial_ratio != 0.0
    assert path.perpendicular_radius_m == inside
    # One representable step past the band the classifier is exact again, and the
    # ratio is continuous across the transition it did not move.
    just_outside = inside * BAND_PROBE_FACTOR
    outside = analyze_body_point_path(twist, just_outside, thresholds=cfg)
    assert outside.curve == kernel.CURVE_CURTATE
    assert outside.radial_ratio == pytest.approx(
        just_outside / twist.offset_d_m, rel=1e-9
    )
    # Exactly on the axis there is nothing to measure, and that stays zero.
    on_axis = analyze_body_point_path(twist, 0.0, thresholds=cfg)
    assert on_axis.curve == kernel.CURVE_STRAIGHT_LINE
    assert on_axis.radial_ratio == 0.0


@pytest.mark.parametrize(
    ("radius_factor", "expected_curve"),
    [
        (1.0 - 2.0 * BAND_EPS_REL, kernel.CURVE_CURTATE),
        (1.0 - BAND_EPS_REL / 2.0, kernel.CURVE_CYCLOID),
        (1.0, kernel.CURVE_CYCLOID),
        (1.0 + BAND_EPS_REL / 2.0, kernel.CURVE_CYCLOID),
        (1.0 + 2.0 * BAND_EPS_REL, kernel.CURVE_PROLATE),
    ],
)
def test_the_cycloid_band_is_inclusive_at_its_relative_edge(
    radius_factor: float, expected_curve: str
) -> None:
    # The cusp band is |r/d - 1| <= eps_rel, so the two probes one half-band off
    # the centre stay cycloid and the two outside it leave; a band that shifted its
    # edge instead of widening it would fail one of the four asymmetric probes.
    twist = _honest_twist()
    cfg = ThresholdConfig(eps_rel=BAND_EPS_REL)
    radius = radius_factor * twist.offset_d_m
    path = analyze_body_point_path(twist, radius, thresholds=cfg)
    assert path.curve == expected_curve
    assert path.radial_ratio == pytest.approx(radius_factor, rel=1e-9)

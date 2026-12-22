"""Closed-form point path of one fixed screw (#6393); -O-safe.

Split out of ``screw_axis_kernel_ref`` so the construction that draws positions in a
frame keeps its own module; the kernel re-exports
:func:`fixed_screw_point_path`, so callers import it from
``rate_of_closure.screw_axis_kernel_ref`` unchanged. The twist is re-read through
:func:`rate_of_closure.screw_axis_kernel_contract.validated_twist_state`, which is
where the scalar offset, the vector axis origin and the unit direction are enforced.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .screw_axis_kernel_contract import (
    MOTION_SCREW,
    ComTwistResult,
    ScrewKernelContractError,
    Vec3,
    _cross,
    _cv,
    _dot,
    _norm,
    _require_f64,
    _require_finite_outputs,
    _require_unit_direction,
    validated_twist_state,
)


def _unit_perpendicular(axis: Vec3) -> Vec3:
    """Return a unit vector perpendicular to the unit ``axis``.

    ``axis`` arrives from :func:`validated_twist_state`, which has already refused a
    direction outside ``AXIS_UNIT_ATOL`` of unit length. The guard is restated here
    because dividing by the cross-product norm would otherwise turn a
    caller-constructed direction into a normalised one, and the radius the point is
    drawn at is only the tracer radius for the direction as given.
    """
    _require_unit_direction(axis, MOTION_SCREW)
    seed = min(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        key=lambda unit: abs(_dot(axis, unit)),
    )
    raw = _cross(axis, seed)
    scale = _norm(raw)
    return (raw[0] / scale, raw[1] / scale, raw[2] / scale)


def fixed_screw_point_path(
    twist: ComTwistResult,
    tracer_radius_m: object,
    angles_rad: Sequence[object],
) -> tuple[Vec3, ...]:
    """Positions a material point reaches under one fixed screw, in closed form.

    Frame and construction, stated because the trochoid is a different one: the
    twist is held constant in a single spatial frame whose origin is the centre of
    mass at the instant of measurement, the screw axis passes through
    ``twist.offset_from_com_m`` along the unit direction ``twist.axis_hat``, the
    point starts ``tracer_radius_m`` from the axis on the reference radius
    ``_unit_perpendicular(axis_hat)``, and it advances with positive rotation about
    ``axis_hat``. Under that one fixed screw the position at swept angle ``theta``
    is ``q + Rot(axis_hat, theta)(p0 - q) + h*theta*axis_hat``, so the path is a
    helix about the axis -- a circle at zero pitch, which is the limit of the helix
    -- and never a rolling-axis trochoid, which needs the axis itself to translate.
    The motion is prescribed and modelled; no observed trajectory is involved.

    Preconditions, each refused rather than repaired:

    - ``twist`` has the shape :func:`analyze_com_twist_checked` emits and is a
      screw, since a twist with no rotation sweeps no angle to parameterise;
    - the unit direction ``twist.axis_hat`` has unit length within
      ``AXIS_UNIT_ATOL``, because the rise per radian equals the pitch only in that
      case, and it is never renormalised here;
    - the vector axis origin ``twist.offset_from_com_m`` is a finite 3-sequence
      whose length is the scalar offset ``twist.offset_d_m``, because those two
      fields name one axis and no other;
    - ``tracer_radius_m`` is finite and non-negative;
    - every entry of ``angles_rad`` is finite.

    Postconditions: one finite position per angle; each sits ``tracer_radius_m``
    from the axis and rises ``pitch_m_per_rad`` per radian of swept angle.

    Raises:
        ScrewKernelContractError: On any input outside those preconditions.
    """
    if not isinstance(twist, ComTwistResult):
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE", "twist must be a twist result"
        )
    radius = _require_f64("tracer_radius_m", tracer_radius_m)
    if radius < 0:
        raise ScrewKernelContractError("BAD_TRACER_RADIUS", "radius must be >= 0")
    if isinstance(angles_rad, (str, bytes, bytearray, memoryview)) or not isinstance(
        angles_rad, Sequence
    ):
        raise ScrewKernelContractError("BAD_ANGLES", "angles_rad must be a sequence")
    angles = [_require_f64(f"angles_rad[{i}]", a) for i, a in enumerate(angles_rad)]
    state = validated_twist_state(twist)
    pitch = state.pitch_m_per_rad
    if pitch is None:
        # No rotation, no swept angle: a pure translation carries the point along a
        # straight line, which this helix parameterisation cannot express.
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE", "a swept-angle path needs a screw twist"
        )
    axis = state.axis_hat
    origin = state.offset_from_com_m
    e1 = _unit_perpendicular(axis)
    e2 = _cross(axis, e1)
    positions: list[Vec3] = []
    for theta in angles:
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        radial = _cv([radius * (cos_t * e1[k] + sin_t * e2[k]) for k in range(3)])
        rise = _cv([pitch * theta * axis[k] for k in range(3)])
        positions.append(_cv([origin[k] + radial[k] + rise[k] for k in range(3)]))
    _require_finite_outputs([component for point in positions for component in point])
    return tuple(positions)

"""Contract layer of the screw-axis reference kernel (#6393); -O-safe.

``ComTwistResult`` is public and frozen, so a caller can hand-build a twist that
:func:`rate_of_closure.screw_axis_kernel_ref.analyze_com_twist_checked` would never
emit. This module owns the shape such a twist must have before anything reads it: the
scalar and vector guards, the vector algebra those guards report through, and
:func:`validated_twist_state`, the single place where the scalar offset, the vector
axis origin and the unit direction are read against one another.

Two consumers take that state: the reference kernel classifies a body point from it
and :func:`rate_of_closure.screw_axis_kernel_fixed_path.fixed_screw_point_path` draws
a path from it. Nothing here measures a motion, and nothing here holds an ``assert``
statement, so ``python -O`` cannot strip a guard: a violation raises
:class:`ScrewKernelContractError`.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass

REFERENCE_LABEL = "from the COM"
Vec3 = tuple[float, float, float]

# ``analyze_com_twist_checked`` normalises the axis before emitting it, so a
# direction that misses unit length by more than float64 round-off was not
# produced by the kernel and would rescale the rise per radian.
AXIS_UNIT_ATOL = 1e-12

# The twist reports the position of its axis twice: ``offset_d_m`` is the length of
# ``offset_from_com_m``. They are one quantity, so a caller-constructed pair that
# disagrees describes two different axes and no reading of it is honest. The absolute
# term absorbs float64 round-off in the norm at metre scale and the relative term
# keeps the same margin once the offset is scaled with the body.
AXIS_ORIGIN_ATOL_M = 1e-12
AXIS_ORIGIN_RTOL = 1e-12


class ScrewKernelContractError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _canon(x: float) -> float:
    return 0.0 if x == 0.0 else float(x)


def _require_f64(name: str, v: object) -> float:
    if isinstance(v, bool):
        raise ScrewKernelContractError("BOOL_NOT_ALLOWED", f"{name} must not be bool")
    if not isinstance(v, (int, float)):
        raise ScrewKernelContractError("NOT_A_NUMBER", f"{name} must be int/float")
    try:
        x = float(v)
    except OverflowError as exc:
        raise ScrewKernelContractError("FLOAT_OVERFLOW", f"{name} overflows") from exc
    if not math.isfinite(x):
        raise ScrewKernelContractError("NON_FINITE_SCALAR", f"{name} must be finite")
    return _canon(x)


def _require_vec3(name: str, v: object) -> Vec3:
    if (
        isinstance(v, (str, bytes, bytearray, memoryview))
        or not isinstance(v, Sequence)
        or len(v) != 3
    ):
        raise ScrewKernelContractError("BAD_VEC3", f"{name} must be a 3-sequence")
    vals = [_require_f64(f"{name}[{i}]", c) for i, c in enumerate(v)]
    return (vals[0], vals[1], vals[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        _canon(a[1] * b[2] - a[2] * b[1]),
        _canon(a[2] * b[0] - a[0] * b[2]),
        _canon(a[0] * b[1] - a[1] * b[0]),
    )


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a: Vec3) -> float:
    return math.hypot(a[0], a[1], a[2])


def _require_finite_outputs(values: Sequence[float]) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ScrewKernelContractError("NON_FINITE_SCALAR", "output overflows float64")


def _cv(a: Sequence[float]) -> Vec3:
    return (_canon(a[0]), _canon(a[1]), _canon(a[2]))


# Lifts every nonzero subnormal into [2^-306, 2^-254), where even its
# square is normal. A common binary scale cancels from pitch and offset.
_LIFT_EXPONENT = 768
# Leave room for dot and cross products when the velocity alone is subnormal.
_TARGET_SPIN_EXPONENT = 256


def _unit_axis(vector: Vec3, magnitude: float) -> Vec3:
    """Normalize a nonzero direction before its norm loses significant bits."""
    if magnitude < sys.float_info.min:
        vector = _cv([value * 2.0**_LIFT_EXPONENT for value in vector])
        magnitude = _norm(vector)
    return _cv([value / magnitude for value in vector])


def _com_geometry(
    omega: Vec3, velocity: Vec3, spin: float, speed: float
) -> tuple[Vec3, float, Vec3]:
    """Return the unit axis, pitch and offset for finite, resolved spin."""
    if spin < sys.float_info.min or 0 < speed < sys.float_info.min:
        exponent = _TARGET_SPIN_EXPONENT - math.floor(math.log2(spin))
        scale = 2.0 ** min(_LIFT_EXPONENT, exponent)
        basis = _cv([value * scale for value in omega])
        velocity = _cv([value * scale for value in velocity])
        _require_finite_outputs(velocity)
        divisor = _dot(basis, basis)
        axis = _unit_axis(basis, _norm(basis))
    else:
        axis = basis = _unit_axis(omega, spin)
        divisor = spin
    pitch = _dot(basis, velocity) / divisor
    offset = _cv([value / divisor for value in _cross(basis, velocity)])
    return axis, pitch, offset


@dataclass(frozen=True)
class ComTwistResult:
    kind: str
    axis_hat: Vec3
    pitch_m_per_rad: float | None
    lead_m_per_turn: float | None
    pitch_unit: str
    lead_unit: str
    reference_label: str
    offset_from_com_m: Vec3
    offset_d_m: float
    v_parallel_m_s: Vec3
    axis_translation_v_perp_m_s: Vec3
    fixed_axode: str
    moving_axode: str
    moving_axode_radius_m: float
    body_point_curve: str
    isa_basis: tuple[str, str] = ("velocity", "Mozzi")
    fha_basis: tuple[str, str] = ("displacement", "Chasles")
    reciprocity_in_scope: bool = False


# ``curve`` names a modelled trajectory, so it answers a different question from
# the instantaneous twist, which is one sample of the motion. Two constructions
# are involved and the names below keep them apart.
#
# A *fixed screw* -- one twist held constant in a specified spatial frame -- moves
# every material point on a circle or a helix about the screw axis, never on a
# trochoid. At swept angle ``theta`` the position is
# ``q + Rot(axis_hat, theta)(p0 - q) + h*theta*axis_hat``, so the perpendicular
# distance to the axis stays at the tracer radius and the point rises exactly one
# lead per turn. Zero pitch closes the helix into a circle -- the circle is the
# helix's limit, not a degeneracy of the trochoid -- and zero rotation makes the
# path a straight line along the axis. ``fixed_screw_point_path`` returns those
# positions and the contract test checks them against that closed form.
#
# The *trochoid family* (curtate, cycloid, prolate) is a separate, prescribed
# illustration and not the path of a fixed screw: the axis translates sideways at
# ``v_perp`` under the no-slip relation ``|v_perp| = omega*d`` -- a cylinder of
# radius ``d`` rolling on a plane -- while the body spins at ``omega``, so a point
# at radius ``r`` from that translating axis traces curtate (r < d), cycloid
# (r = d) or prolate (r > d). ``radial_ratio`` is that ``r/d``.
#
# Neither construction is a measurement. ``instantaneous_motion`` carries the
# twist's own name, reusing the ``ComTwistResult.kind`` vocabulary where the twist
# has one, so the path and the twist cannot be read as one claim. The two answers
# coincide except at the fixed-axis, zero-radius, zero-pitch case: the twist there
# is a pure rotation (the body spins, the point never moves), so the trajectory is
# a stationary point and no family that needs the axis to translate or roll
# describes it at all.
MOTION_AT_REST = "at-rest"
MOTION_PURE_TRANSLATION = "pure-translation"
MOTION_PURE_ROTATION = "pure-rotation"
MOTION_SCREW = "screw"

# The ``ComTwistResult.kind`` values a body-point path can be classified from.
# ``instantaneous_motion`` reports the same vocabulary for a twist that is
# already in motion, plus ``pure-rotation`` for the degenerate screw.
_PATH_KINDS: tuple[str, str, str] = (
    MOTION_SCREW,
    MOTION_PURE_TRANSLATION,
    MOTION_AT_REST,
)

# The kinds that carry an axis direction. ``at-rest`` has no rotation, so it names
# no line in space and is the only kind allowed to carry the zero direction.
_DIRECTED_KINDS: tuple[str, str] = (
    MOTION_SCREW,
    MOTION_PURE_TRANSLATION,
)


@dataclass(frozen=True)
class ValidatedTwistState:
    """A caller-constructed twist, re-read as the shape the kernel emits.

    The fields are the canonicalised values :func:`validated_twist_state` checked,
    so a consumer can branch on ``kind`` or draw from ``axis_hat`` without reading
    any unvalidated field of the twist it was handed.
    """

    kind: str
    offset_d_m: float
    pitch_m_per_rad: float | None
    axis_hat: Vec3
    offset_from_com_m: Vec3


def _require_unit_direction(axis: Vec3, kind: str) -> None:
    if kind not in _DIRECTED_KINDS:
        return
    if abs(_norm(axis) - 1.0) > AXIS_UNIT_ATOL:
        # Renormalising here would move the axis the point is drawn about and
        # silently change the rise per radian, so the direction is taken as given
        # or refused.
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE", "twist axis_hat must be unit length"
        )


def _require_offset_length(origin: Vec3) -> float:
    """Return the axis-origin length, or refuse it when no such number exists.

    Every component is finite by the time this runs, and that does not make the
    length finite: ``hypot`` scales its argument sum, but a vector whose true
    length is past the largest double has no float64 result to return. Handing
    that to a tolerance comparison is not a large disagreement, it is no
    comparison at all, so the length is validated here, before anything reads it.
    """
    length = _norm(origin)
    if not math.isfinite(length) or length < 0.0:
        raise ScrewKernelContractError(
            "NON_FINITE_SCALAR", "twist offset_from_com_m has no finite length"
        )
    return length


def _require_offset_matches_origin(origin_length: float, d: float) -> None:
    tolerance = AXIS_ORIGIN_ATOL_M + AXIS_ORIGIN_RTOL * max(origin_length, d)
    if abs(origin_length - d) > tolerance:
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE",
            "twist offset_d_m must be the length of offset_from_com_m",
        )


def _require_offset_is_perpendicular(
    origin: Vec3, origin_length: float, axis: Vec3, kind: str
) -> None:
    """Require the axis origin to leave the axis along the reported direction.

    ``offset_from_com_m`` is the perpendicular from the reference point to the
    axis, and the producer takes it as a cross product with ``axis_hat``, so a
    twist whose offset carries an axial component describes an axis that is not
    the one its own length was measured against. That component is invisible to a
    magnitude check: tilting a unit direction, or sliding the offset along the
    axis, leaves ``offset_d_m`` equal to ``|offset_from_com_m|`` and makes the
    pair disagree with the axis they are supposed to define together.

    Only the screw carries this relation. The two kinds with no rotation are
    required to carry no offset at all, so requiring them to be normal to a
    direction they may hold at zero length would refuse round-off, not a state the
    producer cannot emit.
    """
    if kind != MOTION_SCREW:
        return
    axial_component = abs(_dot(axis, origin))
    tolerance = AXIS_ORIGIN_ATOL_M + AXIS_ORIGIN_RTOL * origin_length
    if axial_component > tolerance:
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE",
            "twist offset_from_com_m must be perpendicular to axis_hat",
        )


def validated_twist_state(twist: ComTwistResult) -> ValidatedTwistState:
    """Enforce every twist field a consumer reads, before any branch is taken.

    ``ComTwistResult`` is public and caller-constructible, so its fields cannot
    be trusted to be what :func:`analyze_com_twist_checked` emits. The enforced
    precondition is exactly that shape, per boundary item:

    - ``kind`` is one of the path kinds;
    - the scalar offset ``offset_d_m`` is finite, non-negative, and the length of
      the vector axis origin;
    - the vector axis origin ``offset_from_com_m`` is a finite 3-sequence whose
      length is itself a float64 number, so a drawn path is anchored at a point the
      twist can name and the agreement of the two offset fields is a comparison
      that can actually be made. A length that overflows is reported as a
      non-finite magnitude, never as a difference small enough to fall inside a
      tolerance that the same overflow made infinite;
    - the unit direction ``axis_hat`` is unit length within ``AXIS_UNIT_ATOL`` for
      every kind that carries a direction, because the rise per radian equals the
      pitch only for the direction as emitted;
    - for a screw, ``offset_from_com_m`` is perpendicular to ``axis_hat`` within
      ``AXIS_ORIGIN_ATOL_M`` plus ``AXIS_ORIGIN_RTOL`` of the offset, because the
      producer takes the offset as a cross product with that direction, and an
      offset that leans along the axis measures a distance to a different axis
      than the one it names;
    - ``pitch_m_per_rad`` is finite for a screw and absent for the two kinds that
      carry no axial rise, which also carry no axis offset because it is undefined
      without a rotation.

    No violation is repaired: nothing here normalises a direction, rounds a length
    or defaults a missing pitch.

    Returns:
        The validated ``(kind, offset_d_m, pitch_m_per_rad, axis_hat,
        offset_from_com_m)`` state, with ``None`` for the pitch of a twist that is
        not a screw.

    Raises:
        ScrewKernelContractError: On any field outside that shape.
    """
    if twist.kind not in _PATH_KINDS:
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE", f"unknown kind {twist.kind!r}"
        )
    d = _require_f64("twist.offset_d_m", twist.offset_d_m)
    if d < 0:
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE", "twist offset_d_m must be >= 0"
        )
    raw_pitch = twist.pitch_m_per_rad
    pitch = (
        None if raw_pitch is None else _require_f64("twist.pitch_m_per_rad", raw_pitch)
    )
    if twist.kind == MOTION_SCREW:
        if pitch is None:
            # A screw that reports no pitch cannot describe its own rise, and
            # defaulting the gap to zero would report a stationary point where
            # the axis is in fact climbing.
            raise ScrewKernelContractError(
                "BAD_TWIST_STATE", "screw twist must carry a finite pitch"
            )
    elif d != 0.0 or pitch is not None:
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE",
            f"{twist.kind} twist must carry zero offset and no pitch",
        )
    origin = _require_vec3("twist.offset_from_com_m", twist.offset_from_com_m)
    origin_length = _require_offset_length(origin)
    _require_offset_matches_origin(origin_length, d)
    axis = _require_vec3("twist.axis_hat", twist.axis_hat)
    _require_unit_direction(axis, twist.kind)
    _require_offset_is_perpendicular(origin, origin_length, axis, twist.kind)
    return ValidatedTwistState(twist.kind, d, pitch, axis, origin)

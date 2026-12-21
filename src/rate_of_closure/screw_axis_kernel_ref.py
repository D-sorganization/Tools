"""Pure-math screw-axis reference kernel (#6393); -O-safe.

``analyze_com_twist_checked`` and its helpers mirror the TypeScript kernel
``src/rate_of_closure/web/src/model/screwAxisKernel.ts``. The tracer
classification ``analyze_body_point_path`` is the Python reference for the
curtate/cycloid/prolate branch of the v1 Lab; its web mirror ships with the Lab
UI step, which is deferred because it needs visual acceptance.

``fixed_screw_point_path`` states the point path of a fixed screw in closed form,
so the documentation's claim about that motion is checked by arithmetic and not
by prose. It and the trochoid classification are two different constructions: a
fixed screw gives a circle or helix about its axis, while the trochoid family
needs a translating, rolling axis.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

REFERENCE_LABEL = "from the COM"
Vec3 = tuple[float, float, float]

# ``analyze_com_twist_checked`` normalises the axis before emitting it, so a
# direction that misses unit length by more than float64 round-off was not
# produced by the kernel and would rescale the rise per radian.
AXIS_UNIT_ATOL = 1e-12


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


@dataclass(frozen=True)
class ThresholdConfig:
    length_scale_m: float = 1.0
    eps_omega_abs: float = 1e-9
    eps_v_abs: float = 1e-9
    eps_rel: float = 1e-9

    def __post_init__(self) -> None:
        vals = {
            k: _require_f64(k, getattr(self, k))
            for k in ("length_scale_m", "eps_omega_abs", "eps_v_abs", "eps_rel")
        }
        bad_abs = vals["length_scale_m"] <= 0 or vals["eps_omega_abs"] <= 0
        if bad_abs or vals["eps_v_abs"] <= 0:
            raise ScrewKernelContractError("BAD_THRESHOLD", "eps must be > 0")
        if not 0.0 <= vals["eps_rel"] < 1.0:
            raise ScrewKernelContractError("BAD_THRESHOLD", "eps_rel must be in [0, 1)")
        for k, val in vals.items():
            object.__setattr__(self, k, val)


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


# Tracer radii the v1 Lab exposes, as multiples of the moving-axode radius.
# Owner-approved on 2026-12-20; they span the curtate, cycloid and prolate
# branches of the trochoid illustration, in which the axis of radius ``d`` rolls
# on a plane while the body spins (see the note below the motion labels).
TRACER_RADIUS_FACTORS: tuple[float, float, float] = (0.5, 1.0, 1.5)

CURVE_POINT = "point"
CURVE_STRAIGHT_LINE = "straight-line"
CURVE_HELIX = "helix"
CURVE_CURTATE = "curtate"
CURVE_CYCLOID = "cycloid"
CURVE_PROLATE = "prolate"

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


@dataclass(frozen=True)
class BodyPointPath:
    """Path a material point is illustrated as tracing under a prescribed motion.

    ``curve`` is a modelled illustration drawn from a named construction, not the
    instantaneous centre-of-mass twist that :func:`analyze_com_twist_checked`
    reports, and not a measurement of any observed trajectory. Which construction
    applies is what ``moving_axode_radius_m`` answers:

    - a fixed axis (``0``) gives the point's own path under a fixed screw: a helix
      about the screw axis, the closed form :func:`fixed_screw_point_path` returns
      and the contract test checks. Zero pitch closes it into a circle, which is
      the limit of the helix, and zero radius with zero pitch leaves the point
      stationary;
    - a translating axis (``> 0``) is the separate trochoid illustration, in which
      the axis rolls without slipping at ``|v_perp| = omega*d`` while the body
      spins at ``omega``; a point at radius ``r`` then traces curtate, cycloid or
      prolate.

    ``instantaneous_motion`` carries the twist's own name, so the path (``curve``)
    and the twist (``instantaneous_motion``) cannot be read as one claim. They
    diverge at zero radius and zero pitch, where the twist is a pure rotation but
    the point is stationary.

    ``radial_ratio`` is ``perpendicular_radius_m / moving_axode_radius_m`` and is
    ``None`` when the axis does not translate, because the trochoid illustration
    needs a translating axis. ``axial_rise_per_rad_m`` is the screw pitch and is
    ``None`` for a twist that is not a screw.
    """

    curve: str
    perpendicular_radius_m: float
    moving_axode_radius_m: float
    radial_ratio: float | None
    axial_rise_per_rad_m: float | None
    instantaneous_motion: str
    reference_label: str = REFERENCE_LABEL


def _classify_trochoid(ratio: float, eps_rel: float) -> str:
    if abs(ratio - 1.0) <= eps_rel:
        return CURVE_CYCLOID
    return CURVE_CURTATE if ratio < 1.0 else CURVE_PROLATE


def _instantaneous_motion(d: float, pitch: float) -> str:
    """Name the instantaneous twist of an already-validated screw.

    A zero radius with zero pitch is the case where the twist and its
    trajectory disagree: the body spins about an axis through the point, so
    the twist is a pure rotation while the point itself is stationary.
    """
    if d == 0.0 and pitch == 0.0:
        return MOTION_PURE_ROTATION
    return MOTION_SCREW


def _validated_twist_state(twist: ComTwistResult) -> tuple[float, float | None]:
    """Validate every twist field the classification reads, before any branch.

    ``ComTwistResult`` is public and caller-constructible, so its fields cannot
    be trusted to be what :func:`analyze_com_twist_checked` emits. The enforced
    precondition is exactly that shape: a known ``kind``; a finite,
    non-negative ``offset_d_m``; and a pitch that is finite for a screw and
    absent for the two kinds that carry no axial rise, which also carry no axis
    offset because it is undefined without a rotation.

    Returns:
        The validated ``(offset_d_m, pitch_m_per_rad)`` pair, with ``None`` for
        the pitch of a twist that is not a screw.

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
        return d, pitch
    if d != 0.0 or pitch is not None:
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE",
            f"{twist.kind} twist must carry zero offset and no pitch",
        )
    return d, pitch


def analyze_body_point_path(
    twist: ComTwistResult,
    tracer_radius_m: object,
    thresholds: ThresholdConfig | None = None,
) -> BodyPointPath:
    """Classify the path of a body point held ``tracer_radius_m`` from the axis.

    ``curve`` is a modelled illustration, not a measurement of an observed
    trajectory and not the instantaneous twist. On a fixed axis it is the point's
    own path under a fixed screw -- the helix :func:`fixed_screw_point_path`
    returns in closed form, which closes into a circle at zero pitch. On a
    translating axis it is the separate trochoid illustration, in which the axis
    rolls without slipping at ``|v_perp| = omega*d`` while the body spins, giving
    curtate, cycloid or prolate. ``BodyPointPath.instantaneous_motion`` carries the
    twist's own name, so the two stay distinct.

    Preconditions: ``twist`` has the shape :func:`analyze_com_twist_checked`
    emits, as enforced by :func:`_validated_twist_state`, and
    ``tracer_radius_m`` is finite and non-negative. Both are checked before any
    classification branch is selected, so a bad input is refused with a typed
    error instead of reaching a return that looks like an ordinary answer.

    Postconditions: ``curve`` is one of ``point``, ``straight-line``, ``helix``,
    ``curtate``, ``cycloid`` or ``prolate``, ``instantaneous_motion`` names the
    twist and not the path, and every returned number is finite.
    """
    cfg = thresholds if thresholds is not None else ThresholdConfig()
    if not isinstance(cfg, ThresholdConfig):
        raise ScrewKernelContractError("BAD_THRESHOLD", "bad thresholds type")
    if not isinstance(twist, ComTwistResult):
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE", "twist must be a twist result"
        )
    radius = _require_f64("tracer_radius_m", tracer_radius_m)
    if radius < 0:
        raise ScrewKernelContractError("BAD_TRACER_RADIUS", "radius must be >= 0")
    d, pitch = _validated_twist_state(twist)
    if pitch is None:
        # _validated_twist_state admits a missing pitch for exactly the two kinds
        # with no axial rise, and their path is fixed by the kind: at rest the
        # point never moves, a pure translation carries it along a straight line.
        # For both, the kind doubles as the twist's own name.
        curve = CURVE_POINT if twist.kind == MOTION_AT_REST else CURVE_STRAIGHT_LINE
        return BodyPointPath(curve, radius, d, None, None, twist.kind)
    motion = _instantaneous_motion(d, pitch)
    if d == 0.0:
        # Fixed axis: the point circles at its own radius and climbs the pitch.
        # At zero radius the point sits on the axis, so it only moves when the
        # axis climbs; with zero pitch as well it does not move at all, and a
        # straight line would claim motion that the trajectory does not have.
        if radius > 0.0:
            curve = CURVE_HELIX
        else:
            curve = (
                CURVE_POINT if motion == MOTION_PURE_ROTATION else CURVE_STRAIGHT_LINE
            )
        return BodyPointPath(curve, radius, d, None, pitch, motion)
    if radius <= cfg.eps_rel * d:
        # A point on the translating axis rides the axis along a straight line.
        return BodyPointPath(CURVE_STRAIGHT_LINE, radius, d, 0.0, pitch, motion)
    ratio = radius / d
    _require_finite_outputs([ratio, radius, d])
    return BodyPointPath(
        _classify_trochoid(ratio, cfg.eps_rel), radius, d, ratio, pitch, motion
    )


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


def _unit_perpendicular(axis: Vec3) -> Vec3:
    """Return a unit vector perpendicular to the unit ``axis``."""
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

    Preconditions: ``twist`` has the shape :func:`analyze_com_twist_checked` emits
    and is a screw, since a twist with no rotation sweeps no angle to parameterise;
    ``twist.axis_hat`` is unit length, because the rise per radian equals the pitch
    only in that case; ``tracer_radius_m`` is finite and non-negative; and every
    entry of ``angles_rad`` is finite.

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
    pitch = _validated_twist_state(twist)[1]
    if pitch is None:
        # No rotation, no swept angle: a pure translation carries the point along a
        # straight line, which this helix parameterisation cannot express.
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE", "a swept-angle path needs a screw twist"
        )
    axis = _require_vec3("twist.axis_hat", twist.axis_hat)
    if abs(_norm(axis) - 1.0) > AXIS_UNIT_ATOL:
        raise ScrewKernelContractError(
            "BAD_TWIST_STATE", "twist axis_hat must be unit length"
        )
    origin = _require_vec3("twist.offset_from_com_m", twist.offset_from_com_m)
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


def _result(
    kind: str,
    axis: Vec3,
    h: float | None,
    off: Vec3,
    d: float,
    vpar: Vec3,
    vperp: Vec3,
    curve: str,
) -> ComTwistResult:
    lead = None if h is None else _canon(2 * math.pi * h)
    _require_finite_outputs(
        [c for c in (*axis, *off, *vpar, *vperp)]
        + [d]
        + ([] if h is None or lead is None else [h, lead])
    )
    return ComTwistResult(
        kind,
        axis,
        h,
        lead,
        "m/rad",
        "m/turn",
        REFERENCE_LABEL,
        off,
        d,
        vpar,
        vperp,
        "planar",
        "cylindrical",
        d,
        curve,
    )


def analyze_com_twist_checked(
    omega_rad_s: object, v_cm_m_s: object, thresholds: ThresholdConfig | None = None
) -> ComTwistResult:
    """Measure the instantaneous centre-of-mass twist of a rigid body.

    The twist is one sample of the motion at the instant it is measured, not the
    trajectory a body point sweeps: that trajectory is a modelled constant
    motion, classified by :func:`analyze_body_point_path`. The axis offset is
    ``(omega x v_P)/|omega|^2`` taken from the centre of mass, never from a
    world origin.

    Preconditions: ``omega_rad_s`` and ``v_cm_m_s`` are finite 3-sequences and
    ``thresholds`` is a :class:`ThresholdConfig`. The rate class is decided with
    the scale-aware thresholds.

    Postconditions: ``kind`` is ``screw``, ``pure-translation`` or ``at-rest``;
    every numeric field is finite; ``pitch_m_per_rad`` and ``lead_m_per_turn``
    are ``None`` unless ``kind`` is ``screw``; ``lead_m_per_turn`` is exactly
    ``2*pi*pitch_m_per_rad``; ``offset_d_m`` is non-negative and zero unless the
    kind is ``screw``.
    """
    cfg = thresholds if thresholds is not None else ThresholdConfig()
    if not isinstance(cfg, ThresholdConfig):
        raise ScrewKernelContractError("BAD_THRESHOLD", "bad thresholds type")
    omega = _require_vec3("omega_rad_s", omega_rad_s)
    v_cm = _require_vec3("v_cm_m_s", v_cm_m_s)
    w_norm, v_norm = _norm(omega), _norm(v_cm)
    if not (math.isfinite(w_norm) and math.isfinite(v_norm)):
        raise ScrewKernelContractError("NON_FINITE_SCALAR", "magnitude overflows")
    eps_w = max(cfg.eps_omega_abs, cfg.eps_rel * v_norm / cfg.length_scale_m)
    eps_v = max(cfg.eps_v_abs, cfg.eps_rel * cfg.length_scale_m * w_norm)
    _require_finite_outputs([eps_w, eps_v])
    zero: Vec3 = (0.0, 0.0, 0.0)
    if w_norm > eps_w:
        axis_hat = _cv([c / w_norm for c in omega])
        h = _dot(axis_hat, v_cm) / w_norm
        r_perp = _cv([c / w_norm for c in _cross(axis_hat, v_cm)])
        v_par = _cv([h * c for c in omega])
        v_perp = _cv([v_cm[i] - v_par[i] for i in range(3)])
        v_perp_norm = _norm(v_perp)
        _require_finite_outputs([h, v_perp_norm, *axis_hat, *r_perp, *v_par, *v_perp])
        d = _canon(_norm(r_perp))
        curve = "3d-trochoid" if d > 0 and v_perp_norm > eps_v else "helix"
        return _result(
            "screw",
            axis_hat,
            _canon(h),
            r_perp,
            d,
            v_par,
            v_perp,
            curve,
        )
    if v_norm > eps_v:
        axis = _cv([c / v_norm for c in v_cm])
        return _result(
            "pure-translation", axis, None, zero, 0.0, zero, _cv(v_cm), "straight-line"
        )
    return _result("at-rest", zero, None, zero, 0.0, zero, zero, "point")


def validate_fixture_payload(obj: object, max_depth: int = 16) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ScrewKernelContractError("BAD_THRESHOLD", "bad max_depth")
    ancestors: set[int] = set()
    stack: list[tuple[object, int, bool]] = [(obj, 0, False)]
    while stack:
        node, depth, exiting = stack.pop()
        if exiting:
            ancestors.discard(id(node))
            continue
        if depth > max_depth:
            raise ScrewKernelContractError("MAX_DEPTH_EXCEEDED", "too deep")
        if isinstance(node, dict):
            children = list(node.values())
        elif isinstance(node, (list, tuple)):
            children = list(node)
        else:
            continue
        if id(node) in ancestors:
            raise ScrewKernelContractError("CYCLIC_PAYLOAD", "cyclic fixture payload")
        ancestors.add(id(node))
        stack.append((node, depth, True))
        stack.extend((c, depth + 1, False) for c in reversed(children))

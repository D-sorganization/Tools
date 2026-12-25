"""Pure-math screw-axis reference kernel (#6393); -O-safe.

``analyze_com_twist_checked`` and its helpers mirror the TypeScript kernel
``src/rate_of_closure/web/src/model/screwAxisKernel.ts``. The tracer
classification ``analyze_body_point_path`` is the Python reference for the
curtate/cycloid/prolate branch of the v1 Lab; its web mirror is
``screwBodyPointPath.ts``, held to the same ``screw_axis_tracer_v1.json`` fixture.

``fixed_screw_point_path`` states the point path of a fixed screw in closed form,
so the documentation's claim about that motion is checked by arithmetic and not
by prose. It lives in ``screw_axis_kernel_fixed_path`` and is re-exported here,
so callers keep importing it from this module; the twist fields it reads are
enforced by ``screw_axis_kernel_contract.validated_twist_state``. It and the
trochoid classification are two different constructions: a fixed screw gives a
circle or helix about its axis, while the trochoid family needs a translating,
rolling axis.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

from .screw_axis_kernel_contract import (
    AXIS_UNIT_ATOL,
    MOTION_AT_REST,
    MOTION_PURE_ROTATION,
    MOTION_PURE_TRANSLATION,
    MOTION_SCREW,
    REFERENCE_LABEL,
    ComTwistResult,
    ScrewKernelContractError,
    Vec3,
    _canon,
    _cross,
    _cv,
    _dot,
    _norm,
    _require_f64,
    _require_finite_outputs,
    _require_vec3,
    validated_twist_state,
)
from .screw_axis_kernel_fixed_path import fixed_screw_point_path

__all__ = [
    "AXIS_UNIT_ATOL",
    "BodyPointPath",
    "CURVE_CURTATE",
    "CURVE_CYCLOID",
    "CURVE_HELIX",
    "CURVE_POINT",
    "CURVE_PROLATE",
    "CURVE_STRAIGHT_LINE",
    "ComTwistResult",
    "MOTION_AT_REST",
    "MOTION_PURE_ROTATION",
    "MOTION_PURE_TRANSLATION",
    "MOTION_SCREW",
    "REFERENCE_LABEL",
    "ScrewKernelContractError",
    "TRACER_RADIUS_FACTORS",
    "ThresholdConfig",
    "Vec3",
    "analyze_body_point_path",
    "analyze_com_twist_checked",
    "fixed_screw_point_path",
    "validate_fixture_payload",
]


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
    needs a translating axis. It stays the measured ratio inside the band where
    ``curve`` reads ``straight-line``, so the approximation a reader inherits from
    that label is visible as a number instead of being hidden in it.
    ``axial_rise_per_rad_m`` is the screw pitch and is ``None`` for a twist that is
    not a screw.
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
    emits, as enforced by
    :func:`rate_of_closure.screw_axis_kernel_contract.validated_twist_state`,
    which refuses a scalar offset that is not the length of the vector axis origin
    and a direction that is not unit, and ``tracer_radius_m`` is finite and
    non-negative. Both are checked before any classification branch is selected, so
    a bad input is refused with a typed error instead of reaching a return that looks
    like an ordinary answer.

    Tolerance: on a translating axis a point at ``radius <= eps_rel * d`` is
    labelled ``straight-line`` while its measured ``radial_ratio`` is kept. The
    label is the approximation, the ratio is not. Inside that band the true path is
    still a curtate trochoid, departing from the line by ``2 * radius`` peak to peak
    and modulating its planar speed by ``omega * radius``, so the claim the label
    supports is only as strong as the length the reader is comparing against: at the
    default ``eps_rel = 1e-9`` the departure is under a nanometre per metre of
    rolling radius, which the simulator's own 1 ms sampled motion cannot resolve, and
    it stops being a usable statement of position as soon as the reader needs
    sub-``eps_rel * d`` detail -- a cusp, a contact, or a tracer radius measured on
    the body. ``eps_rel`` is the same relative threshold the degeneracy decision
    uses, so widening it widens the band of trochoids called lines.

    Postconditions: ``curve`` is one of ``point``, ``straight-line``, ``helix``,
    ``curtate``, ``cycloid`` or ``prolate``, ``instantaneous_motion`` names the
    twist and not the path, ``radial_ratio`` is ``radius / d`` whenever the axis
    translates, and every returned number is finite.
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
    state = validated_twist_state(twist)
    d, pitch = state.offset_d_m, state.pitch_m_per_rad
    if pitch is None:
        # validated_twist_state admits a missing pitch for exactly the two kinds
        # with no axial rise, and their path is fixed by the kind: at rest the
        # point never moves, a pure translation carries it along a straight line.
        # For both, the kind doubles as the twist's own name.
        curve = CURVE_POINT if state.kind == MOTION_AT_REST else CURVE_STRAIGHT_LINE
        return BodyPointPath(curve, radius, d, None, None, state.kind)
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
        # The band that decides this is a resolution threshold, not a geometric
        # fact: at radius > 0 the point still rides a curtate trochoid whose
        # departure from that line is 2 * radius peak to peak and whose speed
        # modulates by omega * radius. The label reports what the model resolves,
        # so the measured ratio is kept -- flattening it to zero would hand the
        # caller the threshold as if it were the point's own radius.
        return BodyPointPath(
            CURVE_STRAIGHT_LINE, radius, d, _canon(radius / d), pitch, motion
        )
    ratio = radius / d
    _require_finite_outputs([ratio, radius, d])
    return BodyPointPath(
        _classify_trochoid(ratio, cfg.eps_rel), radius, d, ratio, pitch, motion
    )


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


def _motion_thresholds(
    cfg: ThresholdConfig, spin: float, speed: float
) -> tuple[float, float]:
    """Preserve a finite cutoff when the relative factor would underflow early."""
    rel, length = cfg.eps_rel, cfg.length_scale_m
    angular = rel * speed / length
    linear = rel * length * spin
    # Apply the dimensionless tolerance last unless the physical scale overflows.
    if rel * speed < sys.float_info.min and length < 1:
        rate = speed / length
        angular = rel * rate if math.isfinite(rate) else (rel / length) * speed
    if rel * length < sys.float_info.min and spin > 1:
        velocity = length * spin
        linear = rel * velocity if math.isfinite(velocity) else (rel * spin) * length
    _require_finite_outputs([angular, linear])
    return max(cfg.eps_omega_abs, angular), max(cfg.eps_v_abs, linear)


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
    kind is ``screw``; ``offset_d_m`` is the length of ``offset_from_com_m`` and
    ``axis_hat`` is unit length for every kind that carries a direction, which is
    the shape :func:`validated_twist_state` enforces on the way back in.
    """
    cfg = thresholds if thresholds is not None else ThresholdConfig()
    if not isinstance(cfg, ThresholdConfig):
        raise ScrewKernelContractError("BAD_THRESHOLD", "bad thresholds type")
    omega = _require_vec3("omega_rad_s", omega_rad_s)
    v_cm = _require_vec3("v_cm_m_s", v_cm_m_s)
    w_norm, v_norm = _norm(omega), _norm(v_cm)
    if not (math.isfinite(w_norm) and math.isfinite(v_norm)):
        raise ScrewKernelContractError("NON_FINITE_SCALAR", "magnitude overflows")
    eps_w, eps_v = _motion_thresholds(cfg, w_norm, v_norm)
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

"""Typed instantaneous screw-motion analysis for clubs and articulated joints.

The app-frame convention is ``x`` toward the target, ``y`` up, and ``z``
right of target.  A club twist stores angular velocity followed by the linear
velocity of the explicitly supplied reference point.  This differs from a
spatial twist whose linear term is defined at the world origin, so the
reference point is a mandatory part of this API.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import cast

import numpy as np

from rate_of_closure._contracts import PostconditionError, PreconditionError

__all__ = [
    "JointMotionSeries",
    "MotionKind",
    "MotionProjection",
    "ScrewGlyph",
    "ScrewMotion",
    "analyze_joint_motion",
    "analyze_twist",
    "build_screw_glyph",
    "project_motion",
]

_MOTION_EPS = 1e-10
#: Largest orbital + axial reconstruction residual (m/s) a finite screw may carry.
RECONSTRUCTION_TOLERANCE_M_S = 1e-9
_GLYPH_POINTS = 96
_DEFAULT_DIRECTIONS = MappingProxyType(
    {
        "target": np.array([1.0, 0.0, 0.0]),
        "vertical": np.array([0.0, 1.0, 0.0]),
        "lateral": np.array([0.0, 0.0, 1.0]),
    }
)


def require(condition: bool, message: str, value: object = None) -> None:
    """Raise :class:`PreconditionError` when ``condition`` is false.

    Unlike the shared contract shim this is an explicit raise, so the input
    contracts of this module still hold under ``python -O``.
    """
    if not condition:
        raise PreconditionError(message, value)


def ensure(condition: bool, message: str, value: object = None) -> None:
    """Raise :class:`PostconditionError` when ``condition`` is false."""
    if not condition:
        raise PostconditionError(message, value)


class MotionKind(str, Enum):  # noqa: UP042 - Python 3.10 compatibility
    """Truthful geometric state of an instantaneous rigid-body motion."""

    FINITE = "finite"
    TRANSLATION = "translation"
    STATIONARY = "stationary"


@dataclass(frozen=True)
class ScrewMotion:
    """One rigid body's instantaneous screw decomposition in the app frame."""

    kind: MotionKind
    reference_point_m: np.ndarray
    reference_velocity_m_s: np.ndarray
    angular_velocity_rad_s: np.ndarray
    axis_direction: np.ndarray
    axis_point_m: np.ndarray | None
    pitch_m_rad: float | None
    angular_rate_rad_s: float
    axial_speed_m_s: float
    radius_m: float | None
    orbital_velocity_m_s: np.ndarray
    axial_velocity_m_s: np.ndarray
    reconstruction_residual_m_s: float


@dataclass(frozen=True)
class MotionProjection:
    """Signed velocity breakdown along one named unit direction."""

    direction: np.ndarray
    total_m_s: float
    orbital_m_s: float
    axial_m_s: float


@dataclass(frozen=True)
class ScrewGlyph:
    """Renderer-neutral engineering glyph for one finite screw axis."""

    axis_line_m: np.ndarray
    helix_m: np.ndarray
    radius_line_m: np.ndarray
    handedness: int


@dataclass(frozen=True)
class JointMotionSeries:
    """Per-joint revolute screw contributions to the distal endpoint."""

    joint_ids: tuple[str, ...]
    axis_points_m: np.ndarray
    angular_velocity_rad_s: np.ndarray
    contribution_velocity_m_s: np.ndarray
    endpoint_velocity_m_s: np.ndarray
    reconstruction_residual_m_s: np.ndarray


#: Scalar/container types that must never be coerced to real numbers.
_FORBIDDEN_TYPES: tuple[type[object], ...] = (
    bool,
    np.bool_,
    complex,
    np.complexfloating,
    str,
    bytes,
    bytearray,
    memoryview,
)


def _is_forbidden(item: object) -> bool:
    """Return whether ``item`` is a type that must not coerce to a float."""
    return isinstance(item, _FORBIDDEN_TYPES)


def _as_float_array(value: object, name: str) -> np.ndarray:
    """Return ``value`` as a float array, refusing coerced wrong-type input.

    Bools, complex numbers, strings and object arrays are rejected rather
    than silently converted (``True`` would become ``1.0`` and ``"1.0"``
    would parse), and int-to-float overflow becomes a precondition error
    instead of leaking ``OverflowError``.
    """
    require(
        not isinstance(value, (str, bytes, bytearray, memoryview)),
        f"{name} must be a real numeric array",
        type(value).__name__,
    )
    if isinstance(value, (list, tuple)):
        ancestors: set[int] = set()
        stack: list[tuple[object, bool]] = [(value, False)]
        while stack:
            item, exiting = stack.pop()
            if exiting:
                ancestors.discard(id(item))
                continue
            if isinstance(item, (list, tuple)):
                require(
                    id(item) not in ancestors,
                    f"{name} must not contain a cyclic container",
                    type(item).__name__,
                )
                ancestors.add(id(item))
                stack.append((item, True))
                stack.extend((child, False) for child in reversed(item))
            else:
                require(
                    not _is_forbidden(item),
                    f"{name} must not contain bool, complex or string values",
                    type(item).__name__,
                )
    try:
        probe = np.asarray(value, dtype=object)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PreconditionError(f"{name} must be a real numeric array") from exc
    require(
        not any(_is_forbidden(item) for item in probe.ravel()),
        f"{name} must not contain bool, complex or string values",
        probe.dtype,
    )
    try:
        raw = np.asarray(value)
        array = raw.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PreconditionError(f"{name} must be a real numeric array") from exc
    require(
        raw.dtype.kind in "fiu",
        f"{name} must be a real numeric array",
        raw.dtype,
    )
    return np.asarray(array, dtype=float)


def _finite_real(value: object, name: str) -> float:
    """Return ``value`` as a finite-checked real scalar without coercion."""
    require(
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_)),
        f"{name} must be a real number",
        type(value).__name__,
    )
    try:
        number = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise PreconditionError(f"{name} must be a real number") from exc
    require(math.isfinite(number), f"{name} must be finite", value)
    return number


def _vector3(value: np.ndarray, name: str) -> np.ndarray:
    """Return a finite three-vector after enforcing the public contract."""
    vector = _as_float_array(value, name)
    require(vector.shape == (3,), f"{name} must have shape (3,)", vector.shape)
    require(bool(np.all(np.isfinite(vector))), f"{name} must be finite", vector)
    return vector


def _finite_motion(
    omega: np.ndarray, velocity: np.ndarray, reference: np.ndarray
) -> ScrewMotion:
    """Decompose a nonzero-angular-velocity reference-point twist."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rate_squared = float(omega @ omega)
        rate = math.sqrt(rate_squared) if math.isfinite(rate_squared) else math.inf
        direction = omega / rate
        pitch = float(omega @ velocity / rate_squared)
        axis_point = reference + np.cross(omega, velocity) / rate_squared
        axial = pitch * omega
        orbital = velocity - axial
        radius = float(np.linalg.norm(reference - axis_point))
        residual = float(np.linalg.norm(orbital + axial - velocity))
    ensure(
        residual <= RECONSTRUCTION_TOLERANCE_M_S,
        "screw components must reconstruct velocity",
        residual,
    )
    finite = (
        math.isfinite(pitch)
        and math.isfinite(rate)
        and math.isfinite(pitch * rate)
        and math.isfinite(radius)
        and bool(np.all(np.isfinite(direction)))
        and bool(np.all(np.isfinite(axis_point)))
        and bool(np.all(np.isfinite(orbital)))
        and bool(np.all(np.isfinite(axial)))
    )
    ensure(
        finite,
        "finite screw quantities must be finite (twist magnitude overflows float64)",
        (pitch, rate, radius),
    )
    return ScrewMotion(
        MotionKind.FINITE,
        reference,
        velocity,
        omega,
        direction,
        axis_point,
        pitch,
        rate,
        pitch * rate,
        radius,
        orbital,
        axial,
        residual,
    )


def analyze_twist(twist: np.ndarray, reference_point_m: np.ndarray) -> ScrewMotion:
    """Decompose ``[omega, velocity_at_reference]`` into screw motion.

    Pure translation has its screw axis at infinity and stationary motion has
    no axis.  Both therefore return ``axis_point_m=None`` rather than inventing
    finite display geometry.
    """
    values = _as_float_array(twist, "twist")
    require(values.shape == (6,), "twist must have shape (6,)", values.shape)
    require(bool(np.all(np.isfinite(values))), "twist must be finite", values)
    reference = _vector3(reference_point_m, "reference_point_m")
    omega, velocity = values[:3], values[3:]
    with np.errstate(over="ignore", invalid="ignore"):
        omega_norm = float(np.linalg.norm(omega))
        velocity_norm = float(np.linalg.norm(velocity))
    if omega_norm > _MOTION_EPS:
        return _finite_motion(omega, velocity, reference)
    speed = velocity_norm
    kind = MotionKind.TRANSLATION if speed > _MOTION_EPS else MotionKind.STATIONARY
    ensure(math.isfinite(speed), "motion speed must be finite (overflow)", speed)
    direction = velocity / speed if speed > _MOTION_EPS else np.zeros(3)
    return ScrewMotion(
        kind,
        reference,
        velocity,
        omega,
        direction,
        None,
        None,
        0.0,
        speed if kind is MotionKind.TRANSLATION else 0.0,
        None,
        np.zeros(3),
        velocity.copy(),
        0.0,
    )


def _unit_direction(value: np.ndarray, name: str) -> np.ndarray:
    """Return a validated unit direction for a signed projection."""
    direction = _vector3(value, name)
    magnitude = float(np.linalg.norm(direction))
    require(magnitude > _MOTION_EPS, f"{name} must be nonzero", direction)
    unit: np.ndarray = direction / magnitude
    return unit


def _require_finite_motion(motion: object) -> ScrewMotion:
    """Return ``motion`` after proving it is a finite ScrewMotion record."""
    require(isinstance(motion, ScrewMotion), "motion must be a ScrewMotion")
    motion = cast(ScrewMotion, motion)
    require(
        isinstance(motion.kind, MotionKind),
        "motion.kind must be a MotionKind",
        type(motion.kind).__name__,
    )
    for field_name in (
        "reference_point_m",
        "reference_velocity_m_s",
        "angular_velocity_rad_s",
        "axis_direction",
        "orbital_velocity_m_s",
        "axial_velocity_m_s",
    ):
        _vector3(getattr(motion, field_name), field_name)
    if motion.axis_point_m is not None:
        _vector3(motion.axis_point_m, "axis_point_m")
    for field_name in (
        "angular_rate_rad_s",
        "axial_speed_m_s",
        "reconstruction_residual_m_s",
    ):
        _finite_real(getattr(motion, field_name), field_name)
    for field_name in ("pitch_m_rad", "radius_m"):
        optional = getattr(motion, field_name)
        if optional is not None:
            _finite_real(optional, field_name)
    return motion


def project_motion(
    motion: ScrewMotion,
    directions: Mapping[str, np.ndarray] | None = None,
) -> dict[str, MotionProjection]:
    """Project total, orbital, and axial velocity onto named directions."""
    _require_finite_motion(motion)
    require(
        directions is None or isinstance(directions, Mapping),
        "directions must be a mapping of names to unit directions",
        type(directions).__name__,
    )
    selected = directions or _DEFAULT_DIRECTIONS
    result: dict[str, MotionProjection] = {}
    for name, raw_direction in selected.items():
        require(
            isinstance(name, str) and bool(name.strip()),
            "projection names must be nonempty strings",
            name,
        )
        direction = _unit_direction(raw_direction, f"direction[{name}]")
        result[name] = MotionProjection(
            direction,
            float(motion.reference_velocity_m_s @ direction),
            float(motion.orbital_velocity_m_s @ direction),
            float(motion.axial_velocity_m_s @ direction),
        )
    return result


def _orthogonal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic right-handed basis normal to ``axis``."""
    seed = np.eye(3)[int(np.argmin(np.abs(axis)))]
    first = np.cross(axis, seed)
    first /= np.linalg.norm(first)
    return first, np.cross(axis, first)


def _dominant_sign(vector: np.ndarray) -> int:
    """Encode angular direction independently of floating-point near-zero noise."""
    value = float(vector[int(np.argmax(np.abs(vector)))])
    return 1 if value >= 0.0 else -1


def build_screw_glyph(motion: ScrewMotion, scene_extent_m: float) -> ScrewGlyph | None:
    """Build bounded axis, helix, and reference-radius geometry.

    Axis length grows monotonically with angular rate but is capped by the
    current swing-scale extent, preventing extreme rates or pitch from changing
    plot bounds.  Helix handedness follows the dominant signed angular component.
    """
    _require_finite_motion(motion)
    extent = _finite_real(scene_extent_m, "scene_extent_m")
    require(extent > 0.0, "scene_extent_m must be > 0", scene_extent_m)
    scene_extent_m = extent
    if motion.kind is not MotionKind.FINITE or motion.axis_point_m is None:
        return None
    growth = 0.55 + 0.35 * math.tanh(motion.angular_rate_rad_s / 10.0)
    half_length = scene_extent_m * growth
    axis = motion.axis_direction
    point = motion.axis_point_m
    axis_line = np.vstack([point - half_length * axis, point + half_length * axis])
    first, second = _orthogonal_basis(axis)
    handedness = _dominant_sign(motion.angular_velocity_rad_s)
    phase = np.linspace(-2.0 * math.pi, 2.0 * math.pi, _GLYPH_POINTS)
    axial = np.linspace(-0.82 * half_length, 0.82 * half_length, _GLYPH_POINTS)
    radius = scene_extent_m * 0.055
    helix = (
        point
        + np.outer(axial, axis)
        + radius * np.outer(np.cos(phase), first)
        + handedness * radius * np.outer(np.sin(phase), second)
    )
    radius_line = np.vstack([point, motion.reference_point_m])
    return ScrewGlyph(axis_line, helix, radius_line, handedness)


def _joint_inputs(
    times_s: np.ndarray, joint_positions_m: np.ndarray, joint_ids: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Validate and normalize sampled articulated geometry."""
    require(
        not isinstance(joint_ids, (str, bytes)),
        "joint_ids must be a sequence of names, not a bare string",
        type(joint_ids).__name__,
    )
    try:
        ids = tuple(joint_ids)
    except TypeError as exc:
        raise PreconditionError("joint_ids must be a sequence of names") from exc
    require(
        all(isinstance(joint_id, str) and bool(joint_id.strip()) for joint_id in ids),
        "joint_ids must be nonempty strings",
        ids,
    )
    require(len(set(ids)) == len(ids), "joint_ids must be unique")
    times = _as_float_array(times_s, "times_s")
    points = _as_float_array(joint_positions_m, "joint_positions_m")
    require(times.ndim == 1 and len(times) >= 3, "times_s must contain >= 3 samples")
    require(bool(np.all(np.isfinite(times))), "times_s must be finite")
    require(bool(np.all(np.diff(times) > 0.0)), "times_s must be strictly increasing")
    require(
        points.shape == (len(times), len(ids) + 1, 3),
        "joint_positions_m must have shape (N, len(joint_ids)+1, 3)",
        points.shape,
    )
    require(bool(np.all(np.isfinite(points))), "joint_positions_m must be finite")
    return times, points, ids


def analyze_joint_motion(
    times_s: np.ndarray,
    joint_positions_m: np.ndarray,
    joint_ids: tuple[str, ...],
) -> JointMotionSeries:
    """Reconstruct planar revolute-joint contributions from sampled link geometry.

    Each joint's angular velocity is the relative angular velocity between its
    distal and proximal links.  Contributions are evaluated at the distal
    endpoint.  The returned residual quantifies disagreement with the numerical
    derivative of that endpoint and must remain visible to consumers.
    """
    times, points, ids = _joint_inputs(times_s, joint_positions_m, joint_ids)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        segments = points[:, 1:, :] - points[:, :-1, :]
        segment_rates = np.gradient(segments, times, axis=0, edge_order=2)
        lengths_squared = np.einsum("nji,nji->nj", segments, segments)
        ensure(
            bool(np.all(np.isfinite(segments)))
            and bool(np.all(np.isfinite(segment_rates)))
            and bool(np.all(np.isfinite(lengths_squared))),
            "joint segment quantities must be finite (magnitude overflows float64)",
            lengths_squared,
        )
        require(bool(np.all(lengths_squared > _MOTION_EPS)), "segments must be nonzero")
        absolute_omega = np.cross(segments, segment_rates) / lengths_squared[..., None]
        relative_omega = absolute_omega.copy()
        relative_omega[:, 1:, :] -= absolute_omega[:, :-1, :]
        endpoint = points[:, -1, :]
        arms = endpoint[:, None, :] - points[:, :-1, :]
        contributions = np.cross(relative_omega, arms)
        endpoint_velocity = np.gradient(endpoint, times, axis=0, edge_order=2)
        residual = np.linalg.norm(contributions.sum(axis=1) - endpoint_velocity, axis=1)
    ensure(
        bool(np.all(np.isfinite(relative_omega)))
        and bool(np.all(np.isfinite(contributions)))
        and bool(np.all(np.isfinite(endpoint_velocity)))
        and bool(np.all(np.isfinite(residual))),
        "joint motion quantities must be finite (magnitude overflows float64)",
        residual,
    )
    return JointMotionSeries(
        ids,
        points[:, :-1, :].copy(),
        relative_omega,
        contributions,
        endpoint_velocity,
        residual,
    )

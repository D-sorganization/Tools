"""Moving-ISA explainer contract: COM-relative screw axis, axodes, UI gate.

Refs #6391 (Child #6393 Step 3-4). The screw decomposition is the landed
reference kernel's, not a second one: :func:`evaluate_moving_isa_explainer` maps
:func:`rate_of_closure.screw_axis_kernel_ref.analyze_com_twist_checked` into the
explainer's presentation fields, and :func:`classify_endpoint_curve` maps
:func:`rate_of_closure.screw_axis_kernel_ref.analyze_body_point_path`, so the
thresholds, the guards, the ``curtate``/``cycloid``/``prolate`` vocabulary and
the axode names are the kernel's. The viewport audit gate lives in
``moving_isa_viewport_contract``. Pure stdlib; explicit checks keep behaviour
identical under ``python -O`` (no bare asserts).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeVar, cast

from ..screw_axis_kernel_contract import (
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
    _require_vec3,
)
from ..screw_axis_kernel_ref import (
    ThresholdConfig,
    analyze_body_point_path,
    analyze_com_twist_checked,
)

ScrewStateKind = Literal["screw", "pure-translation", "at-rest"]
EndpointCurveKind = Literal[
    "helix", "cycloid", "curtate", "prolate", "straight-line", "point"
]

AMBER_THREAD_LABEL: Final[str] = (
    "Path this point would follow if the current screw stayed fixed"
)
COM_REFERENCE_LABEL: Final[str] = REFERENCE_LABEL
PITCH_UNIT: Final[str] = "m/rad"
LEAD_UNIT: Final[str] = "m/turn"
_DEFAULT_EPS: Final[float] = 1e-12
_MAX_STEPS: Final[int] = 10_000
_F = TypeVar("_F", bound=Callable[..., object])


class MovingIsaContractError(ValueError):
    """Contract violation with a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


def _require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise MovingIsaContractError(code, message)


def _typed_contract(fn: _F) -> _F:
    """Restate the kernel's typed errors as this module's, at the boundary."""

    @functools.wraps(fn)
    def wrapper(*args: object, **kwargs: object) -> object:
        try:
            return fn(*args, **kwargs)
        except ScrewKernelContractError as exc:
            raise MovingIsaContractError(exc.code, str(exc)) from exc

    return cast(_F, wrapper)


def _require_steps(value: object) -> int:
    _require(not isinstance(value, bool), "INVALID_TYPE", "n_steps must not be bool")
    _require(isinstance(value, int), "INVALID_TYPE", "n_steps must be int")
    steps = cast(int, value)
    _require(
        1 <= steps <= _MAX_STEPS,
        "OUT_OF_RANGE",
        f"n_steps must be in [1, {_MAX_STEPS}]",
    )
    return steps


def _scale(a: Vec3, f: float) -> Vec3:
    return _cv([x * f for x in a])


def _add(a: Vec3, b: Vec3) -> Vec3:
    return _cv([x + y for x, y in zip(a, b, strict=True)])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return _add(a, _scale(b, -1.0))


def _rodrigues(axis_hat: Vec3, theta: float, vec: Vec3) -> Vec3:
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    along = _scale(axis_hat, _dot(axis_hat, vec) * (1.0 - cos_t))
    return _add(_add(_scale(vec, cos_t), _scale(_cross(axis_hat, vec), sin_t)), along)


def _require_finite_point(point: Vec3) -> Vec3:
    _require(
        all(math.isfinite(c) for c in point),
        "NON_FINITE",
        "trajectory point overflows float64",
    )
    return point


@dataclass(frozen=True, slots=True)
class KinematicsTaxonomy:
    """ISA (velocity / Mozzi) vs FHA (displacement / Chasles) separation."""

    isa_quantity: Literal["velocity"] = "velocity"
    isa_attribution: Literal["Mozzi"] = "Mozzi"
    fha_quantity: Literal["displacement"] = "displacement"
    fha_attribution: Literal["Chasles"] = "Chasles"


@dataclass(frozen=True, slots=True)
class MovingAxisKinematics:
    """Axode description under constant omega and straight-line COM motion."""

    axis_translation_vel_m_s: Vec3
    axial_slip_vel_m_s: Vec3
    fixed_axode_kind: Literal["planar"]
    moving_axode_kind: Literal["cylindrical"]
    moving_axode_radius_m: float
    body_point_curve_kind: str


@dataclass(frozen=True, slots=True)
class MovingIsaResult:
    kind: ScrewStateKind
    reference_label: str
    taxonomy: KinematicsTaxonomy
    axis_hat: Vec3 | None
    p_perp_from_cm_m: Vec3
    offset_d_m: float
    pitch_m_per_rad: float | None
    lead_m_per_turn: float | None
    pitch_unit: Literal["m/rad"]
    lead_unit: Literal["m/turn"]
    alpha_deg: float | None
    moving_axis: MovingAxisKinematics | None


@dataclass(frozen=True, slots=True)
class ThrowPreset:
    name: str
    omega_rad_s: Vec3
    v_cm_m_s: Vec3


@dataclass(frozen=True, slots=True)
class ExplainerTrajectoryBundle:
    real_tracer_first: bool
    amber_thread_optional: bool
    amber_thread_label: str
    real_points_m: tuple[Vec3, ...]
    frozen_screw_points_m: tuple[Vec3, ...]


# Approved scripted throws (owner decision 2026-12-20) exactly as the landed
# kernel fixture stores them: unit spin about +z, COM offset d, axial slip.
# test_ac03 pins these against screw_axis_kernel_v1.json, so no rounded second
# source of truth can drift from the kernel.
_PRESETS: Final[dict[str, ThrowPreset]] = {
    "football": ThrowPreset(
        "football", (0.0, 0.0, 1.0), (0.0443, 0.0, 0.3153983103020038)
    ),
    "frisbee": ThrowPreset(
        "frisbee", (0.0, 0.0, 1.0), (0.2018, 0.0, 0.01765188223404014)
    ),
}


def get_throw_preset(name: str) -> ThrowPreset:
    _require(
        isinstance(name, str) and not isinstance(name, bool),
        "INVALID_TYPE",
        "name must be str",
    )
    key = name.strip().lower()
    _require(key in _PRESETS, "UNKNOWN_PRESET", f"unknown throw preset: {name!r}")
    return _PRESETS[key]


def _validate_epsilons(
    length_scale_m: object, eps_omega_abs: object, eps_v_abs: object, eps_rel: object
) -> tuple[float, float, float, float]:
    length = _require_f64("length_scale_m", length_scale_m)
    ew = _require_f64("eps_omega_abs", eps_omega_abs)
    ev = _require_f64("eps_v_abs", eps_v_abs)
    er = _require_f64("eps_rel", eps_rel)
    _require(length > 0.0, "OUT_OF_RANGE", "length_scale_m must be > 0")
    _require(ew > 0.0, "OUT_OF_RANGE", "eps_omega_abs must be > 0")
    _require(ev > 0.0, "OUT_OF_RANGE", "eps_v_abs must be > 0")
    _require(0.0 <= er < 1.0, "OUT_OF_RANGE", "eps_rel must be in [0, 1)")
    return length, ew, ev, er


def _thresholds(
    length: float, eps_omega_abs: float, eps_v_abs: float, eps_rel: float
) -> ThresholdConfig:
    return ThresholdConfig(
        length_scale_m=length,
        eps_omega_abs=eps_omega_abs,
        eps_v_abs=eps_v_abs,
        eps_rel=eps_rel,
    )


def _taxonomy(twist: ComTwistResult) -> KinematicsTaxonomy:
    return KinematicsTaxonomy(
        cast(Literal["velocity"], twist.isa_basis[0]),
        cast(Literal["Mozzi"], twist.isa_basis[1]),
        cast(Literal["displacement"], twist.fha_basis[0]),
        cast(Literal["Chasles"], twist.fha_basis[1]),
    )


@_typed_contract
def evaluate_moving_isa_explainer(
    omega_rad_s: Sequence[float],
    v_cm_m_s: Sequence[float],
    *,
    length_scale_m: float = 1.0,
    eps_omega_abs: float = _DEFAULT_EPS,
    eps_v_abs: float = _DEFAULT_EPS,
    eps_rel: float = _DEFAULT_EPS,
) -> MovingIsaResult:
    """Present the kernel's COM-relative twist for the explainer.

    The three-state discrimination, axis offset, pitch, lead and axode names
    all come from :func:`analyze_com_twist_checked`; this adds only the
    presentation fields. ``alpha_deg`` is the angle between ``omega`` and
    ``v_cm``, ``None`` when it is undefined.
    """
    omega = _require_vec3("omega_rad_s", omega_rad_s)
    v_cm = _require_vec3("v_cm_m_s", v_cm_m_s)
    length, ew_abs, ev_abs, er = _validate_epsilons(
        length_scale_m, eps_omega_abs, eps_v_abs, eps_rel
    )
    twist = analyze_com_twist_checked(
        omega, v_cm, thresholds=_thresholds(length, ew_abs, ev_abs, er)
    )
    w_norm, v_norm = _norm(omega), _norm(v_cm)
    alpha_deg: float | None = None
    if twist.kind == "screw" and v_norm > 0.0:
        # Unit vectors, so the dot cannot overflow before it is clamped.
        cos_a = _dot(_scale(omega, 1.0 / w_norm), _scale(v_cm, 1.0 / v_norm))
        alpha_deg = _canon(math.degrees(math.acos(max(-1.0, min(1.0, cos_a)))))
    moving: MovingAxisKinematics | None = None
    if twist.kind == "screw":
        moving = MovingAxisKinematics(
            twist.axis_translation_v_perp_m_s,
            twist.v_parallel_m_s,
            cast(Literal["planar"], twist.fixed_axode),
            cast(Literal["cylindrical"], twist.moving_axode),
            _canon(twist.moving_axode_radius_m),
            twist.body_point_curve,
        )
    return MovingIsaResult(
        cast(ScrewStateKind, twist.kind),
        twist.reference_label,
        _taxonomy(twist),
        twist.axis_hat if twist.kind == "screw" else None,
        twist.offset_from_com_m,
        twist.offset_d_m,
        twist.pitch_m_per_rad,
        twist.lead_m_per_turn,
        cast(Literal["m/rad"], twist.pitch_unit),
        cast(Literal["m/turn"], twist.lead_unit),
        alpha_deg,
        moving,
    )


@_typed_contract
def classify_endpoint_curve(
    omega_rad_s: Sequence[float],
    v_cm_m_s: Sequence[float],
    r0_from_cm_m: Sequence[float],
    *,
    tol: float = 1e-9,
) -> EndpointCurveKind:
    """Name the trochoid family of a body point under the translating axis.

    ``tol`` is the relative band on the dimensionless ratio ``r/d``, matching
    :func:`analyze_body_point_path`: the label is scale-invariant, so the same
    ratio at any physical size reads the same.
    """
    omega = _require_vec3("omega_rad_s", omega_rad_s)
    v_cm = _require_vec3("v_cm_m_s", v_cm_m_s)
    r0 = _require_vec3("r0_from_cm_m", r0_from_cm_m)
    tol_v = _require_f64("tol", tol)
    _require(tol_v > 0.0, "OUT_OF_RANGE", "tol must be > 0")
    thresholds = _thresholds(1.0, _DEFAULT_EPS, _DEFAULT_EPS, tol_v)
    twist = analyze_com_twist_checked(omega, v_cm, thresholds=thresholds)
    axis = twist.axis_hat
    radius = _norm(_sub(r0, _scale(axis, _dot(axis, r0))))
    path = analyze_body_point_path(twist, radius, thresholds)
    return cast(EndpointCurveKind, path.curve)


@_typed_contract
def sample_explainer_trajectories(
    omega_rad_s: Sequence[float],
    v_cm_m_s: Sequence[float],
    r0_from_cm_m: Sequence[float],
    *,
    dt_s: float,
    n_steps: int,
    r_cm0_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> ExplainerTrajectoryBundle:
    """Sample the real tracer and the frozen-screw amber thread.

    The real point is the material point under the constant twist,
    ``r_cm0 + v_cm t + Rot(axis, omega t) r0``; the frozen path keeps the same
    screw anchored at its instantaneous axis. Every sampled point is finite or
    the call refuses.
    """
    omega = _require_vec3("omega_rad_s", omega_rad_s)
    v_cm = _require_vec3("v_cm_m_s", v_cm_m_s)
    r0 = _require_vec3("r0_from_cm_m", r0_from_cm_m)
    r_cm0 = _require_vec3("r_cm0_m", r_cm0_m)
    dt = _require_f64("dt_s", dt_s)
    _require(dt > 0.0, "OUT_OF_RANGE", "dt_s must be > 0")
    steps = _require_steps(n_steps)
    result = evaluate_moving_isa_explainer(omega, v_cm)
    x0 = _add(r_cm0, r0)
    w_norm = _norm(omega)
    real: list[Vec3] = []
    frozen: list[Vec3] = []
    for i in range(steps + 1):
        t = i * dt
        theta = w_norm * t
        _require(math.isfinite(theta), "NON_FINITE", "swept angle overflows float64")
        if result.kind == "screw" and result.axis_hat is not None:
            axis_hat = result.axis_hat
            real.append(
                _require_finite_point(
                    _add(_add(r_cm0, _scale(v_cm, t)), _rodrigues(axis_hat, theta, r0))
                )
            )
            anchor = _add(r_cm0, result.p_perp_from_cm_m)
            rel = _sub(x0, anchor)
            rel_par = _scale(axis_hat, _dot(axis_hat, rel))
            rel_perp = _sub(rel, rel_par)
            pitch = (
                result.pitch_m_per_rad if result.pitch_m_per_rad is not None else 0.0
            )
            frozen.append(
                _require_finite_point(
                    _add(
                        _add(
                            anchor,
                            _scale(axis_hat, _dot(axis_hat, rel) + pitch * theta),
                        ),
                        _rodrigues(axis_hat, theta, rel_perp),
                    )
                )
            )
        elif result.kind == "pure-translation":
            point = _require_finite_point(_add(x0, _scale(v_cm, t)))
            real.append(point)
            frozen.append(point)
        else:
            real.append(x0)
            frozen.append(x0)
    return ExplainerTrajectoryBundle(
        True, True, AMBER_THREAD_LABEL, tuple(real), tuple(frozen)
    )

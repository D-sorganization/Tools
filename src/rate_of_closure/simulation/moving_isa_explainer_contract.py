"""Moving-ISA explainer contract: COM-relative screw axis, axodes, UI gate.

Refs #6391 (Child #6393 Step 3-4). Pure stdlib; explicit ``_require`` checks
keep behaviour identical under ``python -O`` (no bare asserts).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

Vec3 = tuple[float, float, float]
ScrewStateKind = Literal["screw", "pure-translation", "at-rest"]
EndpointCurveKind = Literal[
    "helix", "cycloid", "curtate-cycloid", "prolate-cycloid", "3d-trochoid"
]

AMBER_THREAD_LABEL: Final[str] = (
    "Path this point would follow if the current screw stayed fixed"
)
COM_REFERENCE_LABEL: Final[str] = "from the COM"
PITCH_UNIT: Final[str] = "m/rad"
LEAD_UNIT: Final[str] = "m/turn"
_MAX_STEPS: Final[int] = 10_000
_CURVE_TOL: Final[float] = 1e-9


class MovingIsaContractError(ValueError):
    """Contract violation with a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


def _require(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise MovingIsaContractError(code, message)


def _canon_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _require_f64(name: str, value: object) -> float:
    _require(not isinstance(value, bool), "INVALID_TYPE", f"{name} must not be bool")
    _require(
        isinstance(value, (int, float)),
        "INVALID_TYPE",
        f"{name} must be a real number",
    )
    result = float(cast(float, value))
    _require(math.isfinite(result), "NON_FINITE", f"{name} must be finite")
    return _canon_zero(result)


def _require_vec3(name: str, value: object) -> Vec3:
    _require(
        isinstance(value, Sequence) and not isinstance(value, (str, bytes)),
        "INVALID_VEC3",
        f"{name} must be a length-3 sequence",
    )
    items = list(cast(Sequence[object], value))
    _require(len(items) == 3, "INVALID_VEC3", f"{name} must have length 3")
    vals = tuple(_require_f64(f"{name}[{i}]", v) for i, v in enumerate(items))
    return cast(Vec3, vals)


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


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        _canon_zero(a[1] * b[2] - a[2] * b[1]),
        _canon_zero(a[2] * b[0] - a[0] * b[2]),
        _canon_zero(a[0] * b[1] - a[1] * b[0]),
    )


def _norm(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _scale(a: Vec3, f: float) -> Vec3:
    return tuple(_canon_zero(x * f) for x in a)  # type: ignore[return-value]


def _add(a: Vec3, b: Vec3) -> Vec3:
    vals = tuple(_canon_zero(x + y) for x, y in zip(a, b, strict=True))
    return cast(Vec3, vals)


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return _add(a, _scale(b, -1.0))


def _rodrigues(axis_hat: Vec3, theta: float, vec: Vec3) -> Vec3:
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    along = _scale(axis_hat, _dot(axis_hat, vec) * (1.0 - cos_t))
    rotated = _add(
        _add(_scale(vec, cos_t), _scale(_cross(axis_hat, vec), sin_t)), along
    )
    return tuple(_canon_zero(c) for c in rotated)  # type: ignore[return-value]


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


@dataclass(frozen=True, slots=True)
class ViewportAuditSnapshot:
    width_px: int
    height_px: int
    has_horizontal_overflow: bool
    reference_label: str
    pitch_unit: str
    lead_unit: str
    isa_fha_separated: bool
    real_tracer_first: bool
    amber_thread_optional: bool
    amber_thread_label: str


# Presets pinned to the spec's rounded kinematics (AC-03): with omega along +z,
# h = v_z/|omega| and d = v_x/|omega|. Football: h=0.3154, d=0.0443 m.
# Frisbee: h=0.0177, d=0.2018 m. Both leads match 2*pi*h within 5e-4.
_PRESETS: Final[dict[str, ThrowPreset]] = {
    "football": ThrowPreset("football", (0.0, 0.0, 10.0), (0.443, 0.0, 3.154)),
    "frisbee": ThrowPreset("frisbee", (0.0, 0.0, 5.0), (1.009, 0.0, 0.0885)),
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


def _curve_kind(
    vp: float, vq: float, vm: float, rp: float | None, d: float, tol: float
) -> str:
    scale = max(1.0, vm)
    if vp <= tol * scale:
        return "helix"
    if vq <= tol * scale:
        if rp is None:
            return "cycloid"
        if abs(rp - d) <= tol * max(1.0, d):
            return "cycloid"
        return "curtate-cycloid" if rp < d else "prolate-cycloid"
    return "3d-trochoid"


def _make_result(
    kind: ScrewStateKind,
    axis: Vec3 | None,
    p_perp: Vec3,
    d: float,
    pitch: float | None,
    lead: float | None,
    alpha: float | None,
    moving: MovingAxisKinematics | None,
) -> MovingIsaResult:
    return MovingIsaResult(
        kind,
        COM_REFERENCE_LABEL,
        KinematicsTaxonomy(),
        axis,
        p_perp,
        d,
        pitch,
        lead,
        "m/rad",
        "m/turn",
        alpha,
        moving,
    )


def evaluate_moving_isa_explainer(
    omega_rad_s: Sequence[float],
    v_cm_m_s: Sequence[float],
    *,
    length_scale_m: float = 1.0,
    eps_omega_abs: float = 1e-12,
    eps_v_abs: float = 1e-12,
    eps_rel: float = 1e-12,
) -> MovingIsaResult:
    omega = _require_vec3("omega_rad_s", omega_rad_s)
    v_cm = _require_vec3("v_cm_m_s", v_cm_m_s)
    length, ew_abs, ev_abs, er = _validate_epsilons(
        length_scale_m, eps_omega_abs, eps_v_abs, eps_rel
    )
    w_norm = _norm(omega)
    v_norm = _norm(v_cm)
    eps_w = max(ew_abs, er * v_norm / length)
    eps_v = max(ev_abs, er * length * w_norm)
    zero: Vec3 = (0.0, 0.0, 0.0)
    if w_norm <= eps_w:
        kind: ScrewStateKind = "at-rest" if v_norm <= eps_v else "pure-translation"
        return _make_result(kind, None, zero, 0.0, None, None, None, None)
    axis_hat = _scale(omega, 1.0 / w_norm)
    w2 = w_norm * w_norm
    p_perp = _scale(_cross(omega, v_cm), 1.0 / w2)
    offset_d = _norm(p_perp)
    pitch = _canon_zero(_dot(omega, v_cm) / w2)
    lead = _canon_zero(2.0 * math.pi * pitch)
    v_par = _scale(axis_hat, _dot(axis_hat, v_cm))
    v_perp = _sub(v_cm, v_par)
    alpha_deg: float | None = None
    if v_norm > eps_v:
        cos_a = max(-1.0, min(1.0, _dot(omega, v_cm) / (w_norm * v_norm)))
        alpha_deg = _canon_zero(math.degrees(math.acos(cos_a)))
    curve = _curve_kind(_norm(v_perp), _norm(v_par), v_norm, None, offset_d, _CURVE_TOL)
    moving = MovingAxisKinematics(
        v_perp, v_par, "planar", "cylindrical", _canon_zero(offset_d), curve
    )
    return _make_result(
        "screw", axis_hat, p_perp, _canon_zero(offset_d), pitch, lead, alpha_deg, moving
    )


def classify_endpoint_curve(
    omega_rad_s: Sequence[float],
    v_cm_m_s: Sequence[float],
    r0_from_cm_m: Sequence[float],
    *,
    tol: float = 1e-9,
) -> EndpointCurveKind:
    omega = _require_vec3("omega_rad_s", omega_rad_s)
    v_cm = _require_vec3("v_cm_m_s", v_cm_m_s)
    r0 = _require_vec3("r0_from_cm_m", r0_from_cm_m)
    tol_v = _require_f64("tol", tol)
    _require(tol_v > 0.0, "OUT_OF_RANGE", "tol must be > 0")
    w_norm = _norm(omega)
    _require(
        w_norm > 0.0, "OUT_OF_RANGE", "omega must be non-zero for curve classification"
    )
    axis_hat = _scale(omega, 1.0 / w_norm)
    v_par_mag = abs(_dot(axis_hat, v_cm))
    v_perp = _sub(v_cm, _scale(axis_hat, _dot(axis_hat, v_cm)))
    r_perp_vec = _sub(r0, _scale(axis_hat, _dot(axis_hat, r0)))
    p_perp = _scale(_cross(omega, v_cm), 1.0 / (w_norm * w_norm))
    kind = _curve_kind(
        _norm(v_perp), v_par_mag, _norm(v_cm), _norm(r_perp_vec), _norm(p_perp), tol_v
    )
    return kind  # type: ignore[return-value]


def sample_explainer_trajectories(
    omega_rad_s: Sequence[float],
    v_cm_m_s: Sequence[float],
    r0_from_cm_m: Sequence[float],
    *,
    dt_s: float,
    n_steps: int,
    r_cm0_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> ExplainerTrajectoryBundle:
    omega = _require_vec3("omega_rad_s", omega_rad_s)
    v_cm = _require_vec3("v_cm_m_s", v_cm_m_s)
    r0 = _require_vec3("r0_from_cm_m", r0_from_cm_m)
    r_cm0 = _require_vec3("r_cm0_m", r_cm0_m)
    dt = _require_f64("dt_s", dt_s)
    _require(dt > 0.0, "OUT_OF_RANGE", "dt_s must be > 0")
    steps = _require_steps(n_steps)
    result = evaluate_moving_isa_explainer(omega, v_cm)
    x0 = _add(r_cm0, r0)
    real: list[Vec3] = []
    frozen: list[Vec3] = []
    w_norm = _norm(omega)
    for i in range(steps + 1):
        t = i * dt
        if result.kind == "screw" and result.axis_hat is not None:
            axis_hat = result.axis_hat
            theta = w_norm * t
            real.append(
                _add(_add(r_cm0, _scale(v_cm, t)), _rodrigues(axis_hat, theta, r0))
            )
            anchor = _add(r_cm0, result.p_perp_from_cm_m)
            rel = _sub(x0, anchor)
            rel_par = _scale(axis_hat, _dot(axis_hat, rel))
            rel_perp = _sub(rel, rel_par)
            pitch = (
                result.pitch_m_per_rad if result.pitch_m_per_rad is not None else 0.0
            )
            frozen.append(
                _add(
                    _add(anchor, _scale(axis_hat, _dot(axis_hat, rel) + pitch * theta)),
                    _rodrigues(axis_hat, theta, rel_perp),
                )
            )
        elif result.kind == "pure-translation":
            point = _add(x0, _scale(v_cm, t))
            real.append(point)
            frozen.append(point)
        else:
            real.append(x0)
            frozen.append(x0)
    return ExplainerTrajectoryBundle(
        True, True, AMBER_THREAD_LABEL, tuple(real), tuple(frozen)
    )


def _check_snapshot(
    name: str, snap: ViewportAuditSnapshot, *, is_desktop: bool
) -> None:
    _require(
        isinstance(snap, ViewportAuditSnapshot),
        "INVALID_SNAPSHOT",
        f"{name} must be a ViewportAuditSnapshot",
    )
    for field in ("width_px", "height_px"):
        val = getattr(snap, field)
        _require(
            isinstance(val, int) and not isinstance(val, bool) and val > 0,
            "OUT_OF_RANGE",
            f"{name}.{field} must be a positive int",
        )
    size_ok = (
        snap.width_px >= 1280
        if is_desktop
        else ((snap.width_px, snap.height_px) == (390, 844))
    )
    checks = [
        (size_ok, "OUT_OF_RANGE", "viewport size mismatch"),
        (snap.has_horizontal_overflow is False, "OVERFLOW", "horizontal overflow"),
        (snap.reference_label == COM_REFERENCE_LABEL, "UI_CONTRACT", "reference"),
        (snap.pitch_unit == PITCH_UNIT, "UI_CONTRACT", "pitch unit must be m/rad"),
        (snap.lead_unit == LEAD_UNIT, "UI_CONTRACT", "lead unit must be m/turn"),
        (snap.isa_fha_separated is True, "UI_CONTRACT", "ISA/FHA separated"),
        (snap.real_tracer_first is True, "UI_CONTRACT", "real tracer first"),
        (snap.amber_thread_optional is True, "UI_CONTRACT", "amber thread optional"),
        (snap.amber_thread_label == AMBER_THREAD_LABEL, "UI_CONTRACT", "amber label"),
    ]
    for cond, code, msg in checks:
        _require(cond, code, f"{name}: {msg}")


def verify_explainer_ui_contract(
    desktop: ViewportAuditSnapshot, mobile: ViewportAuditSnapshot
) -> bool:
    _check_snapshot("desktop", desktop, is_desktop=True)
    _check_snapshot("mobile", mobile, is_desktop=False)
    return True

"""Pure-math screw-axis reference kernel (#6393); -O-safe, mirrors the TS kernel."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

RECONSTRUCTION_TOLERANCE_MPS = 1e-9
REFERENCE_LABEL = "from the COM"
Vec3 = tuple[float, float, float]


class ScrewKernelContractError(ValueError):
    """Contract violation with a stable machine code."""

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
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence) or len(v) != 3:
        raise ScrewKernelContractError("BAD_VEC3", f"{name} must be a 3-sequence")
    vals = [_require_f64(f"{name}[{i}]", c) for i, c in enumerate(v)]
    return (vals[0], vals[1], vals[2])


@dataclass(frozen=True)
class ThresholdConfig:
    """Scale-aware degeneracy thresholds."""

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
    """3-state COM twist decomposition."""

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


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (_canon(a[1] * b[2] - a[2] * b[1]), _canon(a[2] * b[0] - a[0] * b[2]),
            _canon(a[0] * b[1] - a[1] * b[0]))


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _cv(a: Sequence[float]) -> Vec3:
    return (_canon(a[0]), _canon(a[1]), _canon(a[2]))


def _result(kind: str, axis: Vec3, h: float | None, off: Vec3, d: float,
            vpar: Vec3, vperp: Vec3, curve: str) -> ComTwistResult:
    lead = None if h is None else _canon(2 * math.pi * h)
    return ComTwistResult(kind, axis, h, lead, "m/rad", "m/turn", REFERENCE_LABEL,
        off, d, vpar, vperp, "planar", "cylindrical", d, curve)


def analyze_com_twist_checked(
    omega_rad_s: object, v_cm_m_s: object, thresholds: ThresholdConfig | None = None
) -> ComTwistResult:
    """Decompose a COM twist into screw / pure-translation / at-rest."""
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
    zero: Vec3 = (0.0, 0.0, 0.0)
    if w_norm > eps_w:
        h = _dot(omega, v_cm) / (w_norm * w_norm)
        r_perp = _cv([c / (w_norm * w_norm) for c in _cross(omega, v_cm)])
        v_par = _cv([h * c for c in omega])
        v_perp = _cv([v_cm[i] - v_par[i] for i in range(3)])
        d = _canon(_norm(r_perp))
        curve = "3d-trochoid" if d > 0 and _norm(v_perp) > eps_v else "helix"
        return _result("screw", _cv([c / w_norm for c in omega]), _canon(h), r_perp, d,
                       v_par, v_perp, curve)
    if v_norm > eps_v:
        axis = _cv([c / v_norm for c in v_cm])
        return _result("pure-translation", axis, None, zero, 0.0, zero,
                       _cv(v_cm), "straight-line")
    return _result("at-rest", zero, None, zero, 0.0, zero, zero, "point")


def validate_fixture_payload(obj: object, max_depth: int = 16) -> None:
    """Iteratively reject cyclic or over-deep payloads."""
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

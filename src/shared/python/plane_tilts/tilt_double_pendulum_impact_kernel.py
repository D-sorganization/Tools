"""Tilt-coupled double-pendulum kernel and impact-map parity (#6383).

Point masses: ``M11=(m1+m2)L1^2``, ``M22=m2 L2^2``, ``M12=m2 L1 L2 cos(d)``,
``g_eff=g cos(gamma)`` (``+0.0`` snap at ``|gamma|=pi/2``). Explicit raises
keep every guard alive under ``python -O``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal

StateVec4 = tuple[float, float, float, float]
StepperKind = Literal["rk4", "symplectic_midpoint"]
ImpactMode = Literal["internal_latch", "distal_stop"]
_MAX_SCALAR, _MAX_DT, _COS_SNAP = 1e150, 0.05, 1e-15
_TILT_TOL, _IMP_TOL, _IMP_ITER = 1e-15, 1e-13, 100
_FLAT_KEYS = frozenset({"m1_kg", "m2_kg", "l1_m", "l2_m", "gamma_deg", "g_m_s2"})
_REQUIRED = ("m1_kg", "m2_kg", "l1_m", "l2_m")


class PlaneTiltKernelError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


class KernelTypeError(PlaneTiltKernelError, TypeError):
    """Wrong scalar/container type at ingress."""


class KernelDomainError(PlaneTiltKernelError):
    """Finite scalar outside its physical domain."""


class KernelStructureError(PlaneTiltKernelError):
    """Nested, cyclic or malformed structured input."""


def _canon(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _scalar(name: str, value: object) -> float:
    if isinstance(value, bool):
        raise KernelTypeError("BOOL_NOT_ALLOWED", f"{name} must not be bool")
    if not isinstance(value, (int, float)):
        raise KernelTypeError("TYPE_NOT_REAL", f"{name} must be a real number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise KernelDomainError("NON_FINITE_OR_OVERFLOW", f"{name} overflows") from exc
    if not math.isfinite(out) or abs(out) > _MAX_SCALAR:
        raise KernelDomainError("NON_FINITE_OR_OVERFLOW", f"{name}={out} invalid")
    return _canon(out)


def _canon_fields(obj: object) -> None:
    for spec in fields(obj):  # type: ignore[arg-type]
        object.__setattr__(obj, spec.name, _scalar(spec.name, getattr(obj, spec.name)))


@dataclass(frozen=True, slots=True)
class TiltPendulumParams:
    m1_kg: float
    m2_kg: float
    l1_m: float
    l2_m: float
    gamma_rad: float = 0.0
    g_m_s2: float = 9.80665

    def __post_init__(self) -> None:
        _canon_fields(self)
        for name in ("m1_kg", "m2_kg", "l1_m", "l2_m", "g_m_s2"):
            if getattr(self, name) <= 0.0:
                raise KernelDomainError("NON_POSITIVE_PARAMETER", f"{name} <= 0")
        if abs(self.gamma_rad) > math.pi / 2 + _TILT_TOL:
            raise KernelDomainError("TILT_OUT_OF_DOMAIN", "|gamma_rad| > pi/2")

    @classmethod
    def from_spec_boundary(cls, raw: Mapping[str, Any]) -> TiltPendulumParams:
        if not isinstance(raw, Mapping):
            raise KernelStructureError("CYCLIC_OR_NESTED_INPUT", "must be a mapping")
        bad = any(
            not isinstance(k, str) or isinstance(v, (Mapping, list, tuple, set))
            for k, v in raw.items()
        )
        if (
            bad
            or any(k not in _FLAT_KEYS for k in raw)
            or any(k not in raw for k in _REQUIRED)
        ):
            raise KernelStructureError("CYCLIC_OR_NESTED_INPUT", "bad spec boundary")
        gamma_deg = _scalar("gamma_deg", raw.get("gamma_deg", 0.0))
        if abs(gamma_deg) > 90.0:
            raise KernelDomainError("TILT_OUT_OF_DOMAIN", "|gamma_deg| > 90")
        gam = _canon(math.radians(gamma_deg))
        return cls(
            raw["m1_kg"],
            raw["m2_kg"],
            raw["l1_m"],
            raw["l2_m"],
            gam,
            raw.get("g_m_s2", 9.80665),
        )


@dataclass(frozen=True, slots=True)
class EnergyDiagnostic:
    kinetic_j: float
    potential_j: float
    total_j: float
    pivot_ang_momentum_nms: float
    g_eff_m_s2: float
    g_lat_m_s2: float
    out_of_plane_moment_nm: float


@dataclass(frozen=True, slots=True)
class ImpactParityResult:
    pre_state: StateVec4
    post_state: StateVec4
    normal_impulse: float
    in_plane_impulse: float
    out_of_plane_impulse: float
    pre_pivot_momentum_nms: float
    post_pivot_momentum_nms: float
    delta_energy_j: float


def _checked_state(state: StateVec4) -> StateVec4:
    if (
        isinstance(state, bool)
        or not isinstance(state, (tuple, list))
        or len(state) != 4
    ):
        raise KernelStructureError("CYCLIC_OR_NESTED_INPUT", "state must be a 4-vector")
    return tuple(_scalar(f"state[{i}]", v) for i, v in enumerate(state))  # type: ignore[return-value]


def _g_eff(p: TiltPendulumParams) -> float:
    cos_g = math.cos(p.gamma_rad)
    return 0.0 if abs(cos_g) <= _COS_SNAP else _canon(p.g_m_s2 * cos_g)


def _mass(p: TiltPendulumParams, d: float) -> tuple[float, float, float]:
    return (
        (p.m1_kg + p.m2_kg) * p.l1_m**2,
        p.m2_kg * p.l1_m * p.l2_m * math.cos(d),
        p.m2_kg * p.l2_m**2,
    )


def _pivot(p: TiltPendulumParams, s: StateVec4) -> float:
    m11, m12, m22 = _mass(p, s[0] - s[1])
    return _canon((m11 + m12) * s[2] + (m12 + m22) * s[3])


def evaluate_rhs(params: TiltPendulumParams, state: StateVec4) -> StateVec4:
    th1, th2, w1, w2 = _checked_state(state)
    m11, m12, m22 = _mass(params, th1 - th2)
    coup = params.m2_kg * params.l1_m * params.l2_m * math.sin(th1 - th2)
    arm1 = (params.m1_kg + params.m2_kg) * params.l1_m
    r1 = -coup * w2**2 - _g_eff(params) * arm1 * math.sin(th1)
    r2 = coup * w1**2 - _g_eff(params) * params.m2_kg * params.l2_m * math.sin(th2)
    det = m11 * m22 - m12**2
    a1, a2 = (m22 * r1 - m12 * r2) / det, (m11 * r2 - m12 * r1) / det
    return (w1, w2, _canon(a1), _canon(a2))


def evaluate_energy(params: TiltPendulumParams, state: StateVec4) -> EnergyDiagnostic:
    s = _checked_state(state)
    m11, m12, m22 = _mass(params, s[0] - s[1])
    kin = 0.5 * (m11 * s[2] ** 2 + 2 * m12 * s[2] * s[3] + m22 * s[3] ** 2)
    arm1 = (params.m1_kg + params.m2_kg) * params.l1_m
    arm2 = params.m2_kg * params.l2_m
    pot = _g_eff(params) * (arm1 * (1 - math.cos(s[0])) + arm2 * (1 - math.cos(s[1])))
    g_lat = _canon(params.g_m_s2 * math.sin(params.gamma_rad))
    tau = _canon(g_lat * (arm1 * math.cos(s[0]) + arm2 * math.cos(s[1])))
    piv, ge = _pivot(params, s), _g_eff(params)
    return EnergyDiagnostic(
        _canon(kin), _canon(pot), _canon(kin + pot), piv, ge, g_lat, tau
    )


def _axpy(y: StateVec4, c: float, k: StateVec4) -> StateVec4:
    return (y[0] + c * k[0], y[1] + c * k[1], y[2] + c * k[2], y[3] + c * k[3])


def _wrap(s: StateVec4) -> StateVec4:
    return (
        _canon(math.remainder(s[0], 2 * math.pi)),
        _canon(math.remainder(s[1], 2 * math.pi)),
        _canon(s[2]),
        _canon(s[3]),
    )


def _ham_rhs(
    p: TiltPendulumParams, th: tuple[float, float], q: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    m11, m12, m22 = _mass(p, th[0] - th[1])
    det = m11 * m22 - m12**2
    w = ((m22 * q[0] - m12 * q[1]) / det, (m11 * q[1] - m12 * q[0]) / det)
    coup = p.m2_kg * p.l1_m * p.l2_m * math.sin(th[0] - th[1])
    arm1, ge = (p.m1_kg + p.m2_kg) * p.l1_m, _g_eff(p)
    pd = (
        _canon(-coup * w[0] * w[1] - ge * arm1 * math.sin(th[0])),
        _canon(coup * w[0] * w[1] - ge * p.m2_kg * p.l2_m * math.sin(th[1])),
    )
    return w, pd


def _symplectic_step(p: TiltPendulumParams, s: StateVec4, dt: float) -> StateVec4:
    m11, m12, m22 = _mass(p, s[0] - s[1])
    p0 = (m11 * s[2] + m12 * s[3], m12 * s[2] + m22 * s[3])
    thm, pm = (s[0], s[1]), p0
    td, pd = _ham_rhs(p, thm, pm)
    thm = (s[0] + dt / 2 * td[0], s[1] + dt / 2 * td[1])
    pm = (p0[0] + dt / 2 * pd[0], p0[1] + dt / 2 * pd[1])
    for _ in range(_IMP_ITER):
        td, pd = _ham_rhs(p, thm, pm)
        nth = (s[0] + dt / 2 * td[0], s[1] + dt / 2 * td[1])
        npm = (p0[0] + dt / 2 * pd[0], p0[1] + dt / 2 * pd[1])
        resid = max(
            abs(nth[0] - thm[0]),
            abs(nth[1] - thm[1]),
            abs(npm[0] - pm[0]),
            abs(npm[1] - pm[1]),
        )
        thm, pm = nth, npm
        if resid <= _IMP_TOL:
            break
    else:
        raise KernelDomainError("NON_FINITE_OR_OVERFLOW", "midpoint no convergence")
    th1, th2 = 2 * thm[0] - s[0], 2 * thm[1] - s[1]
    p1 = (2 * pm[0] - p0[0], 2 * pm[1] - p0[1])
    n11, n12, n22 = _mass(p, th1 - th2)
    det = n11 * n22 - n12**2
    return _wrap(
        (th1, th2, (n22 * p1[0] - n12 * p1[1]) / det, (n11 * p1[1] - n12 * p1[0]) / det)
    )


def step_kernel(
    params: TiltPendulumParams,
    state: StateVec4,
    dt_s: float,
    *,
    method: StepperKind = "rk4",
) -> StateVec4:
    y = _checked_state(state)
    dt = _scalar("dt_s", dt_s)
    if not 0 < dt <= _MAX_DT:
        raise KernelDomainError("NON_POSITIVE_PARAMETER", f"dt_s={dt} not in (0, 0.05]")
    if isinstance(method, bool) or not isinstance(method, str):
        raise KernelTypeError("TYPE_NOT_REAL", "method must be a string")
    if method == "symplectic_midpoint":
        return _symplectic_step(params, y, dt)
    if method != "rk4":
        raise KernelDomainError("NON_POSITIVE_PARAMETER", f"unknown method {method!r}")
    k1 = evaluate_rhs(params, y)
    k2 = evaluate_rhs(params, _axpy(y, dt / 2, k1))
    k3 = evaluate_rhs(params, _axpy(y, dt / 2, k2))
    k4 = evaluate_rhs(params, _axpy(y, dt, k3))
    nxt = _axpy(_axpy(y, dt / 6, _axpy(k1, 1, k4)), dt / 3, _axpy(k2, 1, k3))
    return _wrap(nxt)


def apply_impact_map(
    params: TiltPendulumParams,
    state: StateVec4,
    restitution: float,
    *,
    mode: ImpactMode = "internal_latch",
) -> ImpactParityResult:
    pre = _checked_state(state)
    e = _scalar("restitution", restitution)
    if not 0 <= e <= 1:
        raise KernelDomainError(
            "INVALID_IMPACT_DOMAIN", f"restitution={e} not in [0,1]"
        )
    if isinstance(mode, bool) or not isinstance(mode, str):
        raise KernelTypeError("TYPE_NOT_REAL", "mode must be a string")
    delta = pre[0] - pre[1]
    if mode == "internal_latch":
        jac = (-1.0, 1.0)
    elif mode == "distal_stop":
        jac = (params.l1_m * math.cos(delta), params.l2_m)
    else:
        raise KernelDomainError("INVALID_IMPACT_DOMAIN", f"unknown mode {mode!r}")
    vn = jac[0] * pre[2] + jac[1] * pre[3]
    if not vn > 0:
        raise KernelDomainError("INVALID_IMPACT_DOMAIN", f"not approaching: {vn} <= 0")
    m11, m12, m22 = _mass(params, delta)
    det = m11 * m22 - m12**2
    x = ((m22 * jac[0] - m12 * jac[1]) / det, (m11 * jac[1] - m12 * jac[0]) / det)
    denom = jac[0] * x[0] + jac[1] * x[1]
    imp = (1 + e) * vn / denom
    post = (pre[0], pre[1], _canon(pre[2] - x[0] * imp), _canon(pre[3] - x[1] * imp))
    par = _canon(imp * math.cos(params.gamma_rad))
    perp = _canon(imp * math.sin(params.gamma_rad))
    de = _canon(-(1 - e**2) / 2 * vn**2 / denom)
    return ImpactParityResult(
        pre, post, _canon(imp), par, perp, _pivot(params, pre), _pivot(params, post), de
    )

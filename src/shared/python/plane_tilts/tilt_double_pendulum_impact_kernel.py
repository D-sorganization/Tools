"""Tilt-coupled double-pendulum kernel and impact-map parity (#6383).

Point masses: ``M11=(m1+m2)L1^2``, ``M22=m2 L2^2``, ``M12=m2 L1 L2 cos(d)``,
``g_eff=g cos(gamma)`` (``+0.0`` snap at ``|gamma|=pi/2``). Explicit raises
keep every guard alive under ``python -O``.

The admitted input band is SI-physical (``_SI_BOUNDS``, ``_RATE_MAX_RAD_S``) so
no multilinear product of admissible operands can leave float64: ``det M`` is
evaluated in its cancellation-free closed form and every returned float is a
finite number. Impulse fields on :class:`ImpactParityResult` are generalized
impulses conjugate to the contact: ``N*m*s`` for ``internal_latch`` (the
Jacobian is dimensionless) and ``N*s`` for ``distal_stop`` (metres).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any, Literal

from ._pendulum_potential import potential_energy_j

StateVec4 = tuple[float, float, float, float]
StepperKind = Literal["rk4", "symplectic_midpoint"]
ImpactMode = Literal["internal_latch", "distal_stop"]
_MAX_SCALAR, _MAX_DT, _COS_SNAP = 1e150, 0.05, 1e-15
_TILT_TOL, _IMP_TOL, _IMP_ITER = 1e-15, 1e-13, 100

# Ceilings/floors of the SI band the float64 algebra is certified over; keeping
# every operand inside them bounds det(M) to ~[1e-28, 2e16] and squares to
# ~1e16, so overflow and underflow are unreachable rather than merely caught.
_MASS_MIN_KG, _MASS_MAX_KG = 1e-6, 1e4
_LENGTH_MIN_M, _LENGTH_MAX_M = 1e-4, 1e2
_GRAVITY_MIN_MS2, _GRAVITY_MAX_MS2 = 1e-3, 1e3
_RATE_MAX_RAD_S = 1e4
_SI_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("m1_kg", _MASS_MIN_KG, _MASS_MAX_KG),
    ("m2_kg", _MASS_MIN_KG, _MASS_MAX_KG),
    ("l1_m", _LENGTH_MIN_M, _LENGTH_MAX_M),
    ("l2_m", _LENGTH_MIN_M, _LENGTH_MAX_M),
    ("g_m_s2", _GRAVITY_MIN_MS2, _GRAVITY_MAX_MS2),
)
_RATE_SLOTS = (2, 3)
_INTERNAL_LATCH, _DISTAL_STOP = "internal_latch", "distal_stop"
_IMPACT_MODES = (_INTERNAL_LATCH, _DISTAL_STOP)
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


def _canon(value: float, name: str = "kernel result") -> float:
    """Canonical egress: ``-0.0 -> +0.0``, and never a non-finite number."""
    if not math.isfinite(value):
        raise KernelDomainError("NON_FINITE_OR_OVERFLOW", f"{name}={value} not finite")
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
    return _canon(out, name)


def _canon_fields(obj: object) -> None:
    for spec in fields(obj):  # type: ignore[arg-type]
        object.__setattr__(obj, spec.name, _scalar(spec.name, getattr(obj, spec.name)))


def _checked_params(params: object) -> TiltPendulumParams:
    """Public ingress contract: only a validated ``TiltPendulumParams``."""
    if not isinstance(params, TiltPendulumParams):
        raise KernelTypeError(
            "TYPE_NOT_PARAMS",
            f"params must be TiltPendulumParams, got {type(params).__name__}",
        )
    return params


@dataclass(frozen=True, slots=True)
class TiltPendulumParams:
    """Validated SI parameters; frozen so the ingress invariants cannot drift."""

    m1_kg: float
    m2_kg: float
    l1_m: float
    l2_m: float
    gamma_rad: float = 0.0
    g_m_s2: float = 9.80665

    def __post_init__(self) -> None:
        _canon_fields(self)
        for name, low, high in _SI_BOUNDS:
            value = getattr(self, name)
            if value <= 0.0:
                raise KernelDomainError("NON_POSITIVE_PARAMETER", f"{name} <= 0")
            if not low <= value <= high:
                raise KernelDomainError(
                    "PARAMETER_OUT_OF_RANGE", f"{name}={value} outside [{low}, {high}]"
                )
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
    """Mechanical energy and pivot momentum for one state (J, N*m*s, m/s^2)."""

    kinetic_j: float
    potential_j: float
    total_j: float
    pivot_ang_momentum_nms: float
    g_eff_m_s2: float
    g_lat_m_s2: float
    out_of_plane_moment_nm: float


@dataclass(frozen=True, slots=True)
class ImpactParityResult:
    """One discrete impact map.

    ``normal_impulse`` is the generalized impulse conjugate to the contact,
    ``N*m*s`` for ``internal_latch`` and ``N*s`` for ``distal_stop``.
    ``in_plane_impulse`` is the component the map actually applies to the
    in-plane coordinates, so ``delta_p = -J^T @ in_plane_impulse`` holds
    identically; ``out_of_plane_impulse`` is the reaction perpendicular to the
    swing plane (always zero for an internal latch).
    """

    pre_state: StateVec4
    post_state: StateVec4
    normal_impulse: float
    in_plane_impulse: float
    out_of_plane_impulse: float
    pre_pivot_momentum_nms: float
    post_pivot_momentum_nms: float
    delta_energy_j: float


def _checked_state(state: StateVec4) -> StateVec4:
    """Validate the 4-vector ingress: shape, realness and the rate band."""
    if (
        isinstance(state, bool)
        or not isinstance(state, (tuple, list))
        or len(state) != 4
    ):
        raise KernelStructureError("CYCLIC_OR_NESTED_INPUT", "state must be a 4-vector")
    vals = tuple(_scalar(f"state[{i}]", v) for i, v in enumerate(state))
    for slot in _RATE_SLOTS:
        if abs(vals[slot]) > _RATE_MAX_RAD_S:
            raise KernelDomainError(
                "RATE_OUT_OF_DOMAIN",
                f"state[{slot}]={vals[slot]} rad/s exceeds {_RATE_MAX_RAD_S}",
            )
    return (vals[0], vals[1], vals[2], vals[3])


def _cos_tilt(gamma_rad: float) -> float:
    """cos(gamma) with the horizon snap: |cos| <= _COS_SNAP is exactly +0.0."""
    cos_g = math.cos(gamma_rad)
    return 0.0 if abs(cos_g) <= _COS_SNAP else _canon(cos_g, "cos(gamma)")


def _g_eff(p: TiltPendulumParams) -> float:
    return _canon(p.g_m_s2 * _cos_tilt(p.gamma_rad), "g_eff")


def _mass(p: TiltPendulumParams, d: float) -> tuple[float, float, float]:
    return (
        (p.m1_kg + p.m2_kg) * p.l1_m**2,
        p.m2_kg * p.l1_m * p.l2_m * math.cos(d),
        p.m2_kg * p.l2_m**2,
    )


def _det_mass(p: TiltPendulumParams, d: float) -> float:
    """det M = m2 L1^2 L2^2 (m1 + m2 sin^2 d) > 0, free of collinear cancellation.

    ``m11*m22 - m12**2`` rounds to exactly 0.0 for m1/m2 <= eps/2 at d = 0;
    this factored form keeps the determinant strictly positive and finite.
    """
    coup = p.m2_kg * math.sin(d) ** 2
    det = p.m2_kg * p.l1_m**2 * p.l2_m**2 * (p.m1_kg + coup)
    if not math.isfinite(det) or det <= 0.0:
        raise KernelDomainError("SINGULAR_MASS_MATRIX", f"det(M)={det} is not positive")
    return det


def _pivot_weights(p: TiltPendulumParams, delta: float) -> tuple[Fraction, Fraction]:
    """Return the coefficients of both rates in pivot momentum."""
    # Rounding the mass matrix first can create spin in a balanced pair.
    # Use the input ratios and the computed cosine through the final division.
    mass1, mass2 = Fraction(p.m1_kg), Fraction(p.m2_kg)
    length1, length2 = Fraction(p.l1_m), Fraction(p.l2_m)
    projection = Fraction(math.cos(delta))
    coupling = mass2 * length1 * length2 * projection
    first = (mass1 + mass2) * length1**2 + coupling
    second = mass2 * length2**2 + coupling
    return first, second


def _pivot(weights: tuple[Fraction, Fraction], state: StateVec4) -> Fraction:
    """Retain momentum below the binary64 range until division by inertia."""
    return weights[0] * Fraction(state[2]) + weights[1] * Fraction(state[3])


def _momentum_value(momentum: Fraction) -> float:
    """Report an out-of-range diagnostic through the kernel error contract."""
    try:
        return _canon(float(momentum), "pivot momentum")
    except OverflowError as exc:
        raise KernelDomainError(
            "NON_FINITE_OR_OVERFLOW", "pivot momentum overflows"
        ) from exc


def evaluate_rhs(params: TiltPendulumParams, state: StateVec4) -> StateVec4:
    """In-plane accelerations (theta_dot, theta_dot_dot) of the tilted pair."""
    p = _checked_params(params)
    th1, th2, w1, w2 = _checked_state(state)
    m11, m12, m22 = _mass(p, th1 - th2)
    coup = p.m2_kg * p.l1_m * p.l2_m * math.sin(th1 - th2)
    arm1 = (p.m1_kg + p.m2_kg) * p.l1_m
    r1 = -coup * w2**2 - _g_eff(p) * arm1 * math.sin(th1)
    r2 = coup * w1**2 - _g_eff(p) * p.m2_kg * p.l2_m * math.sin(th2)
    det = _det_mass(p, th1 - th2)
    a1, a2 = (m22 * r1 - m12 * r2) / det, (m11 * r2 - m12 * r1) / det
    return (w1, w2, _canon(a1, "alpha1"), _canon(a2, "alpha2"))


def evaluate_energy(params: TiltPendulumParams, state: StateVec4) -> EnergyDiagnostic:
    """Conserved-quantity diagnostics E=T+V, L_O and the tilt couplings."""
    p = _checked_params(params)
    s = _checked_state(state)
    m11, m12, m22 = _mass(p, s[0] - s[1])
    kin = 0.5 * (m11 * s[2] ** 2 + 2 * m12 * s[2] * s[3] + m22 * s[3] ** 2)
    arm1 = (p.m1_kg + p.m2_kg) * p.l1_m
    arm2 = p.m2_kg * p.l2_m
    pot = potential_energy_j(_g_eff(p), (arm1, arm2), (s[0], s[1]))
    g_lat = _canon(p.g_m_s2 * math.sin(p.gamma_rad), "g_lat")
    tau = _canon(g_lat * (arm1 * math.cos(s[0]) + arm2 * math.cos(s[1])), "tau_oop")
    weights = _pivot_weights(p, s[0] - s[1])
    piv = _momentum_value(_pivot(weights, s))
    return EnergyDiagnostic(
        _canon(kin, "kinetic_j"),
        _canon(pot, "potential_j"),
        _canon(kin + pot, "total_j"),
        piv,
        _g_eff(p),
        g_lat,
        tau,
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
    det = _det_mass(p, th[0] - th[1])
    w = ((m22 * q[0] - m12 * q[1]) / det, (m11 * q[1] - m12 * q[0]) / det)
    coup = p.m2_kg * p.l1_m * p.l2_m * math.sin(th[0] - th[1])
    arm1, ge = (p.m1_kg + p.m2_kg) * p.l1_m, _g_eff(p)
    pd = (
        _canon(-coup * w[0] * w[1] - ge * arm1 * math.sin(th[0]), "dot_p1"),
        _canon(coup * w[0] * w[1] - ge * p.m2_kg * p.l2_m * math.sin(th[1]), "dot_p2"),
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
    det = _det_mass(p, th1 - th2)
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
    """Advance one damped-free timestep with RK4 or the implicit midpoint rule."""
    p = _checked_params(params)
    y = _checked_state(state)
    dt = _scalar("dt_s", dt_s)
    if not 0 < dt <= _MAX_DT:
        raise KernelDomainError("NON_POSITIVE_PARAMETER", f"dt_s={dt} not in (0, 0.05]")
    if isinstance(method, bool) or not isinstance(method, str):
        raise KernelTypeError("TYPE_NOT_REAL", "method must be a string")
    if method == "symplectic_midpoint":
        return _symplectic_step(p, y, dt)
    if method != "rk4":
        raise KernelDomainError("NON_POSITIVE_PARAMETER", f"unknown method {method!r}")
    k1 = evaluate_rhs(p, y)
    k2 = evaluate_rhs(p, _axpy(y, dt / 2, k1))
    k3 = evaluate_rhs(p, _axpy(y, dt / 2, k2))
    k4 = evaluate_rhs(p, _axpy(y, dt, k3))
    nxt = _axpy(_axpy(y, dt / 6, _axpy(k1, 1, k4)), dt / 3, _axpy(k2, 1, k3))
    return _wrap(nxt)


def _impact_geometry(
    p: TiltPendulumParams, delta: float, mode: ImpactMode
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Contact Jacobian ``J``, ``x = M^-1 J^T`` and Delassus mass ``W = J M^-1 J^T``."""
    if mode == _DISTAL_STOP:
        # The stop normal is perpendicular to link 2, for which
        # M^-1 J^T = (0, 1/(m2 L2)) and W = 1/m2 hold exactly; the closed form
        # avoids cancelling ~1e8-scale terms down to ~1e-14.
        jac = (p.l1_m * math.cos(delta), p.l2_m)
        x = (0.0, 1.0 / (p.m2_kg * p.l2_m))
        denom = 1.0 / p.m2_kg
    else:
        m11, m12, m22 = _mass(p, delta)
        det = _det_mass(p, delta)
        jac = (-1.0, 1.0)
        x = (-(m22 + m12) / det, (m11 + m12) / det)
        denom = x[1] - x[0]
    if not math.isfinite(denom) or denom <= 0.0:
        raise KernelDomainError(
            "SINGULAR_MASS_MATRIX", f"Delassus mass {denom} is not positive"
        )
    return jac, x, denom


def _contact_parameters(
    restitution: float, mode: ImpactMode, gamma_rad: float
) -> tuple[float, float]:
    """Validate the contact law and its projection into the swing plane."""
    e = _scalar("restitution", restitution)
    if not 0 <= e <= 1:
        raise KernelDomainError(
            "INVALID_IMPACT_DOMAIN", f"restitution={e} not in [0,1]"
        )
    if isinstance(mode, bool) or not isinstance(mode, str):
        raise KernelTypeError("TYPE_NOT_REAL", "mode must be a string")
    if mode not in _IMPACT_MODES:
        raise KernelDomainError("INVALID_IMPACT_DOMAIN", f"unknown mode {mode!r}")
    cos_g = _cos_tilt(gamma_rad)
    if mode == _DISTAL_STOP and cos_g <= 0.0:
        raise KernelDomainError(
            "INVALID_IMPACT_DOMAIN",
            "distal_stop needs |gamma| < pi/2: the stop normal leaves the swing plane",
        )
    return e, cos_g


def apply_impact_map(
    params: TiltPendulumParams,
    state: StateVec4,
    restitution: float,
    *,
    mode: ImpactMode = "internal_latch",
) -> ImpactParityResult:
    """Apply one restitution map and report its impulse and parity diagnostics."""
    p = _checked_params(params)
    pre = _checked_state(state)
    e, cos_g = _contact_parameters(restitution, mode, p.gamma_rad)
    delta = pre[0] - pre[1]
    jac, x, denom = _impact_geometry(p, delta, mode)
    vn = jac[0] * pre[2] + jac[1] * pre[3]
    if not vn > 0:
        raise KernelDomainError("INVALID_IMPACT_DOMAIN", f"not approaching: {vn} <= 0")
    imp = _canon((1 + e) * vn / denom, "in_plane_impulse")
    weights = _pivot_weights(p, delta)
    momentum = _pivot(weights, pre)
    if mode == _INTERNAL_LATCH and e == 0.0:
        # Independent updates can round apart and trigger a second collision.
        inertia = weights[0] + weights[1]
        omega1 = omega2 = _canon(float(momentum / inertia), "locked rate")
    else:
        omega1 = _canon(pre[2] - x[0] * imp, "post omega1")
        omega2 = _canon(pre[3] - x[1] * imp, "post omega2")
    post = (pre[0], pre[1], omega1, omega2)
    # The map applies 100% of imp inside the swing plane, so the in-plane
    # impulse is imp for both modes; only the world reaction differs: an
    # internal latch has none, a distal stop reacts imp*tan(gamma) out of plane.
    if mode == _DISTAL_STOP:
        normal = _canon(imp / cos_g, "normal_impulse")
        perp = _canon(normal * math.sin(p.gamma_rad), "out_of_plane_impulse")
    else:
        normal, perp = imp, 0.0
    de = _canon(-(1 - e**2) / 2 * vn**2 / denom, "delta_energy_j")
    return ImpactParityResult(
        pre,
        post,
        normal,
        imp,
        perp,
        _momentum_value(momentum),
        _momentum_value(_pivot(weights, post)),
        de,
    )

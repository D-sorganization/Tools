"""Reference model for the Astronaut Yoyo Lab (Tools#6558).

A hand and an axle drift in zero g, joined by a string wound on radius ``a``.
For wrap side ``s in {-1, +1}``, no slip gives ``dl/dt = -s a (omega - dtheta/dt)``.
Taut tension is T = l (dtheta/dt)^2 / (1/mu + a^2/I). The barycentre
moves uniformly, and the centre-of-mass angular momentum
``H = mu (r x r') + I omega`` and the kinetic energy are conserved. At full
extension the elastic central attachment reverses radial velocity and flips
the wrap side, preserving positions, tangential velocity and spin. Inbound
motion stops at hand clearance ``l = 2 a``.

Nondimensionalised (length ``/L``, time ``/(L/v_s)``, spin ``a/v_s``) and
integrated with SciPy's DOP853 to ``rtol=1e-10``, ``atol=1e-12``, with event
roots located inside ``1e-11 L/V``. Slack is confirmed only on strict entry
into ``T < -eps_T``. The browser core in ``web/yoyo_lab.js`` mirrors this model
with adaptive Dormand-Prince 5(4) and cubic Hermite dense output.
Panel ``th_2db7a57432f0``. SI units, planar x-y frame (z up, right-handed).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import DOP853, solve_ivp

from ._axle_events import branch_events, neutral_stop, resolve_event


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Planar (z-component) cross product of (..., 2) arrays."""
    return np.asarray(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])


class YoyoLabError(ValueError):
    """An input violates a physical precondition (fail closed)."""


def _positive(name: str, value: float, *, high: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise YoyoLabError(f"{name} must be a real number, got {value!r}")
    if not (math.isfinite(value) and 0.0 < value <= high):
        raise YoyoLabError(f"{name} must be in (0, {high}], got {value!r}")
    return float(value)


_CLEAR_RADII, _RTOL, _ATOL, _ROOT_TOL_ND = 2.0, 1e-10, 1e-12, 1e-11
_SLACK_SCALE, _CONS_TOL, _JUMP_RATIO = 1e-10, 1e-9, 1e-12
_SCAN_PTS, _BISECT_ITERS, _MAX_STEP_ND = 257, 80, 0.5
_NEAR_MAX_ND, _MIN_STEP_SCALE = 1e-9, 1e-12
_MAX_ANGLE_STEP = 0.2  # rad, controls dense-output error on rapid rewinds


def _finite(name: str, val: float) -> float:
    ok = not isinstance(val, bool) and isinstance(val, int | float)
    if not (ok and math.isfinite(val)):
        raise YoyoLabError(f"{name} must be a finite real number, got {val!r}")
    return float(val)


def _wrap(val: int | None, spin: float) -> int:
    if val is None:
        return -1 if spin >= 0.0 else 1
    if isinstance(val, bool) or not isinstance(val, int) or val not in (-1, 1):
        raise YoyoLabError(f"wrap_side must be -1 or +1, got {val!r}")
    return val


def _masses(p: AxleYoyoParams) -> tuple[float, float]:
    mt = p.mass_hand_kg + p.mass_axle_kg
    return mt, p.mass_hand_kg * p.mass_axle_kg / mt


@dataclass(frozen=True)
class AxleYoyoParams:
    """Validated inputs for the axle-winding Astronaut Yoyo model (Tools#6558)."""

    initial_length_m: float
    max_length_m: float
    axle_radius_m: float
    axle_inertia_kgm2: float
    mass_hand_kg: float
    mass_axle_kg: float
    initial_spin_radps: float
    initial_angular_rate_radps: float = 0.0
    initial_angle_rad: float = 0.0
    wrap_side: int | None = None
    drift_mps: tuple[float, float] = (0.0, 0.0)
    max_duration_s: float = 30.0
    samples_per_segment: int = 121

    def __post_init__(self) -> None:
        pos = "axle_radius_m axle_inertia_kgm2 mass_hand_kg mass_axle_kg"
        for k in (*pos.split(), "max_length_m", "max_duration_s"):
            _positive(k, getattr(self, k))
        l_min = _CLEAR_RADII * self.axle_radius_m
        l0 = _finite("initial_length_m", self.initial_length_m)
        if self.max_length_m <= l_min or not (l_min <= l0 <= self.max_length_m):
            raise YoyoLabError(f"l0 outside [{l_min}, {self.max_length_m}]")
        spin = _finite("initial_spin_radps", self.initial_spin_radps)
        rate = _finite("initial_angular_rate_radps", self.initial_angular_rate_radps)
        _finite("initial_angle_rad", self.initial_angle_rad)
        _wrap(self.wrap_side, spin)
        # Here l' = 0 but l'' = a²(T/I + rate²/l) > 0. No outward impulse applies.
        if l0 == self.max_length_m and spin == rate != 0:
            raise YoyoLabError("At full extension, use unequal rates or start at rest.")
        d, n = self.drift_mps, self.samples_per_segment
        if not isinstance(d, tuple | list) or len(d) != 2:
            raise YoyoLabError(f"drift_mps must be a 2-tuple, got {d!r}")
        _finite("drift_mps[0]", d[0])
        _finite("drift_mps[1]", d[1])
        if isinstance(n, bool) or not isinstance(n, int) or n < 2:
            raise YoyoLabError(f"samples_per_segment must be int >= 2, got {n!r}")


@dataclass(frozen=True)
class TurnaroundEvent:
    """Ideal elastic central attachment jump at full extension (Mechanism A)."""

    time_s: float
    wrap_sides: tuple[int, int]
    radial_vel_mps: tuple[float, float]
    tangential_vel_mps: tuple[float, float]
    angles_rad: tuple[float, float]
    spins_radps: tuple[float, float]
    jump_disp_m: tuple[float, float]


@dataclass(frozen=True)
class ConservationReport:
    """Normalized conservation residuals across the full trajectory."""

    linear_momentum_error: float
    angular_momentum_error: float
    energy_error: float
    max_jump_displacement_m: float
    within_tolerances: bool


@dataclass(frozen=True)
class AxleYoyoRun:
    """Sampled axle-winding trajectory and event/conservation diagnostics."""

    time_s: np.ndarray
    length_m: np.ndarray
    angle_rad: np.ndarray
    angular_rate_radps: np.ndarray
    spin_radps: np.ndarray
    wrap_side: np.ndarray
    tension_n: np.ndarray
    pos_hand: np.ndarray
    pos_axle: np.ndarray
    vel_hand: np.ndarray
    vel_axle: np.ndarray
    angular_momentum_com_nms: np.ndarray
    turnaround: TurnaroundEvent | None
    hand_clearance_time_s: float | None
    tether_slack: bool
    slack_time_s: float | None
    spin_crossed_zero: bool
    termination_reason: str
    conservation: ConservationReport


def slack_threshold_n(params: AxleYoyoParams, v_scale_mps: float) -> float:
    """Strict compression threshold eps_T = 1e-10 * max(mu*V^2/L, mu*a*w0^2)."""
    _, mu = _masses(params)
    t_orb = mu * v_scale_mps**2 / params.max_length_m
    t_sp = mu * params.axle_radius_m * params.initial_spin_radps**2
    return _SLACK_SCALE * max(t_orb, t_sp)


def detect_slack_onset(
    t_start: float,
    t_end: float,
    tension_fn: Callable[[float], float],
    eps_t: float,
    root_tol_s: float,
) -> float | None:
    """Confirm slack only on strict T < -eps_T; report preceding T=0 boundary."""
    t0, t1 = _finite("t_start", t_start), _finite("t_end", t_end)
    eps, tol = _finite("eps_t", eps_t), _positive("root_tol_s", root_tol_s)
    if t1 < t0 or eps < 0.0:
        raise YoyoLabError("requires t_end >= t_start and eps >= 0")
    if tension_fn(t0) < -eps:
        return t0
    ts = np.linspace(t0, t1, _SCAN_PTS) if t1 > t0 else np.empty(0)
    vs = [float(tension_fn(float(t))) for t in ts]
    comp = next((i for i, v in enumerate(vs) if v < -eps), None)
    if comp is None:
        return None
    k = next((i for i in range(comp - 1, -1, -1) if vs[i] >= 0.0), None)
    lo, hi, thr = (t0, float(ts[comp]), -eps)
    if k is not None:
        lo, hi, thr = float(ts[k]), float(ts[k + 1]), 0.0
    for _ in range(_BISECT_ITERS):
        if hi - lo <= tol:
            break
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(tension_fn(mid)) >= thr else (lo, mid)
    return 0.5 * (lo + hi)


def _com_kinematics(
    st: np.ndarray, wraps: np.ndarray, p: AxleYoyoParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    l_arr, th, thd, w = st.T
    a, (mt, mu) = p.axle_radius_m, _masses(p)
    n = np.column_stack([np.cos(th), np.sin(th)])
    jn = np.column_stack([-np.sin(th), np.cos(th)])
    r = l_arr[:, None] * n + (wraps * a)[:, None] * jn
    v = (-wraps * a * w)[:, None] * n + (l_arr * thd)[:, None] * jn
    fh, fa = p.mass_axle_kg / mt, p.mass_hand_kg / mt
    tn = l_arr * thd**2 / (1.0 / mu + a**2 / p.axle_inertia_kgm2)
    return fh * r, -fa * r, fh * v, -fa * v, tn


def _turnaround(
    t_turn: float, st_b: np.ndarray, wrap_b: int, p: AxleYoyoParams
) -> tuple[np.ndarray, int, TurnaroundEvent]:
    ph, pa, vh, va, _ = _com_kinematics(st_b[None, :], np.array([wrap_b]), p)
    rv = ph[0] - pa[0]
    rh = rv / math.hypot(float(rv[0]), float(rv[1]))
    vr, vt = float(rh @ (vh[0] - va[0])), float(_cross(rh, vh[0] - va[0]))
    if vr <= 0.0:
        raise YoyoLabError(f"turnaround requires outward v_r > 0, got {vr!r}")
    wrap_a, th_b, w_a, lm = -wrap_b, float(st_b[1]), float(st_b[3]), p.max_length_m
    th_a = th_b + 2.0 * wrap_b * math.atan2(p.axle_radius_m, lm)
    # The central impulse preserves r × v = L² theta' + a² omega. With spin
    # unchanged, theta' is invariant even when a Cartesian projection loses it.
    st_a = np.array([lm, th_a, st_b[2], w_a])
    ph_r, pa_r, vh_r, va_r, _ = _com_kinematics(st_a[None, :], np.array([wrap_a]), p)
    v_a = vh_r[0] - va_r[0]
    dh = float(np.linalg.norm(ph_r[0] - ph[0]))
    da = float(np.linalg.norm(pa_r[0] - pa[0]))
    ev_a = ((wrap_b, wrap_a), (vr, float(rh @ v_a)), (vt, float(_cross(rh, v_a))))
    ev_b = ((th_b, th_a), (w_a, w_a), (dh, da))
    return st_a, wrap_a, TurnaroundEvent(t_turn, *ev_a, *ev_b)


def _build_run(
    p: AxleYoyoParams,
    segs: list[tuple[np.ndarray, np.ndarray, int]],
    turn: TurnaroundEvent | None,
    outcome: tuple[float | None, float | None, str],
) -> AxleYoyoRun:
    t_arr, st = np.concatenate([s[0] for s in segs]), np.vstack([s[1] for s in segs])
    wraps = np.concatenate([np.full(len(s[0]), s[2], dtype=int) for s in segs])
    ph, pa, vh, va, tn = _com_kinematics(st, wraps, p)
    mt, mu = _masses(p)
    p_lin = p.mass_hand_kg * vh + p.mass_axle_kg * va
    rr, rv, iner = ph - pa, vh - va, p.axle_inertia_kgm2
    h_com = mu * _cross(rr, rv) + iner * st[:, 3]
    ke = 0.5 * (mu * np.sum(rv**2, axis=1) + iner * st[:, 3] ** 2)
    jump, e0 = max(turn.jump_disp_m) if turn else 0.0, float(ke[0])
    pe = he = ee = 0.0
    if e0 > 0.0:
        mv = mt * math.sqrt(2.0 * e0 / mt)
        pe = float(np.max(np.linalg.norm(p_lin - p_lin[0], axis=1))) / mv
        he = float(np.max(np.abs(h_com - h_com[0]))) / (mv * p.max_length_m)
        ee = float(np.max(np.abs(ke - e0))) / e0
    ok = max(pe, he, ee) <= _CONS_TOL and jump <= _JUMP_RATIO * p.max_length_m
    w0 = p.initial_spin_radps
    # The product of two same-sign spins can underflow to zero.
    crossed = w0 != 0.0 and bool(np.any(np.sign(st[:, 3]) != np.sign(w0)))
    ct, slt, reason = outcome
    rep = ConservationReport(pe, he, ee, jump, ok)
    # Uniform drift cancels in momentum differences and at a simultaneous jump.
    # Add it only after measuring those differences in the barycentric frame.
    drift = np.asarray(p.drift_mps, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        centre = t_arr[:, None] * drift
        world = (ph + centre, pa + centre, vh + drift, va + drift)
    if not all(np.isfinite(values).all() for values in world):
        raise YoyoLabError("nonfinite world position or velocity")
    c1 = (t_arr, st[:, 0], st[:, 1], st[:, 2], st[:, 3], wraps, tn, *world)
    fields = (*c1, h_com, turn, ct, slt is not None, slt, crossed, reason, rep)
    return AxleYoyoRun(*fields)


def _rewind_method(mu_nd: float, i_nd: float) -> type[DOP853]:
    # DOP853 evaluates the trial step before checking clearance. For l >= 2a,
    # energy bounds |l'|/V by Cauchy-Schwarz applied to a(omega - theta').
    speed_bound = math.sqrt(1 / (mu_nd + i_nd) + 1 / (_CLEAR_RADII**2 * mu_nd))

    class _RewindDOP853(DOP853):
        def step(self) -> str | None:
            """Keep half the remaining length in reserve before the l = 0 pole."""
            limit = min(_MAX_STEP_ND, 0.5 * self.y[0] / speed_bound)
            rate = abs(self.y[2])
            self.max_step = (
                _MAX_ANGLE_STEP / rate if rate * limit > _MAX_ANGLE_STEP else limit
            )
            message: str | None = super().step()
            return message

    return _RewindDOP853


def _integrate_branch(
    p: AxleYoyoParams,
    start: tuple[float, np.ndarray, int],
    sc: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, str, float | None]:
    t0, st0, wrap = start
    v_sc, t_sc, eps_t = sc
    lm, a, (mt, mu) = p.max_length_m, p.axle_radius_m, _masses(p)
    a_nd, mu_nd, i_nd = a / lm, mu / mt, p.axle_inertia_kgm2 / (mt * a**2)
    s_den, tc = i_nd / mu_nd + 1.0, (mt * v_sc**2 / lm) / (1.0 / mu_nd + 1.0 / i_nd)

    def rhs(_t: float, u: np.ndarray) -> np.ndarray:
        l_n, _, td, w_n = u
        d_td = wrap * (2.0 * w_n - a_nd * td) * td / l_n
        vals = [-wrap * (w_n - a_nd * td), td, d_td, -wrap * l_n * td**2 / s_den]
        return np.array(vals)

    u0 = np.array([st0[0] / lm, st0[1], st0[2] * t_sc, st0[3] * a / v_sc])
    end, reason = p.max_duration_s, "horizon"
    neutral = p.initial_angular_rate_radps == 0.0
    if neutral:
        speed = -wrap * a * p.initial_spin_radps
        boundary = lm if speed > 0 else _CLEAR_RADII * a
        end, reason = neutral_stop((t0, end), float(st0[0]), boundary, speed)
    span = (t0 / t_sc, end / t_sc)
    dl0, _, dtd0, dw0 = (float(x) for x in rhs(span[0], u0))
    l_min, d2l0 = _CLEAR_RADII * a_nd, -wrap * (dw0 - a_nd * dtd0)
    lower = None if st0[0] == _CLEAR_RADII * a else l_min
    guard = span[0] if u0[0] >= 1.0 and dl0 < 0.0 else None
    evs = None if neutral else branch_events(guard, lower, tc, eps_t)
    h_e = min(0.5 * (-dl0 / d2l0), _MAX_STEP_ND) if d2l0 > 0.0 and dl0 < 0.0 else 0.0
    lo, hi = _MIN_STEP_SCALE * max(1.0, abs(span[0])), span[1] - span[0]
    h0 = h_e if 1.0 - float(u0[0]) <= _NEAR_MAX_ND and lo < h_e < hi else None
    if dl0 < 0 and hi > 0:
        # SciPy probes before step(). Energy bounds |theta'| by 1/(l sqrt(mu)).
        h0 = min(h0 or hi, _MAX_ANGLE_STEP * float(u0[0]) * math.sqrt(mu_nd))
    method = _rewind_method(mu_nd, i_nd) if dl0 < 0 else DOP853
    opts = dict(rtol=_RTOL, atol=_ATOL, max_step=_MAX_STEP_ND, first_step=h0)
    sol = solve_ivp(rhs, span, u0, method, events=evs, dense_output=True, **opts)
    if not sol.success or sol.sol is None:
        raise YoyoLabError(f"axle integration failed: {sol.message}")
    slt = None
    if not neutral:
        reason = resolve_event(sol.t_events)
    if reason == "slack":
        te = float(sol.t[-1]) * t_sc
        t_fn = lambda t: float(tc * sol.sol(t / t_sc)[0] * sol.sol(t / t_sc)[2] ** 2)  # noqa: E731
        slt = detect_slack_onset(t0, te, t_fn, eps_t, _ROOT_TOL_ND * t_sc) or te
    t_nd = np.linspace(span[0], float(sol.t[-1]), p.samples_per_segment)
    ue = sol.sol(t_nd).T
    cols = [ue[:, 0] * lm, ue[:, 1], ue[:, 2] / t_sc, ue[:, 3] * v_sc / a]
    times = np.linspace(t0, end, p.samples_per_segment) if neutral else t_nd * t_sc
    return times, np.column_stack(cols), reason, slt


def simulate_axle_yoyo(params: AxleYoyoParams) -> AxleYoyoRun:
    """Integrate the axle-winding Astronaut Yoyo model through turnaround and rewind."""
    if not isinstance(params, AxleYoyoParams):
        raise YoyoLabError(f"expected AxleYoyoParams, got {type(params).__name__}")
    s0 = _wrap(params.wrap_side, params.initial_spin_radps)
    l0, th0 = params.initial_length_m, params.initial_angle_rad
    td0, w0 = params.initial_angular_rate_radps, params.initial_spin_radps
    st = np.array([l0, th0, td0, w0], dtype=float)
    a, (mt, mu), iner = params.axle_radius_m, _masses(params), params.axle_inertia_kgm2
    e0 = 0.5 * (mu * ((a * w0) ** 2 + (l0 * td0) ** 2) + iner * w0**2)
    inbound = l0 == _CLEAR_RADII * a and s0 * w0 > s0 * td0
    if inbound or e0 == 0.0:
        end = 0.0 if inbound else params.max_duration_s
        ts = np.linspace(0.0, end, params.samples_per_segment)
        seg0 = (ts, np.tile(st, (len(ts), 1)), s0)
        stop = (0.0, None, "hand_clearance") if inbound else (None, None, "stationary")
        return _build_run(params, [seg0], None, stop)
    v_sc = math.sqrt(2.0 * e0 / mt)
    t_sc, eps_t = params.max_length_m / v_sc, slack_threshold_n(params, v_sc)
    segs: list[tuple[np.ndarray, np.ndarray, int]] = []
    t_cur, wrap, turn = 0.0, s0, None
    out: tuple[float | None, float | None, str] = (None, None, "horizon")
    sc = (v_sc, t_sc, eps_t)
    for _ in range(2):
        tn0 = _com_kinematics(st[None, :], np.array([wrap]), params)[4]
        if float(tn0[0]) < -eps_t:
            segs.append((np.array([t_cur]), st[None, :], wrap))
            out = (None, t_cur, "slack")
            break
        at_max = st[0] == params.max_length_m
        if turn is None and at_max and -wrap * a * (st[3] - st[2]) > 0.0:
            segs.append((np.array([t_cur]), st[None, :], wrap))
            st, wrap, turn = _turnaround(t_cur, st, wrap, params)
            continue
        t_s, st_s, reason, slt = _integrate_branch(params, (t_cur, st, wrap), sc)
        segs.append((t_s, st_s, wrap))
        t_cur, st = float(t_s[-1]), st_s[-1]
        if reason == "turnaround" and turn is None:
            st, wrap, turn = _turnaround(t_cur, st, wrap, params)
            continue
        clearance = t_cur if reason == "hand_clearance" else None
        out = (clearance, slt, reason)
        break
    return _build_run(params, segs, turn, out)

"""Reference model for the Astronaut Yoyo Lab (Tools#6406).

An astronaut of mass ``q M`` and a station of mass ``M`` drift in zero g,
joined by a taut tether whose length a reel drives from ``L0`` to ``L1`` along
a smoothstep profile. Both bodies are integrated in the inertial frame; the
tether pulls them together with the constraint tension (Baumgarte-stabilised)

    T = mu (|v_perp|^2 / r - L'' + 2 k (r' - L') + k^2 (r - L)),

an equal-and-opposite central pair, so linear and angular momentum are
conserved and the spin obeys ``omega = H / (mu L^2)``. The tether power
``-T r'`` is split into reel work in (winding) and brake dissipation (paying
out): ``dKE = W_in - W_brake``. ``T < 0`` means the tether would have to push:
the run is flagged slack. SI units, planar x-y frame (z up, right-handed), as
in the other Tools labs. Integrated with SciPy's DOP853; the browser core in
``web/yoyo_lab.js`` mirrors this model (parity is tested). Source explainer:
the Muse zero-g "astronaut yoyo" page cited in #6406.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

_STATION_MASS_KG = 1000.0
_DRIFT_MPS = (0.05, 0.0)
_REEL_TIME_S = 4.0
_DURATION_S = 6.0
_STABILISATION_RATE = 5.0  # Baumgarte k, 1/s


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


def _reel_length(t: float | np.ndarray, l0: float, l1: float) -> tuple:
    """Smoothstep tether length ``L`` and its first two time derivatives."""
    s = np.clip(np.asarray(t, dtype=float) / _REEL_TIME_S, 0.0, 1.0)
    on = (s > 0.0) & (s < 1.0)
    d = l1 - l0
    return (
        l0 + d * s * s * (3.0 - 2.0 * s),
        on * d * 6.0 * s * (1.0 - s) / _REEL_TIME_S,
        on * d * (6.0 - 12.0 * s) / _REEL_TIME_S**2,
    )


@dataclass(frozen=True)
class YoyoRun:
    """Sampled run; arrays are indexed by sample, vectors are (n, 2)."""

    time_s: np.ndarray
    mass_astronaut_kg: float
    mass_station_kg: float
    drift_mps: tuple[float, float]
    pos_astronaut: np.ndarray
    pos_station: np.ndarray
    vel_astronaut: np.ndarray
    vel_station: np.ndarray
    separation_m: np.ndarray
    target_length_m: np.ndarray
    tension_n: np.ndarray
    angular_momentum_nms: np.ndarray
    kinetic_energy_j: np.ndarray
    reel_work_in_j: np.ndarray
    brake_dissipation_j: np.ndarray
    final_spin_radps: float
    tether_slack: bool


def simulate(
    initial_length_m: float,
    final_length_m: float,
    mass_ratio: float,
    initial_spin_radps: float,
    samples: int = 601,
) -> YoyoRun:
    """Integrate one reel manoeuvre; see the module docstring for the model."""
    l0 = _positive("initial_length_m", initial_length_m, high=100.0)
    l1 = _positive("final_length_m", final_length_m, high=100.0)
    q = _positive("mass_ratio", mass_ratio, high=1.0)
    w0 = _positive("initial_spin_radps", initial_spin_radps, high=10.0)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise YoyoLabError(f"samples must be an integer >= 2, got {samples!r}")
    m_s, m_a = _STATION_MASS_KG, q * _STATION_MASS_KG
    mu = m_a * m_s / (m_a + m_s)
    k = _STABILISATION_RATE

    def tension(t: float, y: np.ndarray) -> tuple[float, np.ndarray, float]:
        rel, vel = y[0:2] - y[2:4], y[4:6] - y[6:8]
        r = math.hypot(rel[0], rel[1])
        e = rel / r
        v_r = float(e @ vel)
        length, rate, acc = (float(x) for x in _reel_length(t, l0, l1))
        v_perp_sq = float(vel @ vel) - v_r * v_r
        tn = mu * (v_perp_sq / r - acc + 2 * k * (v_r - rate) + k * k * (r - length))
        return tn, e, v_r

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        tn, e, v_r = tension(t, y)
        power = -tn * v_r
        return np.concatenate(
            [y[4:8], -tn / m_a * e, tn / m_s * e, [max(power, 0.0), max(-power, 0.0)]]
        )

    drift = np.asarray(_DRIFT_MPS)
    spin_vel = np.array([0.0, w0 * l0])  # relative velocity, perpendicular to r
    y0 = np.concatenate(
        [
            [m_s * l0 / (m_a + m_s), 0.0, -m_a * l0 / (m_a + m_s), 0.0],
            drift + m_s / (m_a + m_s) * spin_vel,
            drift - m_a / (m_a + m_s) * spin_vel,
            [0.0, 0.0],
        ]
    )
    t_eval = np.linspace(0.0, _DURATION_S, samples)
    sol = solve_ivp(
        rhs, (0.0, _DURATION_S), y0, "DOP853", t_eval, rtol=1e-11, atol=1e-12
    )
    if not sol.success:
        raise YoyoLabError(f"integration failed: {sol.message}")
    y = sol.y.T
    rel, vel = y[:, 0:2] - y[:, 2:4], y[:, 4:6] - y[:, 6:8]
    tn = np.array([tension(t, row)[0] for t, row in zip(t_eval, y, strict=True)])
    h_z = _cross(y[:, 0:2], y[:, 4:6]) * m_a + _cross(y[:, 2:4], y[:, 6:8]) * m_s
    ke = 0.5 * (m_a * np.sum(y[:, 4:6] ** 2, 1) + m_s * np.sum(y[:, 6:8] ** 2, 1))
    sep = np.hypot(rel[:, 0], rel[:, 1])
    return YoyoRun(
        time_s=t_eval,
        mass_astronaut_kg=m_a,
        mass_station_kg=m_s,
        drift_mps=_DRIFT_MPS,
        pos_astronaut=y[:, 0:2],
        pos_station=y[:, 2:4],
        vel_astronaut=y[:, 4:6],
        vel_station=y[:, 6:8],
        separation_m=sep,
        target_length_m=_reel_length(t_eval, l0, l1)[0],
        tension_n=tn,
        angular_momentum_nms=h_z,
        kinetic_energy_j=ke,
        reel_work_in_j=y[:, 8],
        brake_dissipation_j=y[:, 9],
        final_spin_radps=float(_cross(rel[-1], vel[-1]) / sep[-1] ** 2),
        tether_slack=bool(np.any(tn < 0.0)),
    )


# --- Axle-winding dynamics & elastic central turnaround (Tools#6558) ----------

_CLEAR_RADII, _RTOL, _ATOL, _ROOT_TOL_ND = 2.0, 1e-10, 1e-12, 1e-11
_SLACK_SCALE, _CONS_TOL, _JUMP_RATIO = 1e-10, 1e-9, 1e-12
_SCAN_PTS, _BISECT_ITERS, _MAX_STEP_ND = 257, 80, 0.5
_START_GUARD, _NEAR_MAX_ND, _MIN_STEP_SCALE = 1e-15, 1e-9, 1e-12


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
        for (
            k
        ) in "initial_spin_radps initial_angular_rate_radps initial_angle_rad".split():
            _finite(k, getattr(self, k))
        _wrap(self.wrap_side, self.initial_spin_radps)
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


def _kinematics(
    t_arr: np.ndarray, st: np.ndarray, wraps: np.ndarray, p: AxleYoyoParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    l_arr, th, thd, w = st.T
    a, (mt, mu) = p.axle_radius_m, _masses(p)
    n = np.column_stack([np.cos(th), np.sin(th)])
    jn = np.column_stack([-np.sin(th), np.cos(th)])
    r = l_arr[:, None] * n + (wraps * a)[:, None] * jn
    v = (-wraps * a * w)[:, None] * n + (l_arr * thd)[:, None] * jn
    d = np.asarray(p.drift_mps, dtype=float)
    cp, cv = t_arr[:, None] * d[None, :], np.broadcast_to(d, r.shape)
    fh, fa = p.mass_axle_kg / mt, p.mass_hand_kg / mt
    tn = l_arr * thd**2 / (1.0 / mu + a**2 / p.axle_inertia_kgm2)
    return cp + fh * r, cp - fa * r, cv + fh * v, cv - fa * v, tn


def _turnaround(
    t_turn: float, st_b: np.ndarray, wrap_b: int, p: AxleYoyoParams
) -> tuple[np.ndarray, int, TurnaroundEvent]:
    t1 = np.array([t_turn])
    ph, pa, vh, va, _ = _kinematics(t1, st_b[None, :], np.array([wrap_b]), p)
    rv = ph[0] - pa[0]
    rh = rv / math.hypot(float(rv[0]), float(rv[1]))
    vr, vt = float(rh @ (vh[0] - va[0])), float(_cross(rh, vh[0] - va[0]))
    if vr <= 0.0:
        raise YoyoLabError(f"turnaround requires outward v_r > 0, got {vr!r}")
    v_a = vh[0] - va[0] - 2.0 * vr * rh
    wrap_a, th_b, w_a, lm = -wrap_b, float(st_b[1]), float(st_b[3]), p.max_length_m
    th_a = th_b + 2.0 * wrap_b * math.atan2(p.axle_radius_m, lm)
    jn_a = np.array([-math.sin(th_a), math.cos(th_a)])
    st_a = np.array([lm, th_a, float(jn_a @ v_a) / lm, w_a])
    ph_r, pa_r, _, _, _ = _kinematics(t1, st_a[None, :], np.array([wrap_a]), p)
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
    ph, pa, vh, va, tn = _kinematics(t_arr, st, wraps, p)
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
    sz = bool(np.any(st[:, 3] * w0 <= 0.0)) if w0 != 0.0 else False
    ct, slt, reason = outcome
    rep = ConservationReport(pe, he, ee, jump, ok)
    c1 = (t_arr, st[:, 0], st[:, 1], st[:, 2], st[:, 3], wraps, tn, ph, pa, vh, va)
    fields = (*c1, h_com, turn, ct, slt is not None, slt, sz, reason, rep)
    return AxleYoyoRun(*fields)


def _ev(
    fn: Callable[[float, np.ndarray], float],
    d: float,
    guard: tuple[float, float] | None = None,
) -> Callable[..., float]:
    def _wrapped(t: float, u: np.ndarray) -> float:
        return guard[1] if guard is not None and t == guard[0] else fn(t, u)

    _wrapped.terminal, _wrapped.direction = True, d  # type: ignore[attr-defined]
    return _wrapped


def _integrate_branch(
    p: AxleYoyoParams,
    t0: float,
    st0: np.ndarray,
    wrap: int,
    sc: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, str, float | None]:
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
    span = (t0 / t_sc, p.max_duration_s / t_sc)
    dl0, _, dtd0, dw0 = (float(x) for x in rhs(span[0], u0))
    l_min, d2l0 = _CLEAR_RADII * a_nd, -wrap * (dw0 - a_nd * dtd0)
    g_max = (span[0], -_START_GUARD) if u0[0] >= 1.0 and dl0 < 0.0 else None
    g_min = (span[0], _START_GUARD) if u0[0] <= l_min and dl0 > 0.0 else None
    evs = [
        _ev(lambda _t, u: float(u[0] - 1.0), 1.0, g_max),
        _ev(lambda _t, u: float(u[0] - l_min), -1.0, g_min),
        _ev(lambda _t, u: float(tc * u[0] * u[2] ** 2 + eps_t), -1.0),
    ]
    h_e = min(0.5 * (-dl0 / d2l0), _MAX_STEP_ND) if d2l0 > 0.0 and dl0 < 0.0 else 0.0
    lo, hi = _MIN_STEP_SCALE * max(1.0, abs(span[0])), span[1] - span[0]
    h0 = h_e if 1.0 - float(u0[0]) <= _NEAR_MAX_ND and lo < h_e < hi else None
    opts = dict(rtol=_RTOL, atol=_ATOL, max_step=_MAX_STEP_ND, first_step=h0)
    sol = solve_ivp(rhs, span, u0, "DOP853", events=evs, dense_output=True, **opts)
    if not sol.success or sol.sol is None:
        raise YoyoLabError(f"axle integration failed: {sol.message}")
    reason, slt = "horizon", None
    if len(sol.t_events[2]) > 0:
        reason, te = "slack", float(sol.t_events[2][0]) * t_sc
        t_fn = lambda t: float(tc * sol.sol(t / t_sc)[0] * sol.sol(t / t_sc)[2] ** 2)  # noqa: E731
        slt = detect_slack_onset(t0, te, t_fn, eps_t, _ROOT_TOL_ND * t_sc) or te
    elif len(sol.t_events[0]) > 0:
        reason = "turnaround"
    elif len(sol.t_events[1]) > 0:
        reason = "hand_clearance"
    t_nd = np.linspace(span[0], float(sol.t[-1]), p.samples_per_segment)
    ue = sol.sol(t_nd).T
    cols = [ue[:, 0] * lm, ue[:, 1], ue[:, 2] / t_sc, ue[:, 3] * v_sc / a]
    return t_nd * t_sc, np.column_stack(cols), reason, slt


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
    if e0 == 0.0:
        ts = np.linspace(0.0, params.max_duration_s, params.samples_per_segment)
        seg0 = (ts, np.tile(st, (len(ts), 1)), s0)
        return _build_run(params, [seg0], None, (None, None, "stationary"))
    v_sc = math.sqrt(2.0 * e0 / mt)
    t_sc, eps_t = params.max_length_m / v_sc, slack_threshold_n(params, v_sc)
    segs: list[tuple[np.ndarray, np.ndarray, int]] = []
    t_cur, wrap, turn = 0.0, s0, None
    out: tuple[float | None, float | None, str] = (None, None, "horizon")
    for _ in range(2):
        tn0 = _kinematics(np.array([t_cur]), st[None, :], np.array([wrap]), params)[4]
        if float(tn0[0]) < -eps_t:
            segs.append((np.array([t_cur]), st[None, :], wrap))
            out = (None, t_cur, "slack")
            break
        at_max = abs(st[0] - params.max_length_m) <= 1e-12 * params.max_length_m
        if turn is None and at_max and -wrap * a * (st[3] - st[2]) > 0.0:
            segs.append((np.array([t_cur]), st[None, :], wrap))
            st, wrap, turn = _turnaround(t_cur, st, wrap, params)
            continue
        sc = (v_sc, t_sc, eps_t)
        t_s, st_s, reason, slt = _integrate_branch(params, t_cur, st, wrap, sc)
        segs.append((t_s, st_s, wrap))
        t_cur, st = float(t_s[-1]), st_s[-1]
        if reason == "turnaround" and turn is None:
            st, wrap, turn = _turnaround(t_cur, st, wrap, params)
            continue
        out = (
            (t_cur, None, reason) if reason == "hand_clearance" else (None, slt, reason)
        )
        break
    return _build_run(params, segs, turn, out)

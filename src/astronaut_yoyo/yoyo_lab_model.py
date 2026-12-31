"""Reference model for the Astronaut Yoyo Lab (Tools#6558).

A hand and an axle drift in zero g, joined by a string wound on radius ``a``.
For wrap side ``s in {-1, +1}``, no slip gives ``dl/dt = -s a (omega - dtheta/dt)``.
Tension is T = l (dtheta/dt)^2 / (1/mu + a^2/I). Energy and barycentric
angular momentum H = mu (r x r') + I omega are conserved. At full extension
the attachment reverses radial velocity and wrap side while preserving spin,
position and tangential velocity. Rewind stops at clearance l = 2 a.

Zero tension gives constant-speed motion. Loaded branches are
nondimensionalised (length ``/L``, time ``/(L/v_s)``, spin ``a/v_s``) and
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
from fractions import Fraction

import numpy as np
from scipy.integrate import DOP853, solve_ivp

from . import _axle_events as events
from ._axle_events import YoyoLabError as YoyoLabError
from ._clearance import inbound_clearance, launch_extension, rewind_extension


def _positive(name: str, value: float) -> float:
    value = _finite(name, value)
    if value <= 0.0:
        raise YoyoLabError(f"{name} must be positive, got {value!r}")
    return value


_RTOL, _ATOL, _ROOT_TOL_ND = 1e-10, 1e-12, 1e-11
_SLACK_SCALE, _CONS_TOL, _JUMP_RATIO = 1e-10, 1e-9, 1e-12
_MAX_STEP_ND, _NEAR_MAX_ND, _MIN_STEP_SCALE = 0.5, 1e-9, 1e-12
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
    """Return total and reduced mass without forming a mass-squared product."""
    lighter, heavier = sorted((float(p.mass_hand_kg), float(p.mass_axle_kg)))
    total = _positive("total mass", lighter + heavier)
    return total, _positive("reduced mass", lighter * (heavier / total))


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
        l_min = events.CLEAR_RADII * self.axle_radius_m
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
        if (
            isinstance(n, (bool, np.bool_))
            or not isinstance(n, int)
            or not (2 <= n <= events.MAX_SAMPLES)
        ):
            raise YoyoLabError(
                f"samples_per_segment must be int in [2, {events.MAX_SAMPLES}], "
                f"got {n!r}"
            )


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
    speed = _positive("v_scale_mps", v_scale_mps)
    # Neither squared rate has to fit in binary64. Compare the two
    # accelerations exactly and round only the final SI force at launch.
    orbital = Fraction(speed) ** 2 / Fraction(params.max_length_m)
    spin = Fraction(params.axle_radius_m) * Fraction(params.initial_spin_radps) ** 2
    try:
        return float(Fraction(_SLACK_SCALE) * Fraction(mu) * max(orbital, spin))
    except OverflowError as exc:
        raise YoyoLabError("slack threshold outside the representable range") from exc


def _scaled_slack_threshold(params: AxleYoyoParams, speed: float) -> float:
    """Divide eps_T by μV²/L before either force can round to zero."""
    radius = params.axle_radius_m
    arm = _positive("scaled radius", radius / params.max_length_m)
    spin = abs(radius * params.initial_spin_radps / speed)
    ratio = max(1.0, spin / math.sqrt(arm))
    return _positive("scaled slack threshold", _SLACK_SCALE * ratio * ratio)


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

    def tension(time_s: float) -> float:
        return _finite("tension", tension_fn(time_s))

    return events.slack_boundary((t0, t1), tension, eps, tol)


def _confirmed_slack(
    interval: tuple[float, float],
    state_at: Callable[[float], np.ndarray],
    scales: tuple[float, float, float],
) -> float:
    time_scale, tension_scale, threshold = scales

    tension = events.dense_tension(state_at, time_scale, tension_scale)
    onset = detect_slack_onset(*interval, tension, threshold, _ROOT_TOL_ND * time_scale)
    if onset is None:
        raise YoyoLabError("slack event without confirmed compression")
    return onset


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
    tn = events.taut_tension(st, a, mu, p.axle_inertia_kgm2)
    return fh * r, -fa * r, fh * v, -fa * v, tn


def _turnaround(
    t_turn: float, st_b: np.ndarray, wrap_b: int, p: AxleYoyoParams
) -> tuple[np.ndarray, int, TurnaroundEvent]:
    ph, pa, *_ = _com_kinematics(st_b[None, :], np.array([wrap_b]), p)
    wrap_a, th_b, w_a, lm = -wrap_b, float(st_b[1]), float(st_b[3]), p.max_length_m
    geometry, rates = (lm, p.axle_radius_m), (float(st_b[2]), w_a)
    try:
        vr, vt = events.impact_components(geometry, rates, wrap_b)
        radial, tangent = events.impact_components(geometry, rates, wrap_a)
    except ValueError as exc:
        raise YoyoLabError(str(exc)) from exc
    _positive("outward v_r", vr)
    th_a = th_b + 2.0 * wrap_b * math.atan2(p.axle_radius_m, lm)
    # A central impulse preserves L² θ' + a² ω and spin, hence also θ'.
    st_a = np.array([lm, th_a, *rates])
    ph_r, pa_r, *_ = _com_kinematics(st_a[None, :], np.array([wrap_a]), p)
    dh = math.dist(ph_r[0], ph[0])
    da = math.dist(pa_r[0], pa[0])
    ev_a = ((wrap_b, wrap_a), (vr, radial), (vt, tangent))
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
    rv, iner = vh - va, p.axle_inertia_kgm2
    h_com = events.angular_momentum(st, p.axle_radius_m, mu, iner)
    # As at launch, form spin momentum before multiplying by spin again.
    spin = st[:, 3]
    ke = 0.5 * (mu * np.sum(rv**2, axis=1) + iner * spin * spin)
    jump, e0 = max(turn.jump_disp_m) if turn else 0.0, float(ke[0])
    pe = he = ee = 0.0
    if e0 > 0.0:
        mv = mt * math.sqrt(2.0 * e0 / mt)
        # Squaring SI residuals can overflow or erase a finite error before scaling.
        delta_x, delta_y = (p_lin - p_lin[0]).T
        pe = float(np.max(np.hypot(delta_x, delta_y))) / mv
        angular_scale = _positive("angular scale", mv * p.max_length_m)
        he = float(np.max(np.abs(h_com - h_com[0]))) / angular_scale
        ee = float(np.max(np.abs(ke - e0))) / e0
    ok = max(pe, he, ee) <= _CONS_TOL and jump <= _JUMP_RATIO * p.max_length_m
    # Torque has one sign per taut branch. Allow initial spin-up from zero
    # and compare signs directly so a product of tiny spins cannot underflow.
    signs = np.sign(st[:, 3])
    crossed = bool(np.any((signs[:-1] != 0) & (signs[:-1] != signs[1:])))
    ct, slt, reason = outcome
    rep = ConservationReport(pe, he, ee, jump, ok)
    # Add drift last so a large common offset cannot erase relative motion.
    drift = np.asarray(p.drift_mps, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        centre = t_arr[:, None] * drift
        world = (ph + centre, pa + centre, vh + drift, va + drift)
    if not all(np.isfinite(values).all() for values in world):
        raise YoyoLabError("nonfinite world position or velocity")
    c1 = (t_arr, st[:, 0], st[:, 1], st[:, 2], st[:, 3], wraps, tn, *world)
    return AxleYoyoRun(*c1, h_com, turn, ct, slt is not None, slt, crossed, reason, rep)


def _rewind_method(mu_nd: float, i_nd: float) -> type[DOP853]:
    # DOP853 evaluates the trial step before checking clearance. For l >= 2a,
    # energy bounds |l'|/V by Cauchy-Schwarz applied to a(omega - theta').
    speed_bound = math.sqrt(1 / (mu_nd + i_nd) + 1 / (events.CLEAR_RADII**2 * mu_nd))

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


def _bounded_dense_state(
    dense: Callable[[float], np.ndarray],
    lower: float,
    upper: float,
) -> Callable[[float], np.ndarray]:
    """Clamp a validated finite solver time to [lower, upper] before probing."""
    lo, hi = _finite("lower bound", lower), _finite("upper bound", upper)
    if lo > hi:
        raise YoyoLabError("solver time bracket requires lower <= upper")

    def state_at(solver_time: float) -> np.ndarray:
        clamped = min(hi, max(lo, _finite("solver time", solver_time)))
        return dense(clamped)

    return state_at


def _branch_stop(
    reason: str,
    physical: tuple[float, float],
    solver: tuple[float, float, float],
    slack_s: float | None,
) -> float:
    """Return the exact physical endpoint, snapping near-horizon events."""
    start_s, horizon_s = physical
    if reason == "horizon":
        return horizon_s
    solver_end, horizon_nd, time_scale = solver
    with np.errstate(over="ignore", under="ignore"):
        raw_end = min(horizon_s, max(start_s, float(solver_end * time_scale)))
        if reason == "slack":
            if slack_s is None:
                return raw_end
            return min(horizon_s, max(start_s, _finite("slack stop", slack_s)))
        at_horizon = np.float64(raw_end) / time_scale >= horizon_nd
    return horizon_s if at_horizon else raw_end


def _integrate_branch(
    p: AxleYoyoParams,
    start: tuple[float, np.ndarray, int],
    sc: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, str, float | None]:
    t0, st0, wrap = start
    v_sc, t_sc, eps_t = sc
    lm, a, (mt, mu) = p.max_length_m, p.axle_radius_m, _masses(p)
    if p.initial_angular_rate_radps == 0.0:
        speed = -wrap * Fraction(a) * Fraction(p.initial_spin_radps)
        boundary = lm if speed > 0 else events.CLEAR_RADII * a
        return events.neutral_branch(
            (t0, p.max_duration_s),
            st0,
            (speed, boundary, p.initial_length_m),
            p.samples_per_segment,
        )
    a_nd, mu_nd = a / lm, _positive("scaled mass", mu / mt)
    i_nd = events.scaled_inertia(p.axle_inertia_kgm2, mt, a)
    s_den = _positive("scaled inertia denominator", i_nd / mu_nd + 1.0)
    # T/(μV²/L) = [I/(I + μa²)] (l/L) (theta' L/V)².
    tc = i_nd / (i_nd + mu_nd)

    def rhs(_t: float, u: np.ndarray) -> np.ndarray:
        l_n, _, td, w_n = u
        d_td = wrap * (2.0 * w_n - a_nd * td) * td / l_n
        vals = [-wrap * (w_n - a_nd * td), td, d_td, -wrap * l_n * td**2 / s_den]
        return np.array(vals)

    u0 = np.array([st0[0] / lm, st0[1], st0[2] * t_sc, st0[3] * a / v_sc])
    span = events.solver_span(t0, p.max_duration_s, t_sc)
    dl0, _, dtd0, dw0 = (float(x) for x in rhs(span[0], u0))
    d2l0 = -wrap * (dw0 - a_nd * dtd0)
    clearance = last_length = None
    if wrap * st0[3] > wrap * st0[2]:
        clearance, last_length = inbound_clearance(p, mu, t0, float(st0[0]))
    launch_wrap = _wrap(p.wrap_side, p.initial_spin_radps)
    launch = t0 == 0 and wrap == launch_wrap
    returning = not launch and st0[0] == lm
    extension = None
    if clearance is None and last_length is None and (launch or returning):
        extension_at = launch_extension if launch else rewind_extension
        extension, last_length = extension_at(p, mu, launch_wrap)
        if returning and extension is not None and extension <= t0:
            raise YoyoLabError("cannot resolve consecutive extension times")
    if (arrival := clearance or extension) is not None:
        span = events.solver_span(t0, arrival, t_sc)
    guard = span[0] if u0[0] >= 1.0 and dl0 < 0.0 else None
    evs = events.branch_events(guard, tc, eps_t, launch or returning)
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
    reason, end = events.resolve_event(sol.t_events), float(sol.t[-1])
    slt = None
    if reason == "slack":
        limit = min(p.max_duration_s, max(t0, end * t_sc))
        slt = _confirmed_slack(
            (t0, limit),
            _bounded_dense_state(sol.sol, span[0], end),
            (t_sc, tc, eps_t),
        )
    stop = _branch_stop(reason, (t0, p.max_duration_s), (end, span[1], t_sc), slt)
    if reason == "horizon" and clearance is not None:
        reason, stop = "hand_clearance", clearance
    elif reason == "horizon" and extension is not None:
        reason = "turnaround"
        stop = stop if launch and stop / t_sc == span[1] else extension
    times, t_nd = events.branch_clock((t0, end), t_sc, p.samples_per_segment, stop)
    ue = sol.sol(t_nd).T
    if not np.all(np.isfinite(ue)):
        raise YoyoLabError("axle integration produced nonfinite dense output")
    with np.errstate(over="ignore", invalid="ignore"):
        cols = [ue[:, 0] * lm, ue[:, 1], ue[:, 2] / t_sc, ue[:, 3] * v_sc / a]
        states = np.column_stack(cols)
    if not np.all(np.isfinite(states)):
        raise YoyoLabError("dimensional branch state must be finite")
    # Keep the supplied SI boundary state through solver-scale round trips.
    if reason == "hand_clearance":
        states[-1, 0] = events.CLEAR_RADII * a
    elif last_length is not None and reason != "slack":
        states[-1, 0] = last_length
    states[0] = st0
    return times, states, reason, slt


def simulate_axle_yoyo(params: AxleYoyoParams) -> AxleYoyoRun:
    """Integrate the axle-winding Astronaut Yoyo model through turnaround and rewind."""
    if not isinstance(params, AxleYoyoParams):
        raise YoyoLabError(f"expected AxleYoyoParams, got {type(params).__name__}")
    s0 = _wrap(params.wrap_side, params.initial_spin_radps)
    l0, th0 = float(params.initial_length_m), params.initial_angle_rad
    td0, w0 = float(params.initial_angular_rate_radps), float(params.initial_spin_radps)
    st = np.array([l0, th0, td0, w0], dtype=float)
    a, iner = float(params.axle_radius_m), float(params.axle_inertia_kgm2)
    mt, mu = map(float, _masses(params))
    try:
        e0 = 0.5 * (mu * ((a * w0) ** 2 + (l0 * td0) ** 2) + iner * w0 * w0)
    except OverflowError as exc:
        raise YoyoLabError("launch energy outside the representable range") from exc
    if not (stationary := w0 == td0 == 0.0):
        _positive("launch energy", e0)
        v_sc = math.sqrt(_positive("launch speed squared", 2.0 * e0 / mt))
        t_sc = _positive("launch time", float(params.max_length_m) / v_sc)
    inbound = l0 == events.CLEAR_RADII * a and s0 * w0 > s0 * td0
    if inbound or stationary:
        end = 0.0 if inbound else params.max_duration_s
        ts = np.linspace(0.0, end, params.samples_per_segment)
        seg0 = (ts, np.tile(st, (len(ts), 1)), s0)
        stop = (0.0, None, "hand_clearance") if inbound else (None, None, "stationary")
        return _build_run(params, [seg0], None, stop)
    eps_t = slack_threshold_n(params, v_sc)
    segs: list[tuple[np.ndarray, np.ndarray, int]] = []
    t_cur, wrap, turn = 0.0, s0, None
    out: tuple[float | None, float | None, str] = (None, None, "horizon")
    threshold = _scaled_slack_threshold(params, v_sc) if td0 else 0.0
    sc = (v_sc, t_sc, threshold)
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
        out = (t_cur if reason == "hand_clearance" else None, slt, reason)
        break
    return _build_run(params, segs, turn, out)

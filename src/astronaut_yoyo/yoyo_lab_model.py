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

"""Axle-winding reference model for the Astronaut Yoyo Lab (Tools#6558).

An astronaut of mass ``q M`` and a station of mass ``M`` drift in zero g,
joined by a string wound on an axle of radius ``a`` and inertia ``I``. The state
is the free length ``l``, wrap side ``s`` in {-1, +1}, signed axle spin
``omega`` (positive CCW) and tangent-frame angle ``theta = arg(n)``, where
``n`` points from tangency to the hand and ``J`` rotates 90 degrees CCW.
Axle-to-hand displacement ``r = l n + s a J n`` has ``|r|^2 = l^2 + a^2`` and
no slip gives ``dl/dt = -s a (omega - dtheta/dt)``. Projecting
``mu r'' = -T n`` and ``I omega' = -s a T`` gives

    T = l theta'^2 / (1/mu + a^2/I),   l theta'' = s a (2 omega - theta') theta',
    omega' = -s a T / I.

``T >= 0`` on every taut branch so a grazing ``T == 0`` is not slack (slack is
confirmed only on strict entry into ``T < -eps_T``). At ``l = L_max`` the
elastic central attachment flips ``s``, copies ``omega``, keeps both body
positions continuous and reverses radial relative velocity. Inbound motion stops
at hand clearance ``l_min = 2 a``; if an out-of-range orbital load drives
``omega`` to zero before hand clearance, integration stops at the stall so spin
never reverses mid-flight. ``H_COM = mu (r x r') + I omega`` and
``E = (mu |r'|^2 + I omega^2) / 2`` are conserved. SI units, planar x-y frame,
SciPy DOP853; mirrored in ``web/yoyo_lab.js``. Spec: panel ``th_2db7a57432f0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

STATION_MASS_KG = 1000.0
DRIFT_MPS = (0.05, 0.0)
# Relative residual ceilings from the panel spec (th_2db7a57432f0).
TOLERANCES = {"linear": 1e-9, "angular": 1e-9, "energy": 1e-9}
# Advertised launch envelope shared with web/yoyo_lab.js and web/index.html.
# Every loaded run in this envelope reaches l_min = 2a before spin crosses zero.
ADVERTISED_LAUNCH_RANGE: dict[str, Any] = {
    "initial_length_m": (1.5, 4.0),
    "max_length_m": (2.5, 6.0),
    "axle_radius_m": (0.2, 0.5),
    "axle_inertia_kgm2": (20.0, 100.0),
    "mass_ratio": (0.02, 0.25),
    "initial_spin_radps": (-5.0, 5.0),
    "initial_orbital_rate_radps": 0.002,
}
_INTEGRATOR_RTOL = 1e-10
_INTEGRATOR_ATOL = 1e-12
_MAX_TURNAROUNDS = 64
_SLACK_RELATIVE = 1e-10
# (start, stop, wrap side, dense solution) of one taut integration segment.
Segment = tuple[float, float, int, Any]


class YoyoLabError(ValueError):
    """An input violates a physical precondition (fail closed)."""


def _perp(vector: np.ndarray) -> np.ndarray:
    """Rotate (..., 2) vectors 90 degrees counter-clockwise (J)."""
    return np.stack([-vector[..., 1], vector[..., 0]], axis=-1)


def _positive(name: str, value: object, *, high: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise YoyoLabError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and 0.0 < number <= high):
        raise YoyoLabError(f"{name} must be in (0, {high}], got {value!r}")
    return number


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise YoyoLabError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise YoyoLabError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class YoyoSetup:
    """Validated inputs of one run: geometry, masses, launch state and horizon."""

    initial_length_m: float = 3.0
    max_length_m: float = 5.0
    axle_radius_m: float = 0.25
    axle_inertia_kgm2: float = 25.0
    mass_ratio: float = 0.1
    initial_spin_radps: float = -3.0
    initial_orbital_rate_radps: float = 0.002
    wrap_side: int = 1
    duration_s: float = 20.0
    samples: int = 401

    def __post_init__(self) -> None:
        for name, high in (
            ("initial_length_m", 1e4),
            ("max_length_m", 1e4),
            ("axle_radius_m", 1e3),
            ("axle_inertia_kgm2", math.inf),
            ("mass_ratio", 1.0),
            ("duration_s", 1e5),
        ):
            object.__setattr__(
                self, name, _positive(name, getattr(self, name), high=high)
            )
        for name in ("initial_spin_radps", "initial_orbital_rate_radps"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if isinstance(self.wrap_side, bool) or self.wrap_side not in (-1, 1):
            raise YoyoLabError(f"wrap_side must be -1 or +1, got {self.wrap_side!r}")
        object.__setattr__(self, "wrap_side", int(self.wrap_side))
        if self.max_length_m <= self.initial_length_m:
            raise YoyoLabError("max_length_m must exceed initial_length_m")
        if self.initial_length_m <= 2.0 * self.axle_radius_m:
            raise YoyoLabError("initial_length_m must exceed the 2 a hand clearance")
        samples = self.samples
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
            raise YoyoLabError(f"samples must be an integer >= 2, got {samples!r}")


@dataclass(frozen=True)
class TurnaroundEvent:
    """One central-elastic turnaround at full extension ``l = L_max``."""

    time_s: float
    wrap_side_before: int
    wrap_side_after: int
    length_m: float
    spin_radps: float
    radial_velocity_before_mps: float
    radial_velocity_after_mps: float
    relative_speed_before_mps: float
    relative_speed_after_mps: float
    max_body_jump_m: float


@dataclass(frozen=True)
class YoyoRun:
    """Sampled trajectory plus conservation and event diagnostics."""

    setup: YoyoSetup
    mass_astronaut_kg: float
    mass_station_kg: float
    drift_mps: tuple[float, float]
    time_s: np.ndarray
    length_m: np.ndarray
    wrap_side: np.ndarray
    theta_rad: np.ndarray
    orbital_rate_radps: np.ndarray
    spin_radps: np.ndarray
    pos_astronaut: np.ndarray
    pos_station: np.ndarray
    vel_astronaut: np.ndarray
    vel_station: np.ndarray
    tension_n: np.ndarray
    angular_momentum_nms: np.ndarray
    kinetic_energy_j: np.ndarray
    turnarounds: tuple[TurnaroundEvent, ...]
    hand_contact_s: float | None
    spin_stall_s: float | None
    tether_slack: bool
    slack_at_s: float | None
    momentum_residual: float
    angular_residual: float
    energy_residual: float
    final_spin_radps: float


def _tension(length: float, rate: float, mu: float, a: float, inertia: float) -> float:
    """Taut-branch tension ``T = l theta'^2 / (1/mu + a^2/I)`` (>= 0)."""
    return length * rate**2 / (1.0 / mu + a * a / inertia)


def _derivatives(
    state: np.ndarray, wrap_side: int, mu: float, axle_radius: float, inertia: float
) -> np.ndarray:
    """Minimal-coordinate right-hand side ``[theta, theta', l, omega]'``."""
    _, orbital_rate, length, spin = state
    tension = _tension(length, orbital_rate, mu, axle_radius, inertia)
    return np.array(
        [
            orbital_rate,
            wrap_side
            * axle_radius
            * (2.0 * spin - orbital_rate)
            * orbital_rate
            / length,
            -wrap_side * axle_radius * (spin - orbital_rate),
            -wrap_side * axle_radius * tension / inertia,
        ]
    )


def _relative_state(
    state: np.ndarray, wrap_side: int, axle_radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Axle-to-hand displacement ``r`` and relative velocity ``r'``."""
    theta, orbital_rate, length, spin = state
    n = np.array([math.cos(theta), math.sin(theta)])
    jn = _perp(n)
    r = length * n + wrap_side * axle_radius * jn
    r_dot = -wrap_side * axle_radius * spin * n + length * orbital_rate * jn
    return r, r_dot


def _turnaround(
    state: np.ndarray, wrap_side: int, axle_radius: float, body_fraction: float
) -> tuple[np.ndarray, int, TurnaroundEvent]:
    """Apply the centrally elastic turn at ``L_max`` and record it."""
    length, spin = (float(x) for x in state[2:])
    r, r_dot = _relative_state(state, wrap_side, axle_radius)
    direction = r / float(np.linalg.norm(r))
    radial = float(r_dot @ direction)
    r_dot_new = r_dot - 2.0 * radial * direction
    side_after = -wrap_side
    n_new = (length * r - side_after * axle_radius * _perp(r)) / (
        length * length + axle_radius * axle_radius
    )
    theta_new = math.atan2(float(n_new[1]), float(n_new[0]))
    orbital_rate_new = float(r_dot_new @ _perp(n_new)) / length
    r_rebuilt = length * n_new + side_after * axle_radius * _perp(n_new)
    jump = float(np.linalg.norm(r_rebuilt - r))
    event = TurnaroundEvent(
        time_s=0.0,
        wrap_side_before=wrap_side,
        wrap_side_after=side_after,
        length_m=length,
        spin_radps=spin,
        radial_velocity_before_mps=radial,
        radial_velocity_after_mps=float(r_dot_new @ direction),
        relative_speed_before_mps=float(np.linalg.norm(r_dot)),
        relative_speed_after_mps=float(np.linalg.norm(r_dot_new)),
        max_body_jump_m=jump * body_fraction,
    )
    return np.array([theta_new, orbital_rate_new, length, spin]), side_after, event


def _events(setup: YoyoSetup) -> tuple[Any, ...]:
    """Build directional SciPy event functions for extension, hand and stall."""
    hand_clearance = 2.0 * setup.axle_radius_m

    def full_extension(_t: float, y: np.ndarray) -> float:
        return float(y[2] - setup.max_length_m)

    def hand_event(_t: float, y: np.ndarray) -> float:
        return float(y[2] - hand_clearance)

    full_extension.direction = 1  # type: ignore[attr-defined]
    hand_event.direction = -1  # type: ignore[attr-defined]
    hand_event.terminal = True  # type: ignore[attr-defined]
    if setup.initial_spin_radps == 0.0:
        return (full_extension, hand_event)

    def spin_stall(_t: float, y: np.ndarray) -> float:
        return float(y[3])

    spin_stall.direction = -1 if setup.initial_spin_radps > 0.0 else 1  # type: ignore[attr-defined]
    spin_stall.terminal = True  # type: ignore[attr-defined]
    return (full_extension, hand_event, spin_stall)


def _integrate(
    setup: YoyoSetup, mu: float
) -> tuple[list[Segment], tuple[TurnaroundEvent, ...], float | None, float | None]:
    """Integrate segment by segment, applying turnaround jumps and stops."""
    radius, inertia = setup.axle_radius_m, setup.axle_inertia_kgm2
    astronaut = setup.mass_ratio * STATION_MASS_KG
    body_fraction = max(astronaut, STATION_MASS_KG) / (astronaut + STATION_MASS_KG)
    state = np.array(
        [
            0.0,
            setup.initial_orbital_rate_radps,
            setup.initial_length_m,
            setup.initial_spin_radps,
        ]
    )
    side = setup.wrap_side
    segments: list[Segment] = []
    turnarounds: list[TurnaroundEvent] = []
    events = _events(setup)
    start, guard = 0.0, 1e-12 * setup.duration_s

    for _ in range(_MAX_TURNAROUNDS + 1):
        solution = solve_ivp(
            lambda _t, y, side=side: _derivatives(y, side, mu, radius, inertia),
            (start, setup.duration_s),
            state,
            "DOP853",
            events=events,
            rtol=_INTEGRATOR_RTOL,
            atol=_INTEGRATOR_ATOL,
            dense_output=True,
        )
        if not solution.success:
            raise YoyoLabError(f"integration failed: {solution.message}")
        turn = float(solution.t_events[0][0]) if solution.t_events[0].size else None
        stop = float(solution.t_events[1][0]) if solution.t_events[1].size else None
        stall = (
            float(solution.t_events[2][0])
            if len(solution.t_events) > 2 and solution.t_events[2].size
            else None
        )
        if stop is not None and (
            (turn is None or stop <= turn) and (stall is None or stop <= stall)
        ):
            segments.append((start, stop, side, solution))
            return segments, tuple(turnarounds), stop, None
        if stall is not None and (turn is None or stall <= turn):
            segments.append((start, stall, side, solution))
            return segments, tuple(turnarounds), None, stall
        if turn is None:
            segments.append((start, setup.duration_s, side, solution))
            break
        if turn - start <= guard:
            raise YoyoLabError("turnaround event repeated without advancing time")
        segments.append((start, turn, side, solution))
        state, side, event = _turnaround(
            solution.y_events[0][0], side, radius, body_fraction
        )
        turnarounds.append(replace(event, time_s=turn))
        start = turn
    else:
        raise YoyoLabError(
            f"more than {_MAX_TURNAROUNDS} turnarounds: chattering bounce"
        )
    return segments, tuple(turnarounds), None, None


def _sample(
    segments: list[Segment], samples: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the segment dense outputs on a uniform grid over the run."""
    times = np.linspace(0.0, segments[-1][1], samples)
    states = np.empty((samples, 4))
    sides = np.empty(samples, dtype=int)
    for index, (start, stop, side, solution) in enumerate(segments):
        last = index == len(segments) - 1
        mask = (times >= start) & ((times <= stop) if last else (times < stop))
        states[mask] = solution.sol(times[mask]).T
        sides[mask] = side
    return times, states, sides


def _slack_time(tension: np.ndarray, times: np.ndarray, epsilon: float) -> float | None:
    """First strict entry into ``T < -eps_T``; grazing zeros are not slack."""
    for value, time in zip(tension, times, strict=True):
        if value < -epsilon:
            return float(time)
    return None


def simulate(setup: YoyoSetup) -> YoyoRun:
    """Integrate one yoyo manoeuvre; see the module docstring for the model."""
    radius, inertia = setup.axle_radius_m, setup.axle_inertia_kgm2
    astronaut, station = setup.mass_ratio * STATION_MASS_KG, STATION_MASS_KG
    total = astronaut + station
    mu = astronaut * station / total
    segments, turnarounds, contact, stall = _integrate(setup, mu)
    times, states, sides = _sample(segments, setup.samples)
    theta, orbital_rate, length, spin = states.T
    n = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    jn = _perp(n)
    r = length[:, None] * n + (sides * radius)[:, None] * jn
    r_dot = (-sides * radius * spin)[:, None] * n + (length * orbital_rate)[
        :, None
    ] * jn
    drift = np.asarray(DRIFT_MPS)
    vel_astronaut = drift + (station / total) * r_dot
    vel_station = drift - (astronaut / total) * r_dot
    tension = length * orbital_rate**2 / (1.0 / mu + radius * radius / inertia)
    angular = mu * length**2 * orbital_rate + (mu * radius**2 + inertia) * spin
    energy = 0.5 * mu * np.sum(r_dot**2, axis=1) + 0.5 * inertia * spin**2
    energy0 = float(energy[0])
    speed_scale = math.sqrt(2.0 * energy0 / total) if energy0 > 0.0 else 0.0
    if speed_scale > 0.0:
        momentum = astronaut * vel_astronaut + station * vel_station
        momentum_residual = float(
            np.max(np.linalg.norm(momentum - momentum[0], axis=1))
            / (total * speed_scale)
        )
        angular_residual = float(
            np.max(np.abs(angular - angular[0]))
            / (total * setup.max_length_m * speed_scale)
        )
        energy_residual = float(np.max(np.abs(energy - energy0)) / energy0)
    else:
        momentum_residual = angular_residual = energy_residual = 0.0
    tension_scale = max(
        mu * speed_scale**2 / setup.max_length_m,
        mu * radius * setup.initial_spin_radps**2,
    )
    slack_at = _slack_time(tension, times, _SLACK_RELATIVE * tension_scale)
    return YoyoRun(
        setup=setup,
        mass_astronaut_kg=astronaut,
        mass_station_kg=station,
        drift_mps=DRIFT_MPS,
        time_s=times,
        length_m=length,
        wrap_side=sides,
        theta_rad=theta,
        orbital_rate_radps=orbital_rate,
        spin_radps=spin,
        pos_astronaut=(station / total) * r,
        pos_station=-(astronaut / total) * r,
        vel_astronaut=vel_astronaut,
        vel_station=vel_station,
        tension_n=tension,
        angular_momentum_nms=angular,
        kinetic_energy_j=energy,
        turnarounds=turnarounds,
        hand_contact_s=contact,
        spin_stall_s=stall,
        tether_slack=slack_at is not None,
        slack_at_s=slack_at,
        momentum_residual=momentum_residual,
        angular_residual=angular_residual,
        energy_residual=energy_residual,
        final_spin_radps=float(spin[-1]),
    )

"""Pure-Python reference kernel for a Hooke/Cardan universal joint (#6407).

The kernel is the float64 reference the Universal-Joint Pendulum Lab can be
cross-checked against. It models a single lossless universal joint whose
output shaft is bent off-plane by ``beta`` from the input shaft.

Phase convention
----------------
``phi1 = 0`` is the input-yoke orientation at which the output shaft runs
fastest, so the transmission ratio is::

    R(phi1, beta) = cos(beta) / (1 - sin(beta)**2 * cos(phi1)**2)

with ``R(0, beta) = sec(beta)`` and ``R(pi/2, beta) = cos(beta)``. A lab that
uses the ``sin(phi1)**2`` form is the same curve shifted by ``pi/2``.

Contracts are explicit ``if ...: raise`` guards (never ``assert``), so they
hold under ``python -O``. Every violation raises
:class:`UniversalJointContractError`, a :class:`ValueError` subclass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "MAX_BEND_RAD",
    "MIN_CYCLE_SAMPLES",
    "UJointCycleSummary",
    "UJointTransferState",
    "UniversalJointContractError",
    "evaluate_ujoint_transfer",
    "sweep_ujoint_cycle",
    "transmission_ratio",
]

# Keeps cos(beta) away from zero: at beta = pi/2 the joint locks (gimbal lock).
MAX_BEND_RAD = math.pi / 2.0 - 1e-3
MIN_CYCLE_SAMPLES = 16
# Relative tolerance for lossless power balance (UpstreamDrift#16735).
_POWER_RESIDUAL_RTOL = 1e-12


class UniversalJointContractError(ValueError):
    """Raised when a universal-joint kernel pre- or postcondition fails."""


@dataclass(frozen=True, slots=True)
class UJointTransferState:
    """Instantaneous transfer across the joint for one input state."""

    ratio: float
    omega2_rad_s: float
    tau2_nm: float
    ke_distal_j: float
    power_in_w: float
    power_out_w: float
    constraint_torque_nm: tuple[float, float, float]
    constraint_torque_norm_nm: float


@dataclass(frozen=True, slots=True)
class UJointCycleSummary:
    """Ratio statistics over one uniform input revolution."""

    beta_rad: float
    n_samples: int
    min_ratio: float
    max_ratio: float
    mean_ratio: float


def _require_float64(name: str, value: object) -> float:
    """Return ``value`` as a finite float; reject bools and non-reals."""
    if isinstance(value, (bool, np.bool_)):
        raise UniversalJointContractError(f"{name} must be real, not bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise UniversalJointContractError(f"{name} must be a real number")
    result = float(np.float64(value))
    if not math.isfinite(result):
        raise UniversalJointContractError(f"{name} must be finite, got {result}")
    return result


def _require_bend(beta_rad: object) -> float:
    beta = _require_float64("beta_rad", beta_rad)
    if abs(beta) > MAX_BEND_RAD:
        raise UniversalJointContractError(
            f"|beta_rad| must be <= {MAX_BEND_RAD} (gimbal lock), got {beta}"
        )
    return beta


def _egress(name: str, value: float) -> float:
    """Normalize ``-0.0`` to ``+0.0`` and require a finite result."""
    result = 0.0 if value == 0.0 else float(value)
    if not math.isfinite(result):
        raise UniversalJointContractError(f"{name} is not finite: {result}")
    return result


def _ratio(phi1: float | np.ndarray, beta: float) -> np.float64 | np.ndarray:
    """Closed-form ratio; vectorised over ``phi1`` (shared by scalar and sweep)."""
    sin_beta = math.sin(beta)
    cos_phi = np.cos(phi1)
    return math.cos(beta) / (1.0 - sin_beta * sin_beta * cos_phi * cos_phi)


def transmission_ratio(phi1_rad: float, beta_rad: float) -> float:
    """Return the output/input angular-velocity ratio ``omega2 / omega1``.

    Preconditions: both arguments are finite reals (not bool) and
    ``|beta_rad| <= MAX_BEND_RAD``.
    Postcondition: ``cos(beta) <= R <= sec(beta)`` and ``R > 0``.
    """
    phi1 = _require_float64("phi1_rad", phi1_rad)
    beta = _require_bend(beta_rad)
    return _egress("ratio", float(_ratio(phi1, beta)))


def _constraint_torque(
    tau1: float, tau2: float, beta: float
) -> tuple[float, float, float]:
    """Reaction torque ``tau2*u2 - tau1*u1`` with u1 = x and u2 in the x-y plane."""
    return (
        _egress("constraint_torque_x", tau2 * math.cos(beta) - tau1),
        _egress("constraint_torque_y", tau2 * math.sin(beta)),
        0.0,
    )


def _check_power_balance(power_in: float, power_out: float) -> None:
    residual = abs(power_in - power_out)
    if residual > _POWER_RESIDUAL_RTOL * max(1.0, abs(power_in)):
        raise UniversalJointContractError(f"power residual {residual} exceeds bound")


def evaluate_ujoint_transfer(
    phi1_rad: float,
    beta_rad: float,
    omega1_rad_s: float,
    tau1_nm: float,
    inertia2_kg_m2: float,
) -> UJointTransferState:
    """Transfer input rate and torque across a lossless universal joint.

    Preconditions: all arguments finite reals (not bool),
    ``|beta_rad| <= MAX_BEND_RAD`` and ``inertia2_kg_m2 > 0``.
    Postconditions: ``omega2 = R*omega1``, ``tau2 = tau1/R``, distal kinetic
    energy ``0.5*I2*omega2**2 >= 0`` and ``|P_in - P_out| <= 1e-12*max(1, |P_in|)``.
    """
    ratio = transmission_ratio(phi1_rad, beta_rad)
    beta = _require_bend(beta_rad)
    omega1 = _require_float64("omega1_rad_s", omega1_rad_s)
    tau1 = _require_float64("tau1_nm", tau1_nm)
    inertia2 = _require_float64("inertia2_kg_m2", inertia2_kg_m2)
    if inertia2 <= 0.0:
        raise UniversalJointContractError("inertia2_kg_m2 must be > 0")
    omega2 = _egress("omega2_rad_s", ratio * omega1)
    tau2 = _egress("tau2_nm", tau1 / ratio)
    power_in = _egress("power_in_w", tau1 * omega1)
    power_out = _egress("power_out_w", tau2 * omega2)
    _check_power_balance(power_in, power_out)
    torque = _constraint_torque(tau1, tau2, beta)
    return UJointTransferState(
        ratio=ratio,
        omega2_rad_s=omega2,
        tau2_nm=tau2,
        ke_distal_j=_egress("ke_distal_j", 0.5 * inertia2 * omega2 * omega2),
        power_in_w=power_in,
        power_out_w=power_out,
        constraint_torque_nm=torque,
        constraint_torque_norm_nm=_egress(
            "constraint_torque_norm_nm", math.hypot(*torque)
        ),
    )


def sweep_ujoint_cycle(beta_rad: float, n_samples: int = 1024) -> UJointCycleSummary:
    """Sample ``R`` over ``n_samples`` uniform phases in ``[0, 2*pi)``.

    Preconditions: ``|beta_rad| <= MAX_BEND_RAD`` and ``n_samples`` is an
    ``int`` (not bool) ``>= MIN_CYCLE_SAMPLES``.
    Postcondition: the cycle mean approaches 1 (the shafts complete the same
    number of turns); with ``n_samples`` divisible by 4 the sampled extrema
    are ``cos(beta)`` and ``sec(beta)``.
    """
    beta = _require_bend(beta_rad)
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(
        n_samples, (int, np.integer)
    ):
        raise UniversalJointContractError("n_samples must be an int")
    if n_samples < MIN_CYCLE_SAMPLES:
        raise UniversalJointContractError(f"n_samples must be >= {MIN_CYCLE_SAMPLES}")
    phases = np.arange(int(n_samples), dtype=np.float64) * (2.0 * math.pi / n_samples)
    ratios = np.asarray(_ratio(phases, beta))
    return UJointCycleSummary(
        beta_rad=_egress("beta_rad", beta),
        n_samples=int(n_samples),
        min_ratio=_egress("min_ratio", float(ratios.min())),
        max_ratio=_egress("max_ratio", float(ratios.max())),
        mean_ratio=_egress("mean_ratio", float(ratios.mean())),
    )

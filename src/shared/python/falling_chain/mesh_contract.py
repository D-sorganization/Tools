"""Design-by-Contract validation and panel thresholds for Falling-Chain meshes.

Validates planar chain inputs (link lengths, point masses, initial positions,
initial velocities, pinned supports, and gravity) against the Panel
``th_2db7a57432f0`` invariants before RATTLE integration.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

# Panel th_2db7a57432f0 acceptance thresholds (relative to the named scale).
POSITION_DEFECT_TOL = 1e-12  # max |2*C_i| / d_i^2 after Newton-SHAKE
DRIFT_TOL = 1e-10  # max relative link-length drift over a run
TANGENCY_TOL = 1e-10  # max |J v| / (d * V_c) over a run
RESIDUAL_TOL = 1e-6  # energy / linear / angular conservation residual

_MAX_DT_S = 2.0e-2
_MAX_STEPS = 50_000
_MAX_GRAVITY_MPS2 = 1.0e3
_STANDARD_GRAVITY_MPS2 = 9.80665


class FallingChainError(ValueError):
    """An input violates a physical precondition, or a stage failed to close."""


def validate_scalar(name: str, value: object) -> float:
    """Validate that ``value`` is a finite real number (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FallingChainError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(value):
        raise FallingChainError(f"{name} must be finite, got {value!r}")
    return float(value)


def integration_grid(dt_s: float, duration_s: float) -> tuple[float, int, float]:
    """Validate the complete RATTLE grid before allocating a trajectory.

    Returns:
        Nominal timestep, number of steps and actual final timestep in seconds.

    Raises:
        FallingChainError: The grid exceeds the budget or a position kick
            loses its coefficient in binary64.
    """
    dt = validate_scalar("dt_s", dt_s)
    duration = validate_scalar("duration_s", duration_s)
    if not 0.0 < dt <= _MAX_DT_S:
        raise FallingChainError(f"dt_s must be in (0, {_MAX_DT_S}], got {dt}")
    if duration <= 0 or duration > _MAX_STEPS * dt:
        raise FallingChainError(f"duration_s must be in (0, {_MAX_STEPS * dt}]")
    # Compare grid times directly. Division can round an off-grid endpoint
    # onto an integer or put an exact endpoint just above one.
    whole = math.floor(duration / dt)
    steps = whole + int(whole * dt < duration)
    if not 1 <= steps <= _MAX_STEPS:
        raise FallingChainError(
            f"step count must be in [1, {_MAX_STEPS}], got {duration / dt:g}"
        )
    last = dt if steps * dt == duration else duration - (steps - 1) * dt
    # A positive velocity kick can survive even when gravity and the
    # Newton-SHAKE corrections have both lost their position coefficient.
    if last <= 0.0 or 0.5 * last * last == 0.0:
        raise FallingChainError("dt_s must resolve 0.5 * dt_s² on every step")
    return dt, steps, last


def _positive_series(name: str, values: object) -> np.ndarray:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise FallingChainError(f"{name} must be a sequence of real numbers")
    out = np.array([validate_scalar(f"{name}[{k}]", x) for k, x in enumerate(values)])
    if out.size == 0 or np.any(out <= 0.0):
        raise FallingChainError(f"{name} entries must all be strictly positive")
    return out


def _pair_series(name: str, values: object, count: int) -> np.ndarray:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise FallingChainError(f"{name} must be a sequence of {count} (x, y) pairs")
    if len(values) != count:
        raise FallingChainError(f"{name} must have {count} pairs, got {len(values)}")
    out = np.empty((count, 2))
    for k, pair in enumerate(values):
        not_pair = isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence)
        if not_pair or len(pair) != 2:
            raise FallingChainError(f"{name}[{k}] must be an (x, y) pair, got {pair!r}")
        x0, y0 = pair[0], pair[1]
        out[k] = (
            validate_scalar(f"{name}[{k}][0]", x0),
            validate_scalar(f"{name}[{k}][1]", y0),
        )
    return out


def _optional_pair_series(name: str, values: object, count: int) -> np.ndarray:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise FallingChainError(f"{name} must be a sequence of {count} (x, y) pairs")
    if len(values) == 0:
        return np.zeros((count, 2))
    return _pair_series(name, values, count)


@contextmanager
def checked_arithmetic() -> Iterator[None]:
    """Report unrepresentable arithmetic through the mesh and solver contract."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            yield
    except (FloatingPointError, OverflowError) as exc:
        raise FallingChainError("unrepresentable chain arithmetic") from exc


def squared_length_bounds(lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the fixed Newton-SHAKE reference and tolerance for each link.

    Args:
        lengths: Validated positive link lengths in metres.

    Returns:
        Squared lengths and finite positive absolute defect limits in m².

    Raises:
        FallingChainError: A bound cannot be represented in binary64.
    """
    # A subnormal limit may still be positive. Check the rounded value directly
    # so the caller's underflow mode cannot change the accepted mesh range.
    with checked_arithmetic(), np.errstate(under="ignore"):
        squared = lengths * lengths
        limits = POSITION_DEFECT_TOL * squared
    if not np.all(np.isfinite(limits) & (limits > 0.0)):
        raise FallingChainError("unrepresentable squared-length tolerance")
    return squared, limits


def conservation_scales(
    mass: float, length: float, speed: float
) -> tuple[float, float, float]:
    """Return energy, momentum and angular momentum scales for a validated mesh."""
    momentum = mass * speed
    scales = momentum * speed, momentum, momentum * length
    if speed and not all(math.isfinite(value) and value > 0 for value in scales):
        raise FallingChainError("unrepresentable conservation scale")
    return scales


def characteristic_speed(
    d: np.ndarray, mass: np.ndarray, vel: np.ndarray, gravity: float
) -> float:
    """Panel speed sqrt(max(g*L, 2*K_0/M)), zero only at rest without gravity."""
    with checked_arithmetic():
        total_mass = float(mass.sum())
        kinetic0 = 0.5 * float(np.sum(mass[:, None] * vel**2))
        grav_scale = gravity * float(d.sum())
        vel_scale = 2.0 * kinetic0 / total_mass
    if not kinetic0 and np.any(vel):
        raise FallingChainError("nonzero motion lost in kinetic energy")
    speed = math.sqrt(max(grav_scale, vel_scale))
    if not math.isfinite(speed) or (not speed and (gravity or kinetic0)):
        raise FallingChainError("unrepresentable characteristic speed")
    return speed


def _validate_initial_constraints(
    d: np.ndarray, pos: np.ndarray, vel: np.ndarray, v_c: float
) -> None:
    """Reject initial positions or velocities that violate the bilateral links."""
    e0 = pos[1:] - pos[:-1]
    chord = np.linalg.norm(e0, axis=1)
    if np.any(np.abs(chord - d) > DRIFT_TOL * d):
        raise FallingChainError("initial positions violate link lengths")
    rel_vel = np.einsum("ij,ij->i", e0, vel[1:] - vel[:-1])
    if np.any(np.abs(rel_vel) > TANGENCY_TOL * d * v_c):
        raise FallingChainError("initial velocities violate link tangency J v = 0")


def _validate_pins(
    pinned: object,
    pos: np.ndarray,
    vel: np.ndarray,
) -> dict[int, np.ndarray]:
    """Validate pinned support mapping and confirm pinned nodes start fixed at rest."""
    if not isinstance(pinned, Mapping):
        kind = type(pinned).__name__
        raise FallingChainError(
            f"pinned must be a mapping of node index to (x, y) anchor, got {kind}"
        )
    pins: dict[int, np.ndarray] = {}
    for index, anchor in pinned.items():
        if isinstance(index, bool) or not isinstance(index, int):
            raise FallingChainError(f"pinned index must be an int, got {index!r}")
        if not 0 <= index < pos.shape[0]:
            raise FallingChainError(
                f"pinned index {index} outside 0..{pos.shape[0] - 1}"
            )
        fixed = _pair_series(f"pinned[{index}]", (anchor,), 1)[0]
        # Fixed coordinates are prescribed. Scaling their tolerance by the world
        # origin can admit an unrecorded displacement of a whole link.
        if not np.array_equal(pos[index], fixed):
            raise FallingChainError(f"pinned node {index} must start at its anchor")
        if np.any(vel[index] != 0.0):
            raise FallingChainError(f"pinned node {index} must start at rest")
        pins[index] = fixed
    return pins


@dataclass(frozen=True)
class ChainMesh:
    """A validated planar chain of ``len(lengths_m) + 1`` point-mass nodes."""

    lengths_m: Sequence[float]
    masses_kg: Sequence[float]
    positions: Sequence[Sequence[float]]
    velocities: Sequence[Sequence[float]] = ()
    pinned: Mapping[int, Sequence[float]] = field(default_factory=dict)
    gravity_mps2: float = _STANDARD_GRAVITY_MPS2

    def __post_init__(self) -> None:
        mesh_arrays(self)


def mesh_arrays(
    mesh: ChainMesh,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, dict[int, np.ndarray]
]:
    """Validate the Design-by-Contract mesh.

    Returns ``(lengths, masses, positions, velocities, gravity, pins)``;
    raises FallingChainError on non-numeric, bool, NaN, inf, non-positive,
    count-mismatch, inconsistent link geometry/tangency, or invalid pinned inputs.
    """
    d = _positive_series("lengths_m", mesh.lengths_m)
    mass = _positive_series("masses_kg", mesh.masses_kg)
    if mass.size != d.size + 1:
        raise FallingChainError(
            f"masses_kg needs {d.size + 1} entries (links + 1), got {mass.size}"
        )
    pos = _pair_series("positions", mesh.positions, mass.size)
    vel = _optional_pair_series("velocities", mesh.velocities, mass.size)
    gravity = validate_scalar("gravity_mps2", mesh.gravity_mps2)
    if not 0.0 <= gravity <= _MAX_GRAVITY_MPS2:
        raise FallingChainError(f"gravity_mps2 out of physical range: {gravity}")
    pins = _validate_pins(mesh.pinned, pos, vel)
    v_c = characteristic_speed(d, mass, vel, gravity)
    with checked_arithmetic():
        _validate_initial_constraints(d, pos, vel, v_c)
    return d, mass, pos, vel, gravity, pins

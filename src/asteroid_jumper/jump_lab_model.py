"""Closed-form reference for the Asteroid Jump Lab (Tools#6405).

A jumper of mass ``mass_ratio * M`` pushes off a uniform sphere of mass ``M``
with impulse ``J`` whose force line is offset ``d`` from the asteroid centre.
SI units, float64. The same formulas run in ``web/jump_lab.js`` (checked for
parity in the tests) and the free-body control follows UpstreamDrift#16736
(Run 1): ellipsoid ``I = m (a_j^2 + a_k^2) / 5``, self-similar mass scaling
``|dv| ~ eta^-1`` and ``|omega| ~ eta^(-5/3)``. Source explainer: the Muse
"Asteroid Jump / launcher physics" page cited in #6405.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

G_SI = 6.67430e-11  # m^3 kg^-1 s^-2 (CODATA 2018)
_MAX_MASS_RATIO = 1.0


class JumpLabError(ValueError):
    """An input violates a physical precondition (fail closed)."""


def _finite(name: str, value: float, *, low: float, strict: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise JumpLabError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < low or (strict and value == low):
        raise JumpLabError(f"{name} out of range: {value!r}")
    return value


@dataclass(frozen=True)
class JumpResult:
    """Outcome of one jump (SI)."""

    jumper_mass_kg: float
    asteroid_mass_kg: float
    jumper_speed_mps: float
    asteroid_recoil_mps: float
    relative_speed_mps: float
    escape_relative_speed_mps: float
    asteroid_angular_impulse_nms: float
    asteroid_spin_radps: float
    outcome: str  # "escapes" | "re-lands"
    apex_radius_m: float  # inf when the jumper escapes


def solve_jump(
    mass_ratio: float,
    impulse_ns: float,
    force_line_offset_m: float,
    radius_m: float,
    density_kg_m3: float,
) -> JumpResult:
    """Momentum-conserving jump from the surface of a uniform sphere.

    The jumper leaves with ``J / m`` and the asteroid recoils with ``J / M``;
    the pair escapes when the *relative* speed reaches ``sqrt(2 G (M + m) / R)``.
    A force line offset ``d`` from the centre launches at ``asin(d / R)`` from
    radial, so the relative orbit carries ``h = v_rel d``; a bound jumper rises
    to the apoapsis fixed by energy and ``h`` (``R / (1 - (v / v_esc)^2)`` at
    ``d = 0``; ``R`` itself for a sub-circular tangential launch).
    """
    ratio = _finite("mass_ratio", mass_ratio, low=0.0)
    if ratio > _MAX_MASS_RATIO:
        raise JumpLabError(f"mass_ratio must be <= {_MAX_MASS_RATIO}")
    impulse = _finite("impulse_ns", impulse_ns, low=0.0, strict=False)
    radius = _finite("radius_m", radius_m, low=0.0)
    density = _finite("density_kg_m3", density_kg_m3, low=0.0)
    offset = _finite("force_line_offset_m", force_line_offset_m, low=0.0, strict=False)
    if offset > radius:
        raise JumpLabError("force_line_offset_m must not exceed radius_m")

    m_ast = 4.0 / 3.0 * math.pi * radius**3 * density
    m_jmp = ratio * m_ast
    v_jmp = impulse / m_jmp
    v_ast = impulse / m_ast
    v_rel = v_jmp + v_ast
    v_esc = math.sqrt(2.0 * G_SI * (m_ast + m_jmp) / radius)
    angular = impulse * offset
    spin = angular / (0.4 * m_ast * radius**2)
    escapes = v_rel >= v_esc
    apex = math.inf if escapes else _apoapsis_m(v_rel, offset, radius, v_esc)
    return JumpResult(
        m_jmp, m_ast, v_jmp, v_ast, v_rel, v_esc, angular, spin,
        "escapes" if escapes else "re-lands", apex,
    )  # fmt: skip


def _apoapsis_m(v_rel: float, offset: float, radius: float, v_esc: float) -> float:
    """Larger root of ``eps r^2 + mu r - h^2 / 2 = 0`` for a bound launch at ``R``."""
    mu = 0.5 * v_esc**2 * radius
    eps = 0.5 * v_rel**2 - mu / radius  # < 0: bound
    h = v_rel * offset
    # The discriminant is analytically 0 for a circular launch (d = R and
    # v_rel = sqrt(mu / R)); clamp so float64 round-off cannot go negative.
    disc = max(0.0, mu**2 + 2.0 * eps * h**2)
    r_apo = (mu + math.sqrt(disc)) / (-2.0 * eps)
    # R lies between the roots, so r_apo >= R; max() only absorbs round-off.
    return max(radius, r_apo)


@dataclass(frozen=True)
class ControlResult:
    """Run 1 free-body control response to one impulse (UpstreamDrift#16736)."""

    delta_v_mps: float
    angular_impulse_nms: float
    omega_radps: float


def free_body_control(
    mass_ratio: float,
    impulse_ns: float,
    lever_arm_m: float,
    ref_mass_kg: float,
    ref_radii_m: tuple[float, float, float],
) -> ControlResult:
    """Free body of mass ``eta m_ref``, radii ``eta^(1/3) a_ref``, impulse ``J``.

    The lever arm ``r_off`` is perpendicular to ``J``; the torque axis is the
    ellipsoid axis ``y``, so ``I_y = m (a_x^2 + a_z^2) / 5`` (principal frame).

    Raises:
        JumpLabError: If any scalar is non-finite or out of range, or
            ``ref_radii_m`` is not a sequence of three positive finite radii.
    """
    eta = _finite("mass_ratio", mass_ratio, low=0.0)
    impulse = _finite("impulse_ns", impulse_ns, low=0.0, strict=False)
    lever = _finite("lever_arm_m", lever_arm_m, low=0.0, strict=False)
    mass = eta * _finite("ref_mass_kg", ref_mass_kg, low=0.0)
    if not isinstance(ref_radii_m, Sequence) or isinstance(ref_radii_m, str | bytes):
        raise JumpLabError(f"ref_radii_m must be a 3-sequence, got {ref_radii_m!r}")
    if len(ref_radii_m) != 3:
        raise JumpLabError(f"ref_radii_m needs 3 semi-axes, got {len(ref_radii_m)}")
    a_x, _a_y, a_z = (
        eta ** (1.0 / 3.0) * _finite("ref_radii_m", r, low=0.0) for r in ref_radii_m
    )
    inertia = mass * (a_x**2 + a_z**2) / 5.0
    angular = lever * impulse
    return ControlResult(impulse / mass, angular, angular / inertia)

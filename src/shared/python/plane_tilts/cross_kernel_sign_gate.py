"""Cross-kernel sign and frame-orientation parity gate for Plane Tilts (#6383).

One float64 reference bridging the tilted-plane basis, d'Alembert hub
acceleration (``g - a_hub``), universal-joint axial roll and impact handoff, so
a sign or axis flip in one kernel cannot pass into the next. World frame: ``+X``
targetward, ``+Z`` up; the plane is ``X-Z`` rolled about ``+X`` by ``beta``.
Guards are explicit ``if ...: raise`` (``python -O`` safe); stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "BETA_MAX_RAD",
    "G0_M_S2",
    "CrossKernelHandoff",
    "CrossKernelInput",
    "CrossKernelParityError",
    "PlaneBasis",
    "UJointRollResult",
    "evaluate_cross_kernel_handoff",
    "plane_basis_from_vertical_tilt",
    "ujoint_axial_roll_handoff",
    "verify_cross_kernel_sign_parity",
]

G0_M_S2: float = 9.80665  # standard gravity, m/s^2
BETA_MAX_RAD: float = (math.pi / 2.0) - 1e-3  # keeps cos(beta) clear of zero

Vec3 = tuple[float, float, float]


class CrossKernelParityError(ValueError):
    """A precondition failed or a kernel output disagrees with the reference."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class PlaneBasis:
    """Right-handed tilted-plane basis and the gravity split it induces."""

    e_fwd: Vec3
    e_down: Vec3
    n_plane: Vec3
    det_r: float
    g_eff_m_s2: float
    g_perp_m_s2: float


@dataclass(frozen=True, slots=True)
class UJointRollResult:
    """Universal-joint output phase, transmission ratio and roll rate."""

    phi2_rad: float
    transmission_ratio: float
    omega_roll_rad_s: float


@dataclass(frozen=True, slots=True)
class CrossKernelInput:
    """SI inputs shared by the plane, U-joint and impact kernels."""

    tilt_from_vertical_rad: float
    hub_accel_world_m_s2: Vec3
    ujoint_phi1_rad: float
    ujoint_omega_in_rad_s: float
    l1_m: float
    l2_m: float
    theta1_dot_rad_s: float
    theta2_dot_rad_s: float
    effective_club_mass_kg: float
    ball_mass_kg: float
    restitution: float


@dataclass(frozen=True, slots=True)
class CrossKernelHandoff:
    """Reference outputs every kernel must agree with in sign and magnitude."""

    a_fwd_eff_m_s2: float
    a_down_eff_m_s2: float
    omega_roll_rad_s: float
    v_head_pre_m_s: float
    normal_impulse_n_s: float
    ball_launch_speed_m_s: float
    delta_energy_j: float
    flight_spin_axis_y: float
    flight_spin_axis_z: float


def _canon(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _f64(name: str, val: object, *, positive: bool = False) -> float:
    """Reject bool, non-real and non-finite values before float coercion."""
    if isinstance(val, bool):
        raise CrossKernelParityError("BOOL_NOT_ALLOWED", f"{name} must not be bool")
    if not isinstance(val, (int, float)):
        raise CrossKernelParityError("INVALID_SCALAR", f"{name}={val!r} invalid")
    try:
        num = float(val)
    except OverflowError as exc:
        raise CrossKernelParityError(
            "INVALID_SCALAR", f"{name}={val!r} overflows float64"
        ) from exc
    if not math.isfinite(num):
        raise CrossKernelParityError("INVALID_SCALAR", f"{name}={val!r} invalid")
    if positive and num <= 0.0:
        raise CrossKernelParityError("NON_POSITIVE", f"{name}={val} must be > 0")
    return _canon(num)


def _tilt(beta_rad: object) -> float:
    beta = _f64("beta_rad", beta_rad)
    if abs(beta) > BETA_MAX_RAD:
        raise CrossKernelParityError("TILT_SINGULARITY", f"|beta|={abs(beta)}")
    return beta


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def plane_basis_from_vertical_tilt(beta_rad: float) -> PlaneBasis:
    """Return the right-handed basis of a plane tilted ``beta`` from vertical.

    Raises:
        CrossKernelParityError: ``TILT_SINGULARITY`` if ``|beta| > BETA_MAX_RAD``;
            ``AXIS_SIGN_FLIP`` if ``det([e_fwd, e_down, n_plane]) != +1``.
    """
    beta = _tilt(beta_rad)
    sin_b, cos_b = _canon(math.sin(beta)), math.cos(beta)
    e_down: Vec3 = (0.0, sin_b, -cos_b)
    n_plane: Vec3 = (0.0, cos_b, sin_b)
    det_r = e_down[1] * n_plane[2] - e_down[2] * n_plane[1]  # e_fwd = +X
    if abs(det_r - 1.0) > 1e-12:  # float64 proper-rotation tolerance
        raise CrossKernelParityError("AXIS_SIGN_FLIP", f"det(R)={det_r} != +1")
    g_eff, g_perp = G0_M_S2 * cos_b, _canon(-G0_M_S2 * sin_b)  # g = -g0 Z
    return PlaneBasis((1.0, 0.0, 0.0), e_down, n_plane, det_r, g_eff, g_perp)


def ujoint_axial_roll_handoff(
    phi1_rad: float, beta_rad: float, omega_in_rad_s: float
) -> UJointRollResult:
    """Transmit a non-zero input spin through a U-joint bent by ``beta``.

    Raises:
        CrossKernelParityError: invalid scalars, ``TILT_SINGULARITY``,
            ``ZERO_INPUT_SPIN`` or ``ROLL_SIGN_FLIP``.
    """
    phi1 = _f64("phi1_rad", phi1_rad)
    cos_b = math.cos(_tilt(beta_rad))
    omega_in = _f64("omega_in_rad_s", omega_in_rad_s)
    if omega_in == 0.0:
        raise CrossKernelParityError("ZERO_INPUT_SPIN", "omega_in must be non-zero")
    ratio = cos_b / (1.0 - (1.0 - cos_b**2) * math.cos(phi1) ** 2)
    if ratio <= 0.0:
        raise CrossKernelParityError("ROLL_SIGN_FLIP", f"ratio={ratio} <= 0")
    phi2 = _canon(math.atan2(math.sin(phi1), cos_b * math.cos(phi1)))
    omega_roll = _f64("omega_roll_rad_s", ratio * omega_in)
    return UJointRollResult(phi2, ratio, omega_roll)


def _impact_terms(inp: CrossKernelInput) -> tuple[float, float, float, float]:
    """Return ``(v_head, impulse, ball_speed, delta_T)`` for a normal impact."""
    m_club = _f64("effective_club_mass_kg", inp.effective_club_mass_kg, positive=True)
    m_ball = _f64("ball_mass_kg", inp.ball_mass_kg, positive=True)
    inv_mass = _f64("inv_mass", 1.0 / m_club + 1.0 / m_ball, positive=True)
    e = _f64("restitution", inp.restitution)
    if not 0.0 <= e <= 1.0:
        raise CrossKernelParityError("RESTITUTION_OUT_OF_DOMAIN", f"e={e}")
    l1 = _f64("l1_m", inp.l1_m, positive=True)
    l2 = _f64("l2_m", inp.l2_m, positive=True)
    t1_dot = _f64("theta1_dot_rad_s", inp.theta1_dot_rad_s)
    t2_dot = _f64("theta2_dot_rad_s", inp.theta2_dot_rad_s)
    v_head = _f64("v_head_pre_m_s", l1 * t1_dot + l2 * t2_dot)
    if v_head <= 0.0:
        raise CrossKernelParityError("NON_TARGETWARD", f"v_head={v_head} <= 0")
    try:
        impulse = _f64("normal_impulse_n_s", (1.0 + e) * v_head / inv_mass)
        ball_speed = _f64("ball_launch_speed_m_s", impulse / m_ball)
        delta_t = _f64("delta_energy_j", -0.5 * (1.0 - e * e) * v_head**2 / inv_mass)
    except OverflowError as exc:
        raise CrossKernelParityError(
            "INVALID_SCALAR", "impact term overflows float64"
        ) from exc
    return v_head, impulse, ball_speed, delta_t


def evaluate_cross_kernel_handoff(inp: CrossKernelInput) -> CrossKernelHandoff:
    """Compute the reference plane -> hub -> U-joint -> impact -> flight handoff.

    Raises:
        CrossKernelParityError: on any violated precondition.
    """
    basis = plane_basis_from_vertical_tilt(inp.tilt_from_vertical_rad)
    hub = inp.hub_accel_world_m_s2
    if not isinstance(hub, tuple) or len(hub) != 3:
        raise CrossKernelParityError("INVALID_VECTOR", "hub accel must be a 3-tuple")
    a_x, a_y, a_z = (_f64(f"hub_accel[{i}]", v) for i, v in enumerate(hub))
    apparent: Vec3 = (-a_x, -a_y, -G0_M_S2 - a_z)
    roll = ujoint_axial_roll_handoff(
        inp.ujoint_phi1_rad, inp.tilt_from_vertical_rad, inp.ujoint_omega_in_rad_s
    )
    a_fwd = _f64("a_fwd_eff_m_s2", -a_x)
    a_down = _f64("a_down_eff_m_s2", _dot(apparent, basis.e_down))
    spin_axis = basis.n_plane[1:]  # flight spin axis is the plane normal
    impact = _impact_terms(inp)
    return CrossKernelHandoff(a_fwd, a_down, roll.omega_roll_rad_s, *impact, *spin_axis)


_PARITY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("HUB_ACCEL_SIGN_FLIP", ("a_fwd_eff_m_s2", "a_down_eff_m_s2")),
    ("ROLL_SIGN_FLIP", ("omega_roll_rad_s",)),
    ("IMPACT_SIGN_FLIP", ("v_head_pre_m_s", "normal_impulse_n_s")),
    ("IMPACT_SIGN_FLIP", ("ball_launch_speed_m_s", "delta_energy_j")),
    ("AXIS_SIGN_FLIP", ("flight_spin_axis_y", "flight_spin_axis_z")),
)


def verify_cross_kernel_sign_parity(
    inp: CrossKernelInput, cand: CrossKernelHandoff, *, abs_tol: float = 1e-9
) -> None:
    """Fail closed unless ``cand`` matches the reference handoff for ``inp``.

    Raises:
        CrossKernelParityError: ``INVALID_TOLERANCE`` or the code of the first
            kernel group whose sign or magnitude disagrees with the reference.
    """
    tol = _f64("abs_tol", abs_tol)
    if tol <= 0.0:
        raise CrossKernelParityError("INVALID_TOLERANCE", f"abs_tol={abs_tol}")
    ref = evaluate_cross_kernel_handoff(inp)
    for code, names in _PARITY_GROUPS:
        for name in names:
            want, got = getattr(ref, name), _f64(name, getattr(cand, name))
            sign_ok = abs(want) <= tol or (
                (want > 0.0) == (got > 0.0) and (want < 0.0) == (got < 0.0)
            )
            if not sign_ok or abs(got - want) > tol:
                raise CrossKernelParityError(code, f"{name}={got}, expected {want}")

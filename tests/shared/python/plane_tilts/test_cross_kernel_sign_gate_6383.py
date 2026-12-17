"""Cross-kernel sign and frame-orientation parity gate (Tools #6383)."""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from shared.python.plane_tilts.cross_kernel_sign_gate import (
    BETA_MAX_RAD,
    G0_M_S2,
    CrossKernelInput,
    CrossKernelParityError,
    evaluate_cross_kernel_handoff,
    plane_basis_from_vertical_tilt,
    ujoint_axial_roll_handoff,
    verify_cross_kernel_sign_parity,
)

pytestmark = pytest.mark.unit

_SRC_DIR = Path(__file__).resolve().parents[4] / "src"
_NOMINAL = CrossKernelInput(
    math.pi / 6.0, (3.0, 0.0, 2.0), 0.0, 10.0, 0.60, 1.10, 8.0, 25.0, 0.20, 0.05, 0.80
)


def _nominal_input(**overrides: object) -> CrossKernelInput:
    return dataclasses.replace(_NOMINAL, **overrides)  # type: ignore[arg-type]


@pytest.mark.parametrize("beta", [-1.2, -math.pi / 6.0, 0.0, 0.3, 1.5])
def test_tilted_basis_is_right_handed_and_projects_gravity(beta: float) -> None:
    basis = plane_basis_from_vertical_tilt(beta)
    assert math.isclose(basis.det_r, 1.0, abs_tol=1e-12)
    (fx, fy, fz), (dx, dy, dz) = basis.e_fwd, basis.e_down
    crossed = (fy * dz - fz * dy, fz * dx - fx * dz, fx * dy - fy * dx)
    for got, want in zip(crossed, basis.n_plane, strict=True):
        assert math.isclose(got, want, abs_tol=1e-12)
    assert math.isclose(basis.g_eff_m_s2, G0_M_S2 * math.cos(beta), abs_tol=1e-12)
    assert math.isclose(basis.g_perp_m_s2, -G0_M_S2 * math.sin(beta), abs_tol=1e-12)
    assert math.copysign(1.0, basis.g_perp_m_s2) == (1.0 if beta <= 0.0 else -1.0)


@pytest.mark.parametrize("phi", [-2.0, -0.4, 0.65, 1.3])
def test_ujoint_ratio_matches_phase_derivative_and_keeps_sign(phi: float) -> None:
    beta, step = math.pi / 6.0, 1e-6
    mid = ujoint_axial_roll_handoff(phi, beta, -12.0)
    plus = ujoint_axial_roll_handoff(phi + step, beta, -12.0)
    minus = ujoint_axial_roll_handoff(phi - step, beta, -12.0)
    derivative = (plus.phi2_rad - minus.phi2_rad) / (2.0 * step)
    assert math.isclose(derivative, mid.transmission_ratio, abs_tol=1e-9)
    assert mid.omega_roll_rad_s < 0.0


def test_nominal_handoff_sign_and_energy_parity() -> None:
    inp = _nominal_input()
    out = evaluate_cross_kernel_handoff(inp)
    cos_b, sin_b = math.cos(math.pi / 6.0), math.sin(math.pi / 6.0)
    basis = plane_basis_from_vertical_tilt(math.pi / 6.0)  # catches sin/cos swap
    assert math.isclose(basis.g_eff_m_s2, 8.492808026022665, abs_tol=1e-12)
    assert math.isclose(basis.g_perp_m_s2, -4.903325, abs_tol=1e-12)
    assert math.isclose(
        out.omega_roll_rad_s, 2.0 / math.sqrt(3.0) * 10.0, rel_tol=1e-15
    )
    assert math.isclose(out.a_fwd_eff_m_s2, -3.0, abs_tol=1e-12)
    assert math.isclose(out.a_down_eff_m_s2, (G0_M_S2 + 2.0) * cos_b, abs_tol=1e-12)
    assert out.a_down_eff_m_s2 > G0_M_S2 * cos_b  # upward hub accel adds load
    assert math.isclose(out.v_head_pre_m_s, 32.30, abs_tol=1e-12)
    assert math.isclose(out.normal_impulse_n_s, 2.3256, abs_tol=1e-12)
    assert math.isclose(out.ball_launch_speed_m_s, 46.512, abs_tol=1e-12)
    assert math.isclose(out.delta_energy_j, -7.511688, abs_tol=1e-12)
    assert math.isclose(out.flight_spin_axis_y, cos_b, abs_tol=1e-12)
    assert math.isclose(out.flight_spin_axis_z, sin_b, abs_tol=1e-12)
    verify_cross_kernel_sign_parity(inp, out)
    with pytest.raises(CrossKernelParityError, match="INVALID_TOLERANCE"):
        verify_cross_kernel_sign_parity(inp, out, abs_tol=0.0)
    assert (
        evaluate_cross_kernel_handoff(_nominal_input(restitution=1.0)).delta_energy_j
        == 0.0
    )


@pytest.mark.parametrize(
    ("field", "code"),
    [
        ("omega_roll_rad_s", "ROLL_SIGN_FLIP"),
        ("normal_impulse_n_s", "IMPACT_SIGN_FLIP"),
        ("ball_launch_speed_m_s", "IMPACT_SIGN_FLIP"),
        ("v_head_pre_m_s", "IMPACT_SIGN_FLIP"),
        ("delta_energy_j", "IMPACT_SIGN_FLIP"),
        ("a_fwd_eff_m_s2", "HUB_ACCEL_SIGN_FLIP"),
        ("a_down_eff_m_s2", "HUB_ACCEL_SIGN_FLIP"),
        ("flight_spin_axis_y", "AXIS_SIGN_FLIP"),
        ("flight_spin_axis_z", "AXIS_SIGN_FLIP"),
    ],
)
def test_verify_rejects_each_sign_flip(field: str, code: str) -> None:
    inp = _nominal_input()
    out = evaluate_cross_kernel_handoff(inp)
    flipped = dataclasses.replace(out, **{field: -getattr(out, field)})
    with pytest.raises(CrossKernelParityError, match=code):
        verify_cross_kernel_sign_parity(inp, flipped)


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"tilt_from_vertical_rad": math.pi / 2.0}, "TILT_SINGULARITY"),
        ({"tilt_from_vertical_rad": -BETA_MAX_RAD - 1e-9}, "TILT_SINGULARITY"),
        ({"restitution": float("nan")}, "INVALID_SCALAR"),
        ({"restitution": 1.2}, "RESTITUTION_OUT_OF_DOMAIN"),
        ({"l1_m": 0.0}, "NON_POSITIVE"),
        ({"ball_mass_kg": -1.0}, "NON_POSITIVE"),
        ({"theta2_dot_rad_s": float("inf")}, "INVALID_SCALAR"),
        ({"theta1_dot_rad_s": "8"}, "INVALID_SCALAR"),
        ({"ujoint_omega_in_rad_s": 0.0}, "ZERO_INPUT_SPIN"),
        ({"ujoint_phi1_rad": True}, "BOOL_NOT_ALLOWED"),
        ({"hub_accel_world_m_s2": (1.0, 2.0)}, "INVALID_VECTOR"),
        ({"hub_accel_world_m_s2": (1.0, True, 2.0)}, "BOOL_NOT_ALLOWED"),
        ({"theta1_dot_rad_s": -8.0, "theta2_dot_rad_s": -25.0}, "NON_TARGETWARD"),
    ],
)
def test_handoff_rejects_invalid_input(overrides: dict[str, object], code: str) -> None:
    with pytest.raises(ValueError, match=code) as info:
        evaluate_cross_kernel_handoff(_nominal_input(**overrides))
    assert isinstance(info.value, CrossKernelParityError) and info.value.code == code


def test_dbc_guards_hold_under_python_optimized_mode() -> None:
    code = (
        "import math, shared.python.plane_tilts.cross_kernel_sign_gate as g\n"
        "try: g.plane_basis_from_vertical_tilt(math.pi / 2.0)\n"
        "except g.CrossKernelParityError as e: raise SystemExit(e.code[:4] != 'TILT')\n"
        "raise SystemExit(1)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(_SRC_DIR)}
    run = [sys.executable, "-O", "-c", code]
    assert subprocess.run(run, check=False, env=env, timeout=60).returncode == 0


def test_verify_treats_near_zero_references_as_sign_neutral_within_tol() -> None:
    elastic_inp = _nominal_input(restitution=1.0)
    elastic_out = evaluate_cross_kernel_handoff(elastic_inp)
    verify_cross_kernel_sign_parity(
        elastic_inp,
        dataclasses.replace(elastic_out, delta_energy_j=-1.4210854715202004e-14),
    )
    with pytest.raises(CrossKernelParityError, match="IMPACT_SIGN_FLIP"):
        verify_cross_kernel_sign_parity(
            elastic_inp, dataclasses.replace(elastic_out, delta_energy_j=1e-8)
        )

    stationary_inp = _nominal_input(
        tilt_from_vertical_rad=0.0, hub_accel_world_m_s2=(0.0, 0.0, 0.0)
    )
    stationary_out = evaluate_cross_kernel_handoff(stationary_inp)
    verify_cross_kernel_sign_parity(
        stationary_inp,
        dataclasses.replace(
            stationary_out, a_fwd_eff_m_s2=-1e-16, flight_spin_axis_z=-1e-16
        ),
    )
    with pytest.raises(CrossKernelParityError, match="HUB_ACCEL_SIGN_FLIP"):
        verify_cross_kernel_sign_parity(
            stationary_inp, dataclasses.replace(stationary_out, a_fwd_eff_m_s2=1e-8)
        )
    with pytest.raises(CrossKernelParityError, match="AXIS_SIGN_FLIP"):
        verify_cross_kernel_sign_parity(
            stationary_inp,
            dataclasses.replace(stationary_out, flight_spin_axis_z=1e-8),
        )

    cancel_inp = _nominal_input(
        tilt_from_vertical_rad=math.pi / 4.0,
        hub_accel_world_m_s2=(0.0, G0_M_S2, 0.0),
    )
    cancel_out = evaluate_cross_kernel_handoff(cancel_inp)
    verify_cross_kernel_sign_parity(
        cancel_inp, dataclasses.replace(cancel_out, a_down_eff_m_s2=0.0)
    )
    verify_cross_kernel_sign_parity(
        cancel_inp, dataclasses.replace(cancel_out, a_down_eff_m_s2=-1e-16)
    )
    with pytest.raises(CrossKernelParityError, match="HUB_ACCEL_SIGN_FLIP"):
        verify_cross_kernel_sign_parity(
            cancel_inp, dataclasses.replace(cancel_out, a_down_eff_m_s2=1e-8)
        )


def test_extreme_finite_inputs_raise_parity_error_not_overflow_or_inf() -> None:
    with pytest.raises(CrossKernelParityError):
        evaluate_cross_kernel_handoff(_nominal_input(ujoint_phi1_rad=10**400))
    with pytest.raises(CrossKernelParityError):
        ujoint_axial_roll_handoff(0.0, BETA_MAX_RAD, 1e308)
    with pytest.raises(CrossKernelParityError):
        evaluate_cross_kernel_handoff(_nominal_input(theta1_dot_rad_s=1e200))
    with pytest.raises(CrossKernelParityError):
        evaluate_cross_kernel_handoff(
            _nominal_input(theta1_dot_rad_s=1e200, restitution=1.0)
        )
    with pytest.raises(CrossKernelParityError):
        evaluate_cross_kernel_handoff(
            _nominal_input(
                tilt_from_vertical_rad=math.pi / 4.0,
                hub_accel_world_m_s2=(0.0, 1.5e308, -1.5e308),
            )
        )
    with pytest.raises(CrossKernelParityError):
        evaluate_cross_kernel_handoff(
            _nominal_input(effective_club_mass_kg=1e-308, ball_mass_kg=1e-308)
        )

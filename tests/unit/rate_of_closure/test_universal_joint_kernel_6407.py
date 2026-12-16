"""Failing-first parity tests for the universal-joint kernel (#6407)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rate_of_closure.universal_joint_kernel import (
    MAX_BEND_RAD,
    UniversalJointContractError,
    evaluate_ujoint_transfer,
    sweep_ujoint_cycle,
    transmission_ratio,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_transmission_ratio_extrema_and_zero_bend() -> None:
    beta = math.radians(30.0)
    r_max = transmission_ratio(0.0, beta)
    r_min = transmission_ratio(math.pi / 2.0, beta)
    assert math.isclose(r_max, 1.0 / math.cos(beta), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(r_min, math.cos(beta), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(math.sqrt(r_min * r_max), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert transmission_ratio(0.7, 0.0) == 1.0
    assert transmission_ratio(0.7, -0.0) == 1.0


def test_transmission_ratio_symmetry_identities() -> None:
    beta = math.radians(35.0)
    for phi in (0.1, 0.9, 2.3):
        base = transmission_ratio(phi, beta)
        assert math.isclose(transmission_ratio(phi, -beta), base, abs_tol=1e-15)
        assert math.isclose(
            transmission_ratio(phi + math.pi, beta), base, abs_tol=1e-15
        )


@pytest.mark.parametrize("beta_deg", [0.0, 15.0, 30.0, 45.0, -35.0])
def test_power_conservation_and_off_plane_constraint_torque(beta_deg: float) -> None:
    beta = math.radians(beta_deg)
    res = evaluate_ujoint_transfer(
        phi1_rad=math.radians(25.0),
        beta_rad=beta,
        omega1_rad_s=12.5,
        tau1_nm=4.0,
        inertia2_kg_m2=0.045,
    )
    power_in = 4.0 * 12.5
    power_out = res.tau2_nm * res.omega2_rad_s
    assert math.isclose(power_in, power_out, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        res.ke_distal_j,
        0.5 * 0.045 * (res.omega2_rad_s**2),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    expected_tc = math.sqrt(
        4.0**2 + res.tau2_nm**2 - 2.0 * 4.0 * res.tau2_nm * math.cos(beta)
    )
    assert math.isclose(
        res.constraint_torque_norm_nm, expected_tc, rel_tol=1e-12, abs_tol=1e-12
    )
    if beta_deg == 0.0:
        assert res.constraint_torque_norm_nm == 0.0
        assert math.copysign(1.0, res.constraint_torque_norm_nm) > 0.0


def test_cycle_average_unity_and_ud16735_tolerance() -> None:
    beta = math.radians(40.0)
    summary = sweep_ujoint_cycle(beta_rad=beta, n_samples=1024)
    assert math.isclose(summary.mean_ratio, 1.0, rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(summary.min_ratio, math.cos(beta), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        summary.max_ratio, 1.0 / math.cos(beta), rel_tol=1e-12, abs_tol=1e-12
    )


@pytest.mark.parametrize(
    "bad_val",
    [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf")],
)
def test_dbc_rejects_bool_and_non_finite(bad_val: object) -> None:
    with pytest.raises(UniversalJointContractError):
        transmission_ratio(bad_val, 0.2)  # type: ignore[arg-type]
    with pytest.raises(UniversalJointContractError):
        transmission_ratio(0.2, bad_val)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_beta",
    [math.pi / 2.0, -math.pi / 2.0, MAX_BEND_RAD + 1e-4, -(MAX_BEND_RAD + 1e-4)],
)
def test_dbc_rejects_gimbal_lock_bend_angles(bad_beta: float) -> None:
    with pytest.raises(UniversalJointContractError):
        transmission_ratio(0.0, bad_beta)


@pytest.mark.parametrize("bad_inertia", [0.0, -0.01, float("nan"), True])
def test_dbc_rejects_non_positive_inertia(bad_inertia: object) -> None:
    with pytest.raises(UniversalJointContractError):
        evaluate_ujoint_transfer(0.1, 0.2, 5.0, 2.0, bad_inertia)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_n", [15, True, 16.0, "1024"])
def test_dbc_rejects_bad_sample_count(bad_n: object) -> None:
    with pytest.raises(UniversalJointContractError):
        sweep_ujoint_cycle(0.3, n_samples=bad_n)  # type: ignore[arg-type]


def test_contract_error_is_value_error() -> None:
    assert issubclass(UniversalJointContractError, ValueError)

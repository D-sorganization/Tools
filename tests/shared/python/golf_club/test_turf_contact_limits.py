"""Synthetic single-point limits of the law in GOLF_CLUB_TURF_CONTACT.md."""

from dataclasses import replace
from typing import Any

import pytest

from shared.python.golf_club import (
    TurfCalibrationStatus,
    TurfContactKinematics,
    TurfContactProfile,
    TurfContactStatus,
    TurfProfileProvenance,
    evaluate_turf_contact,
    turf_profile_preset,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]

_ZERO = (0.0, 0.0, 0.0)
_PROFILE = TurfContactProfile(
    profile_id="synthetic",
    normal_stiffness_n_m=2000.0,
    normal_damping_n_s_m=20.0,
    friction_coefficient=0.5,
    friction_regularization_mps=0.4,
    max_penetration_m=0.010,
    calibration_status=TurfCalibrationStatus.UNCALIBRATED,
    provenance=TurfProfileProvenance(
        source_name="synthetic",
        parameter_basis="SI arithmetic example",
        uncertainty_note="No measurements",
        source_uri="urn:example:synthetic",
    ),
)
_STATE = TurfContactKinematics(
    frame_id="synthetic_y_up",
    reference_point_m=(0.10, 0.20, 0.10),
    application_point_m=(0.13, 0.20, 0.14),
    surface_normal_unit=(0.0, 1.0, 0.0),
    surface_velocity_mps=_ZERO,
    contact_point_velocity_mps=_ZERO,
    penetration_m=0.005,
)


@pytest.mark.parametrize("boost", [_ZERO, (0.5, -0.25, 1.0)])
def test_slip_wrench_and_power_use_relative_motion(
    boost: tuple[float, float, float],
) -> None:
    """A common velocity boost leaves the local force and dissipation unchanged."""
    state = replace(
        _STATE,
        surface_velocity_mps=boost,
        contact_point_velocity_mps=(boost[0] + 0.18, boost[1] - 0.5, boost[2] - 0.24),
    )
    result = evaluate_turf_contact(_PROFILE, state)

    # Spring and dashpot each contribute 10 N. Slip speed 0.30 m/s
    # and regularization 0.40 m/s reduce the 10 N friction bound to 6 N.
    assert result.status is TurfContactStatus.ACTIVE
    assert result.normal_velocity_mps == pytest.approx(-0.5)
    assert result.tangential_speed_mps == pytest.approx(0.30)
    assert result.normal_force_n == pytest.approx(20.0)
    assert result.tangential_force_world_n == pytest.approx((-3.6, 0.0, 4.8))
    assert result.force_world_n == pytest.approx((-3.6, 20.0, 4.8))
    # A (30, 0, 40) mm lever gives moments in N m about the offset reference.
    assert result.torque_at_reference_n_m == pytest.approx((-0.8, -0.288, 0.6))
    assert result.stored_elastic_energy_j == pytest.approx(0.025)
    # 10 N * 0.5 m/s goes to damping and 6 N * 0.3 m/s to sliding.
    assert result.dissipated_power_w == pytest.approx(6.8)


def test_comoving_contact_stores_energy_without_loss() -> None:
    """A 5 mm compression supports 10 N even when both points move together."""
    common = (2.0, -0.5, 1.0)
    state = replace(
        _STATE, surface_velocity_mps=common, contact_point_velocity_mps=common
    )
    result = evaluate_turf_contact(_PROFILE, state)
    assert result.normal_velocity_mps == result.tangential_speed_mps == 0
    assert result.force_world_n == pytest.approx((0, 10, 0))
    assert result.stored_elastic_energy_j == pytest.approx(0.025)
    assert result.dissipated_power_w == 0


@pytest.mark.parametrize("normal_speed", [0.0, 0.5])
def test_touching_without_approach_cannot_exert_drag(normal_speed: float) -> None:
    """Slip alone cannot create a normal load or friction at zero indentation."""
    state = replace(
        _STATE, penetration_m=0.0, contact_point_velocity_mps=(1.0, normal_speed, 0.0)
    )
    result = evaluate_turf_contact(_PROFILE, state)
    assert result.status is TurfContactStatus.NO_CONTACT
    assert result.force_world_n == result.torque_at_reference_n_m == _ZERO
    assert result.stored_elastic_energy_j == result.dissipated_power_w == 0


def test_pure_dashpot_acts_at_first_touch() -> None:
    """At zero compression the damper alone resists a 0.5 m/s approach."""
    profile = replace(_PROFILE, normal_stiffness_n_m=0.0)
    state = replace(_STATE, penetration_m=0.0, contact_point_velocity_mps=(0, -0.5, 0))
    result = evaluate_turf_contact(profile, state)
    assert result.status is TurfContactStatus.ACTIVE
    assert result.force_world_n == pytest.approx((0, 10, 0))
    assert result.stored_elastic_energy_j == 0
    assert result.dissipated_power_w == pytest.approx(5.0)


@pytest.mark.parametrize("vertical_speed", [-0.25, 0.25])
def test_lossless_spring_load_depends_only_on_depth(vertical_speed: float) -> None:
    """Reversing motion at 5 mm leaves the spring load and energy unchanged."""
    profile = replace(_PROFILE, normal_damping_n_s_m=0.0, friction_coefficient=0.0)
    state = replace(_STATE, contact_point_velocity_mps=(1.0, vertical_speed, 0.0))
    result = evaluate_turf_contact(profile, state)
    assert result.force_world_n == pytest.approx((0, 10, 0))
    assert result.stored_elastic_energy_j == pytest.approx(0.025)
    assert result.dissipated_power_w == 0.0


@pytest.mark.parametrize("rise, load", [(0.25, 5.0), (0.5, 0.0), (0.75, 0.0)])
def test_rebound_can_reduce_load_but_never_pull(rise: float, load: float) -> None:
    """Opposing a 10 N spring with 5, 10 or 15 N of damping clips at zero."""
    state = replace(_STATE, contact_point_velocity_mps=(0.0, rise, 0.0))
    result = evaluate_turf_contact(_PROFILE, state)
    assert result.normal_force_n == pytest.approx(load)
    assert result.force_world_n == pytest.approx((0, load, 0))
    if load:
        assert result.dissipated_power_w == pytest.approx(1.25)
    else:
        assert result.torque_at_reference_n_m == _ZERO


def test_declared_penetration_limit_is_inclusive() -> None:
    """The valid endpoint still supports its static spring load."""
    at_limit = evaluate_turf_contact(_PROFILE, replace(_STATE, penetration_m=0.010))
    beyond = evaluate_turf_contact(_PROFILE, replace(_STATE, penetration_m=0.011))
    assert at_limit.status is TurfContactStatus.ACTIVE
    assert at_limit.normal_force_n == pytest.approx(20)
    assert beyond.status is TurfContactStatus.OUTSIDE_CALIBRATED_DOMAIN


def test_reject_invalid_contact_geometry() -> None:
    """Penetration is nonnegative and the surface normal carries no scale."""
    with pytest.raises(ValueError, match="penetration_m"):
        replace(_STATE, penetration_m=-0.001)
    with pytest.raises(ValueError, match="surface_normal_unit"):
        replace(_STATE, surface_normal_unit=_ZERO)
    with pytest.raises(ValueError, match="contact_point_velocity_mps"):
        replace(_STATE, contact_point_velocity_mps=(0, float("inf"), 0))


def test_reject_invalid_profile_limits() -> None:
    """Invalid damping, smoothing speed or depth must fail before evaluation."""
    with pytest.raises(ValueError, match="normal_damping_n_s_m"):
        replace(_PROFILE, normal_damping_n_s_m=-1.0)
    with pytest.raises(ValueError, match="friction_regularization_mps"):
        replace(_PROFILE, friction_regularization_mps=0.0)
    with pytest.raises(ValueError, match="max_penetration_m"):
        replace(_PROFILE, max_penetration_m=1.0)


def test_profile_requires_typed_evidence() -> None:
    """A raw label or mapping cannot stand in for an evidence contract."""
    label: Any = "uncalibrated"
    raw: Any = {}
    with pytest.raises(TypeError, match="TurfCalibrationStatus"):
        replace(_PROFILE, calibration_status=label)
    with pytest.raises(TypeError, match="TurfProfileProvenance"):
        replace(_PROFILE, provenance=raw)
    with pytest.raises(ValueError, match="source_uri"):
        replace(_PROFILE.provenance, source_uri="")


def test_contact_requires_parsed_inputs() -> None:
    """Reject unparsed preset names and incomplete contact records."""
    label: Any = "soft_turf"
    raw: Any = {}
    with pytest.raises(TypeError, match="TurfPreset"):
        turf_profile_preset(label)
    with pytest.raises(TypeError, match="TurfContactProfile"):
        evaluate_turf_contact(raw, _STATE)
    with pytest.raises(TypeError, match="TurfContactKinematics"):
        evaluate_turf_contact(_PROFILE, raw)

"""Physical boundary cases on the SI pre-impact wire and its quantity records."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from shared.python.golf_club._pre_impact_contracts import finite_scalar
from shared.python.golf_club.pre_impact_bundle import (
    CONVENTIONS,
    FieldOrigin,
    PreImpactBundle,
    PreImpactBundleError,
    Quantity,
)
from tests.shared.python.golf_club.test_pre_impact_bundle import (
    _q,
    _set,
    _valid_payload,
)

pytestmark = [pytest.mark.unit, pytest.mark.contract]


def test_planar_head_at_inertia_triangle_equality_preserves_spin_energy() -> None:
    """Compare the stored COM tensor with the kinetic energy of four point masses."""
    # Two antipodal pairs make the COM the origin. The in-plane product of
    # inertia is nonzero, and the perpendicular moment equals the in-plane sum.
    points_m = 0.01 * np.array([[3, 4, 0], [-3, -4, 0], [4, 0, 0], [-4, 0, 0]])
    point_mass_kg = 0.05
    second_moment = point_mass_kg * points_m.T @ points_m
    inertia = np.trace(second_moment) * np.eye(3) - second_moment
    spin = np.array([3.0, -4.0, 5.0])  # rad/s
    payload = _valid_payload()
    payload["frames"]["head"]["rotation"] = np.eye(3).tolist()
    payload["head"].update(
        mass_kg=_q("synthetic", 4 * point_mass_kg),
        inertia_com_kg_m2=_q("synthetic", inertia.tolist()),
        angular_velocity_rad_s=_q("synthetic", spin.tolist()),
    )
    bundle = PreImpactBundle.from_dict(payload)
    head = PreImpactBundle.from_json(bundle.to_json()).head
    omega = np.asarray(head.angular_velocity_rad_s, dtype=np.float64)
    stored = np.asarray(head.inertia_com_kg_m2)
    speed_squared = np.sum(np.cross(spin, points_m) ** 2)
    expected_j = 0.5 * point_mass_kg * speed_squared
    assert 0.5 * omega @ stored @ omega == pytest.approx(expected_j, rel=1e-13)


def test_rank_one_hand_spring_retains_its_free_direction_and_zero_damping() -> None:
    """One oblique spring stores energy only along its translation axis."""
    direction = np.array([0.6, 0.8, 0, 0, 0, 0])
    stiffness_n_m = 5000.0
    stiffness = stiffness_n_m * np.outer(direction, direction)
    payload = _valid_payload()
    payload["hands"][0].update(
        stiffness=_q("synthetic", stiffness.tolist()),
        damping=_q("prescribed", np.zeros((6, 6)).tolist()),
    )
    payload["timebase"]["time_uncertainty_s"] = _q("absent", None)
    bundle = PreImpactBundle.from_dict(payload)
    restored = PreImpactBundle.from_json(bundle.to_json())
    lead = restored.hand("lead")
    spring = lead.stiffness.value
    stretch_m = 0.005
    along = direction * stretch_m
    across = np.array([-0.004, 0.003, 0, 0, 0, 0])
    expected_j = 0.5 * stiffness_n_m * stretch_m**2
    assert 0.5 * along @ spring @ along == pytest.approx(expected_j)
    np.testing.assert_allclose(spring @ across, 0, atol=1e-13)
    assert lead.damping.origin is FieldOrigin.PRESCRIBED
    np.testing.assert_array_equal(lead.damping.value, np.zeros((6, 6)))
    assert restored.timebase.time_uncertainty_s.is_absent


def test_positive_diagonal_cannot_hide_a_negative_damping_mode() -> None:
    """The (1, -1) mode of the first block would supply power to the grip."""
    damping = np.eye(6)
    damping[0, 1] = damping[1, 0] = 2.0
    payload = _set(("hands", 0, "damping"), _q("synthetic", damping.tolist()))
    with pytest.raises(PreImpactBundleError) as error:
        PreImpactBundle.from_dict(payload)
    assert error.value.code == "not_positive_semidefinite"


@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        (("conventions",), {**CONVENTIONS, "quaternion": "xyzw"}, "conventions"),
        (("provenance", "source_hashes"), [], "type"),
        (("hands",), {"lead": {}}, "type"),
        (("hands", 0, "force_n"), [1, 2, 3], "type"),
        (("ball", "spin_rad_s"), {"origin": "absent"}, "missing_field"),
        (("timebase", "interpolant"), " linear", "identifier"),
        (("timebase", "time_uncertainty_s"), _q("measured", -1e-6), "out_of_range"),
        (("head", "contact_normal", "value"), [True, False, False], "type"),
        (("head", "face_curvature_1_m"), _q("identified", [1, 2]), "shape"),
    ],
)
def test_reject_incompatible_wire_fields(
    path: tuple[str | int, ...], value: object, code: str
) -> None:
    """Classify errors before callers can misinterpret a frame, shape or unit."""
    with pytest.raises(PreImpactBundleError) as error:
        PreImpactBundle.from_dict(_set(path, value))
    assert error.value.code == code


def test_quantity_construction_checks_origin_and_finiteness_without_a_parser() -> None:
    """Direct callers must supply an enum and a finite value."""
    unparsed: Any = "measured"
    with pytest.raises(PreImpactBundleError) as origin:
        Quantity(unparsed, np.array(0.2))
    assert origin.value.code == "origin"
    with pytest.raises(PreImpactBundleError) as numeric:
        Quantity(FieldOrigin.MEASURED, np.array([1.0, -np.inf, 0.0]))
    assert numeric.value.code == "non_finite"


def test_scalar_positivity_is_opt_in_for_zero() -> None:
    """A zero time is valid, while a strict positive mass excludes zero."""
    assert finite_scalar(0, "event_time_s") == 0
    with pytest.raises(PreImpactBundleError) as error:
        finite_scalar(0, "mass_kg", positive=True)
    assert error.value.code == "out_of_range"

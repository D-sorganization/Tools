"""FC-020: PhysicsValidator must read real Link.inertia, never only .inertial."""

import math

import pytest
from model_generation.core.physics_validation import PhysicsValidator
from model_generation.core.types import Inertia, Link


class TestRealLinkPhysicsValidation:
    """FC-020: PhysicsValidator must read real Link.inertia, never only .inertial."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    def test_real_link_negative_mass_rejected(
        self, validator: PhysicsValidator
    ) -> None:
        link = Link(
            name="bad_mass", inertia=Inertia(ixx=1.0, iyy=1.0, izz=1.0, mass=-5.0)
        )
        with pytest.raises(ValueError, match="mass must be non-negative"):
            validator.validate_physics([link])

    def test_real_link_triangle_inequality_violation_rejected_with_errors(
        self, validator: PhysicsValidator
    ) -> None:
        link = Link(
            name="bad_tensor", inertia=Inertia(ixx=1.0, iyy=1.0, izz=10.0, mass=1.0)
        )
        result = validator.validate_physics([link])
        assert result.is_valid is False
        assert result.errors
        assert any("triangle inequality" in err.lower() for err in result.errors)
        assert "bad_tensor" in result.inertia_results
        assert result.total_mass == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "inertia",
        [
            Inertia(ixx=1.0, iyy=1.0, izz=1.0, mass=float("nan")),
            Inertia(float("inf"), float("inf"), float("inf")),
        ],
    )
    def test_real_link_nonfinite_mass_and_inertia_rejected(
        self, validator: PhysicsValidator, inertia: Inertia
    ) -> None:
        link = Link(name="nonfinite", inertia=inertia)
        with pytest.raises(ValueError, match="finite"):
            validator.validate_physics([link])

    def test_real_link_valid_computes_mass_and_com(
        self, validator: PhysicsValidator
    ) -> None:
        inertia = Inertia(1.0, 1.0, 1.0, mass=2.5, center_of_mass=(0.5, 0.0, 0.25))
        result = validator.validate_physics([Link(name="base", inertia=inertia)])
        assert result.is_valid is True
        assert result.total_mass == pytest.approx(2.5)
        assert result.center_of_mass == pytest.approx((0.5, 0.0, 0.25))
        assert "base" in result.inertia_results

    def test_real_link_static_stability_reads_link_inertia(
        self, validator: PhysicsValidator
    ) -> None:
        foot = Inertia(0.1, 0.1, 0.1, mass=1.0, center_of_mass=(0.0, 0.0, 0.0))
        payload = Inertia(1.0, 1.0, 1.0, mass=10.0, center_of_mass=(100.0, 0.0, 5.0))
        links = [Link(name="foot", inertia=foot), Link(name="payload", inertia=payload)]
        stability = validator.check_static_stability(links)
        assert stability.is_stable is False
        assert stability.margin_to_edge < 0

    def test_real_link_support_polygon_derived_from_link_inertia(
        self, validator: PhysicsValidator
    ) -> None:
        """The support set must come from real Link.inertia, not an empty polygon.

        FC-020: ``_find_support_polygon`` still read only the legacy
        ``.inertial`` attribute, so a real-``Link`` model produced no support
        points and degraded to ``margin_to_edge == -inf`` for any geometry.
        """
        foot = Inertia(0.1, 0.1, 0.1, mass=1.0, center_of_mass=(0.0, 0.0, 0.0))
        payload = Inertia(1.0, 1.0, 1.0, mass=10.0, center_of_mass=(100.0, 0.0, 5.0))
        links = [Link(name="foot", inertia=foot), Link(name="payload", inertia=payload)]
        stability = validator.check_static_stability(links)
        assert stability.support_polygon == [(0.0, 0.0)]
        assert math.isfinite(stability.margin_to_edge)
        # COM x = (1*0 + 10*100)/11 with the only support point at the origin.
        assert stability.margin_to_edge == pytest.approx(-1000.0 / 11.0, rel=1e-9)

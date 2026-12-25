"""Tests for PhysicsValidator input contract (FC-020)."""

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from model_generation.core.physics_validation import PhysicsValidator
from model_generation.core.types import Inertia, Link
from model_generation.tests.test_physics_validation import (
    MockInertia,
    MockInertial,
    MockLink,
    MockOrigin,
)

_INERTIA_COMPONENTS = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
_BAD_SCALARS = [
    True,
    float("nan"),
    float("inf"),
    float("-inf"),
    "1.0",
    None,
]


class TestInertiaInputContract:
    """FC-020: inertia/mass inputs fail with typed errors, never crash or pass."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    @pytest.mark.parametrize("component", _INERTIA_COMPONENTS)
    @pytest.mark.parametrize("value", _BAD_SCALARS)
    def test_invalid_inertia_component_raises_value_error(
        self, validator: PhysicsValidator, component: str, value: object
    ) -> None:
        """Bool/NaN/inf/non-numeric tensor entries raise ValueError."""
        inertia = MockInertia(**{component: cast(Any, value)})

        with pytest.raises(ValueError, match=f"{component} must be a finite number"):
            validator.validate_inertia_tensor(inertia)

    def test_numpy_scalar_components_are_accepted(
        self, validator: PhysicsValidator
    ) -> None:
        """NumPy scalars are numbers, not a wrong type."""
        inertia = MockInertia(
            ixx=cast(Any, np.float32(1.0)),
            iyy=cast(Any, np.float64(1.0)),
            izz=cast(Any, np.int64(1)),
        )

        assert validator.validate_inertia_tensor(inertia).is_valid

    @pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e6, 1e12])
    def test_verdict_is_scale_invariant(
        self, validator: PhysicsValidator, scale: float
    ) -> None:
        """Validity of a tensor does not depend on its units (relative tol)."""
        valid = MockInertia(ixx=1.0 * scale, iyy=1.5 * scale, izz=2.0 * scale)
        # Exactly on the triangle-inequality boundary: Ixx + Iyy == Izz.
        boundary = MockInertia(ixx=1.0 * scale, iyy=1.0 * scale, izz=2.0 * scale)
        violated = MockInertia(ixx=1.0 * scale, iyy=1.0 * scale, izz=2.1 * scale)

        assert validator.validate_inertia_tensor(valid).is_valid
        assert validator.validate_inertia_tensor(boundary).is_valid
        assert not validator.validate_inertia_tensor(violated).is_valid

    @pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e6, 1e12])
    def test_asymmetric_lower_component_rejected_at_every_scale(
        self, validator: PhysicsValidator, scale: float
    ) -> None:
        """iyx != ixy fails symmetry relative to the tensor scale, never absolute."""
        inertia = SimpleNamespace(
            ixx=1.0 * scale,
            iyy=1.5 * scale,
            izz=2.0 * scale,
            ixy=0.0,
            ixz=0.0,
            iyz=0.0,
            iyx=1.0 * scale,
        )

        result = validator.validate_inertia_tensor(cast(Any, inertia))

        assert not result.is_symmetric
        assert not result.is_valid

    @pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
    def test_nearly_symmetric_lower_component_accepted(
        self, validator: PhysicsValidator, scale: float
    ) -> None:
        """A lower component within relative tolerance stays valid at any scale."""
        inertia = SimpleNamespace(
            ixx=1.0 * scale,
            iyy=1.5 * scale,
            izz=2.0 * scale,
            ixy=0.1 * scale,
            ixz=0.0,
            iyz=0.0,
            iyx=0.1 * scale * (1.0 + 1e-12),
        )

        result = validator.validate_inertia_tensor(cast(Any, inertia))

        assert result.is_symmetric
        assert result.is_valid

    def test_infinite_inertia_fails_validate_physics_with_typed_error(
        self, validator: PhysicsValidator
    ) -> None:
        """An infinite inertia surfaces as ValueError from the whole check."""

        @dataclass
        class TensorInertial(MockInertia):
            origin: MockOrigin = field(default_factory=MockOrigin)

        link = MockLink(
            name="base", inertial=cast(Any, TensorInertial(ixx=float("inf")))
        )

        with pytest.raises(ValueError, match="ixx must be a finite number"):
            validator.validate_physics([link])

    @pytest.mark.parametrize("mass", _BAD_SCALARS)
    def test_invalid_mass_fails_validate_physics(
        self, validator: PhysicsValidator, mass: object
    ) -> None:
        """NaN/inf/bool/non-numeric mass is rejected, not summed into the COM."""
        link = MockLink(name="base", inertial=MockInertial(mass=cast(Any, mass)))

        with pytest.raises(ValueError, match="mass must be a finite number"):
            validator.validate_physics(
                [link], check_stability=False, check_collisions=False
            )

    @pytest.mark.parametrize("mass", [-1.0, -1e-300, float(-np.finfo(float).tiny)])
    def test_negative_mass_is_out_of_range(
        self, validator: PhysicsValidator, mass: float
    ) -> None:
        """Mass below zero is out of range for both entry points."""
        link = MockLink(name="base", inertial=MockInertial(mass=mass))

        with pytest.raises(ValueError, match="mass must be non-negative"):
            validator.validate_physics(
                [link], check_stability=False, check_collisions=False
            )
        with pytest.raises(ValueError, match="mass must be non-negative"):
            validator.check_static_stability([link])

    def test_zero_mass_link_is_allowed(self, validator: PhysicsValidator) -> None:
        """Massless frames (mass 0) stay legal; they contribute no weight."""
        links = [
            MockLink(name="frame", inertial=MockInertial(mass=0.0)),
            MockLink(name="base", inertial=MockInertial(mass=2.0)),
        ]

        result = validator.validate_physics(
            links, check_stability=False, check_collisions=False
        )

        assert result.total_mass == pytest.approx(2.0, rel=1e-12)
        assert math.isfinite(result.total_mass)


def _audit_link(name: str, **inertial_kwargs: object) -> SimpleNamespace:
    return SimpleNamespace(name=name, inertial=SimpleNamespace(**inertial_kwargs))


def _audit_origin(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


class TestAuditOverflowContract:
    """Gemini audit 2986 P0/P1: finite inputs must not overflow to NaN/inf."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    @pytest.mark.parametrize("bad_bool", [np.bool_(True), np.bool_(False)])
    def test_numpy_bool_rejected_on_mass_and_inertia(
        self, validator: PhysicsValidator, bad_bool: object
    ) -> None:
        links = [
            _audit_link(
                "b",
                mass=bad_bool,
                origin=_audit_origin(),
                ixx=1.0,
                iyy=1.0,
                izz=1.0,
                ixy=0.0,
                ixz=0.0,
                iyz=0.0,
            )
        ]
        with pytest.raises((TypeError, ValueError)):
            validator.validate_physics(links)
        with pytest.raises((TypeError, ValueError)):
            validator.validate_inertia_tensor(
                SimpleNamespace(
                    ixx=bad_bool, iyy=1.0, izz=1.0, ixy=0.0, ixz=0.0, iyz=0.0
                )
            )

    def test_negative_zero_mass_canonicalized(
        self, validator: PhysicsValidator
    ) -> None:
        mass, pos = validator._inertial_mass_and_position(
            SimpleNamespace(mass=-0.0, origin=_audit_origin())
        )
        assert mass == 0.0 and math.copysign(1.0, mass) == 1.0
        assert pos.shape == (3,)

    @pytest.mark.parametrize(
        ("links", "expected_com"),
        [
            (
                [
                    _audit_link("l1", mass=8e307, origin=_audit_origin(0.5)),
                    _audit_link("l2", mass=8e307, origin=_audit_origin(0.5)),
                ],
                (0.5, 0.0, 0.0),
            ),
            (
                [
                    _audit_link(
                        "l1", mass=np.nextafter(0.0, 1.0), origin=_audit_origin(0.4)
                    )
                ],
                (0.4, 0.0, 0.0),
            ),
        ],
    )
    def test_com_preserves_convex_hull(
        self, validator: PhysicsValidator, links: object, expected_com: tuple
    ) -> None:
        res = validator._compute_center_of_mass(links)
        assert res is not None
        com, _total = res
        assert np.all(np.isfinite(com)) and np.allclose(
            com, expected_com, rtol=1e-12, atol=1e-15
        )

    def test_com_mass_times_pos_overflow_fails_closed(
        self, validator: PhysicsValidator
    ) -> None:
        links = [
            _audit_link("l1", mass=1e200, origin=_audit_origin(1e200)),
            _audit_link("l2", mass=1e200, origin=_audit_origin(-1e200)),
        ]
        with pytest.raises(ValueError, match="overflow|non-finite"):
            validator.validate_physics(links)

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(
                ixx=1.5e308,
                iyy=1.5e308,
                izz=1.5e308,
                ixy=1.0e308,
                ixz=1.0e308,
                iyz=1.0e308,
            ),
            dict(ixx=1.2e308, iyy=1.2e308, izz=1.7e308, ixy=0.0, ixz=0.0, iyz=0.0),
            dict(ixx=1e-305, iyy=1e10, izz=1e10, ixy=0.0, ixz=0.0, iyz=0.0),
        ],
    )
    def test_inertia_finite_overflow_fails_closed(
        self, validator: PhysicsValidator, kwargs: dict
    ) -> None:
        res = validator.validate_inertia_tensor(SimpleNamespace(**kwargs))
        assert not res.is_valid
        if res.eigenvalues is not None:
            assert all(math.isfinite(v) for v in res.eigenvalues)
        if res.condition_number is not None:
            assert math.isfinite(res.condition_number)

    def test_validate_physics_catches_infinite_izz_without_iyy(
        self, validator: PhysicsValidator
    ) -> None:
        links = [
            _audit_link(
                "partial", mass=1.0, origin=_audit_origin(), ixx=1.0, izz=float("inf")
            )
        ]
        with pytest.raises((TypeError, ValueError)):
            validator.validate_physics(links)

    def test_zero_mass_with_nonzero_inertia_rejected(
        self, validator: PhysicsValidator
    ) -> None:
        links = [
            _audit_link(
                "ghost",
                mass=0.0,
                origin=_audit_origin(),
                ixx=1.0,
                iyy=1.0,
                izz=1.0,
                ixy=0.0,
                ixz=0.0,
                iyz=0.0,
            )
        ]
        res = validator.validate_physics(links)
        assert not res.is_valid


class TestLinksInputContract:
    """Wrong-type ``links`` arguments fail closed with a typed error."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    @pytest.mark.parametrize("links", ["ab", b"ab", {"a": 1}])
    def test_validate_physics_rejects_non_link_iterables(
        self, validator: PhysicsValidator, links: object
    ) -> None:
        with pytest.raises(ValueError, match="links must"):
            validator.validate_physics(cast(Any, links))

    def test_check_static_stability_rejects_string_links(
        self, validator: PhysicsValidator
    ) -> None:
        with pytest.raises(ValueError, match="links must"):
            validator.check_static_stability(cast(Any, "ab"))

    def test_model_with_none_links_rejected(self, validator: PhysicsValidator) -> None:
        with pytest.raises(ValueError, match="links must"):
            validator.validate_physics(cast(Any, SimpleNamespace(links=None)))


class TestOverflowSupportAndCollisionContract:
    """Finite inputs that overflow aggregation fail closed, never inf/NaN."""

    @pytest.fixture
    def validator(self) -> PhysicsValidator:
        return PhysicsValidator()

    def test_total_mass_overflow_fails_closed(
        self, validator: PhysicsValidator
    ) -> None:
        """Two finite masses whose sum overflows raise instead of inf total."""
        links = [
            _audit_link("l1", mass=1e308, origin=_audit_origin(0.5)),
            _audit_link("l2", mass=1e308, origin=_audit_origin(0.5)),
        ]
        with pytest.raises(ValueError, match="overflow|non-finite"):
            validator._compute_center_of_mass(links)
        with pytest.raises(ValueError, match="overflow|non-finite|finite"):
            validator.validate_physics(
                links, check_stability=False, check_collisions=False
            )

    @pytest.mark.parametrize("bad_z", _BAD_SCALARS)
    def test_find_support_polygon_rejects_bad_origin(
        self, validator: PhysicsValidator, bad_z: object
    ) -> None:
        """Support selection validates origins instead of leaking TypeError."""
        links = [
            _audit_link("base", mass=1.0, origin=_audit_origin(z=cast(Any, bad_z)))
        ]
        with pytest.raises(ValueError, match="origin must be a finite number"):
            validator._find_support_polygon(links, None)

    @pytest.mark.parametrize("names", ["base", b"base", {"base": 1}, 5, [1], [None]])
    def test_check_static_stability_rejects_wrong_type_support_names(
        self, validator: PhysicsValidator, names: object
    ) -> None:
        """support_link_names must be an iterable of names, not a bare string."""
        links = [_audit_link("base", mass=1.0, origin=_audit_origin())]
        with pytest.raises(ValueError, match="support_link_names must"):
            validator.check_static_stability(links, cast(Any, names))

    def test_check_static_stability_accepts_name_list(
        self, validator: PhysicsValidator
    ) -> None:
        """A list of support link names still resolves the support point."""
        links = [_audit_link("base", mass=1.0, origin=_audit_origin())]
        result = validator.check_static_stability(links, ["base"])
        assert result.center_of_mass == pytest.approx((0.0, 0.0, 0.0))

    @pytest.mark.parametrize(
        ("radius", "match"),
        [
            (True, "radius must be a finite number"),
            (float("nan"), "radius must be a finite number"),
            (float("inf"), "radius must be a finite number"),
            (-1.0, "radius must be non-negative"),
        ],
    )
    def test_collision_bad_radius_rejected(
        self, validator: PhysicsValidator, radius: object, match: str
    ) -> None:
        """Collision radii are finite and non-negative."""
        link = SimpleNamespace(
            name="a",
            collision=SimpleNamespace(
                geometry=SimpleNamespace(radius=radius),
                origin=_audit_origin(),
            ),
        )
        with pytest.raises(ValueError, match=match):
            validator.check_collision_geometry([link])

    @pytest.mark.parametrize("bad_x", _BAD_SCALARS)
    def test_collision_bad_origin_rejected(
        self, validator: PhysicsValidator, bad_x: object
    ) -> None:
        """Collision origins are finite numbers, even without a second link."""
        link = SimpleNamespace(
            name="a",
            collision=SimpleNamespace(
                geometry=SimpleNamespace(radius=0.1),
                origin=_audit_origin(x=cast(Any, bad_x)),
            ),
        )
        with pytest.raises(ValueError, match="origin must be a finite number"):
            validator.check_collision_geometry([link])

    def test_collision_separation_overflow_fails_closed(
        self, validator: PhysicsValidator
    ) -> None:
        """Centres a float64 apart overflow the separation, not a silent inf."""
        links = [
            SimpleNamespace(
                name="l1",
                collision=SimpleNamespace(
                    geometry=SimpleNamespace(radius=0.1),
                    origin=_audit_origin(x=-1e308),
                ),
            ),
            SimpleNamespace(
                name="l2",
                collision=SimpleNamespace(
                    geometry=SimpleNamespace(radius=0.1),
                    origin=_audit_origin(x=1e308),
                ),
            ),
        ]
        with pytest.raises(ValueError, match="overflow|non-finite"):
            validator.check_collision_geometry(links)

    @pytest.mark.parametrize(
        "gravity", ["down", [0.0, 0.0], [0.0, 0.0, float("nan")], [0.0, 0.0, True]]
    )
    def test_gravity_wrong_type_rejected(self, gravity: object) -> None:
        """The constructor gravity vector must be three finite numbers."""
        with pytest.raises(ValueError, match="gravity"):
            PhysicsValidator(gravity=cast(Any, gravity))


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

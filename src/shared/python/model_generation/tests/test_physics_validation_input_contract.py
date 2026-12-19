"""Tests for PhysicsValidator input contract (FC-020)."""

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from model_generation.core.physics_validation import PhysicsValidator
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
                    _audit_link("l1", mass=1e308, origin=_audit_origin(0.5)),
                    _audit_link("l2", mass=1e308, origin=_audit_origin(0.5)),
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

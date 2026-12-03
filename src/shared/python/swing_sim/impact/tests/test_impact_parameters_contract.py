"""ImpactParameters fails closed on non-physical inputs (Tools #6206).

Before this contract, ``ImpactParameters`` accepted NaN, +/-Infinity and
negative values for every field. Downstream solvers then either echoed the
bad value (``FiniteTimeImpactModel`` reported a negative contact duration)
or silently absorbed it (an infinite friction coefficient or a NaN CG depth
on the rigid-body path) instead of refusing the request.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from shared.python.swing_sim.impact.models import FiniteTimeImpactModel
from shared.python.swing_sim.impact.types import ImpactParameters, PreImpactState

NON_FINITE = (math.nan, math.inf, -math.inf)

#: field -> a value that violates its physical domain while still finite.
OUT_OF_DOMAIN = {
    "cor": (-0.1, 1.5),
    "contact_duration": (0.0, -5e-4),
    "contact_stiffness": (0.0, -1e6),
    "contact_damping": (-1.0,),
    "friction_coefficient": (-0.4,),
    "cg_depth": (-0.035,),
}


def _square_strike() -> PreImpactState:
    return PreImpactState(
        clubhead_velocity=np.array([45.0, 0.0, 0.0]),
        clubhead_angular_velocity=np.zeros(3),
        clubhead_orientation=np.array([1.0, 0.0, 0.0]),
        ball_position=np.zeros(3),
        ball_velocity=np.zeros(3),
        ball_angular_velocity=np.zeros(3),
    )


@pytest.mark.unit
class TestImpactParametersContract:
    @pytest.mark.parametrize("field", sorted(OUT_OF_DOMAIN))
    @pytest.mark.parametrize("value", NON_FINITE)
    def test_non_finite_field_rejected(self, field: str, value: float) -> None:
        with pytest.raises(ValueError, match=field):
            ImpactParameters(**{field: value})

    @pytest.mark.parametrize(
        ("field", "value"),
        [(field, value) for field, values in OUT_OF_DOMAIN.items() for value in values],
    )
    def test_out_of_domain_field_rejected(self, field: str, value: float) -> None:
        with pytest.raises(ValueError, match=field):
            ImpactParameters(**{field: value})

    def test_cor_message_keeps_restitution_wording(self) -> None:
        with pytest.raises(ValueError, match="restitution"):
            ImpactParameters(cor=1.5)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"cor": 0.0},
            {"cor": 1.0},
            {"contact_damping": 0.0},
            {"friction_coefficient": 0.0},
            {"cg_depth": 0.0},
        ],
    )
    def test_domain_boundaries_accepted(self, kwargs: dict[str, float]) -> None:
        params = ImpactParameters(**kwargs)
        for name, value in kwargs.items():
            assert getattr(params, name) == value

    def test_finite_time_model_cannot_report_negative_duration(self) -> None:
        """The defect: a negative duration used to come back as a result."""
        with pytest.raises(ValueError, match="contact_duration"):
            FiniteTimeImpactModel().solve(
                _square_strike(), ImpactParameters(contact_duration=-5e-4)
            )

    def test_finite_time_model_cannot_report_nan_duration(self) -> None:
        """The defect: a NaN duration used to come back as a result."""
        with pytest.raises(ValueError, match="contact_duration"):
            FiniteTimeImpactModel().solve(
                _square_strike(), ImpactParameters(contact_duration=math.nan)
            )

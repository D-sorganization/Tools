"""Reject non-finite, boolean and nonpositive-count vessel inputs at the boundary."""

from __future__ import annotations

import pytest
from vessel_drafter.models.vessel_drafter import DEFAULT_VESSEL_DRAFTER_LAYOUT
from vessel_drafter.models.vessel_materials import MaterialProperties
from vessel_drafter.projects.vessel_drafter_profiles import (
    build_bottom_head_curve,
    build_top_head_curve,
)

_ROW = {
    "name": "sample_a",
    "display_name": "Sample A",
    "color_hex": "#123456",
    "category": "synthetic",
    "density_lb_per_ft3": 1.25,
    "thermal_conductivity_w_per_mk": 2.5,
    "thermal_expansion_um_per_m_c": 3.75,
    "preview_alpha": 0.5,
}

_NUMERIC_FIELDS = (
    "density_lb_per_ft3",
    "thermal_conductivity_w_per_mk",
    "thermal_expansion_um_per_m_c",
    "preview_alpha",
)


@pytest.mark.parametrize("field", _NUMERIC_FIELDS)
@pytest.mark.parametrize(
    "value", [float("inf"), float("-inf"), float("nan"), True, False]
)
def test_material_rejects_bool_and_nonfinite_numeric_fields(
    field: str, value: float
) -> None:
    """Values JSON cannot faithfully round-trip are refused in the constructor."""
    row = {**_ROW, field: value}
    with pytest.raises(ValueError, match=field):
        MaterialProperties(**row)


@pytest.mark.parametrize("field", _NUMERIC_FIELDS)
def test_material_rejects_overflowing_int(field: str) -> None:
    """A huge int overflows isfinite; surface it as ValueError."""
    row = {**_ROW, field: 10**400}
    with pytest.raises(ValueError, match=field):
        MaterialProperties(**row)


@pytest.mark.parametrize("sample_count", [0, -1, -48, True, 1.5, "2"])
def test_head_curves_reject_nonpositive_sample_count(sample_count: object) -> None:
    """A curve needs at least one sample interval; never divide by the count."""
    with pytest.raises(ValueError, match="sample_count"):
        build_top_head_curve(DEFAULT_VESSEL_DRAFTER_LAYOUT, sample_count=sample_count)
    with pytest.raises(ValueError, match="sample_count"):
        build_bottom_head_curve(
            DEFAULT_VESSEL_DRAFTER_LAYOUT, sample_count=sample_count
        )


def test_head_curves_accept_single_interval() -> None:
    """The smallest valid count still yields both endpoints."""
    top = build_top_head_curve(DEFAULT_VESSEL_DRAFTER_LAYOUT, sample_count=1)
    bottom = build_bottom_head_curve(DEFAULT_VESSEL_DRAFTER_LAYOUT, sample_count=1)
    assert len(top) == 2
    assert len(bottom) == 2

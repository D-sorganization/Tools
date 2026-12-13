"""Unit-tagged curve outputs for syngas water content (Refs #6003).

Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import pytest
from upstream_drift_tools.process_calculators.syngas_water_calculator import (
    SyngasWaterCalculator,
)

pytestmark = pytest.mark.unit


def test_curve_carries_all_unit_tagged_columns_and_basis():
    calc = SyngasWaterCalculator()
    df = calc.generate_water_content_curve(
        pressure_bar=1.0, temp_range=(20, 40), num_points=3
    )
    for col in (
        "water_content_g_per_m3",
        "water_content_lb_per_mmscf",
        "standard_basis",
    ):
        assert col in df.columns
    assert set(df["standard_basis"]) == {"60F_14.696psia"}
    # Cross-unit consistency at 1000 ppmv anchor: lb/MMscf ~= ppmv*MW/379.49.
    for _, row in df.iterrows():
        assert row["water_content_lb_per_mmscf"] == pytest.approx(
            row["water_content_ppmv"] * 18.015 / 379.49, rel=1e-6
        )

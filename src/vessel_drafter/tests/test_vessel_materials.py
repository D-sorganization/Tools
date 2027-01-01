"""Exercise material row validation with inert synthetic data."""

from __future__ import annotations

import json
from dataclasses import asdict
from sys import float_info

import pytest
from vessel_drafter.models.vessel_materials import MaterialProperties

_ROW = """{
    "name": "sample_a",
    "display_name": "Sample α",
    "category": "synthetic",
    "color_hex": "#123456",
    "density_lb_per_ft3": 1.25,
    "thermal_conductivity_w_per_mk": 2.5,
    "thermal_expansion_um_per_m_c": 3.75,
    "preview_alpha": 0.375
}"""


@pytest.mark.parametrize("alpha", [0.0, 0.375, 1.0])
def test_material_row_preserves_fields_and_alpha(alpha: float) -> None:
    """Round-trip every field, including both endpoints of the alpha range."""
    row = json.loads(_ROW)
    row["preview_alpha"] = alpha
    material = MaterialProperties(**row)
    assert json.loads(json.dumps(asdict(material), allow_nan=False)) == row


@pytest.mark.parametrize(
    "field",
    [
        "density_lb_per_ft3",
        "thermal_conductivity_w_per_mk",
        "thermal_expansion_um_per_m_c",
    ],
)
@pytest.mark.parametrize("value", [0.0, -0.5])
def test_nonpositive_property_names_the_invalid_field(field: str, value: float) -> None:
    """Reject zero and negative values independently for each positive field."""
    row = json.loads(_ROW)
    row[field] = value
    with pytest.raises(ValueError, match=rf"{field} must be positive"):
        MaterialProperties(**row)


@pytest.mark.parametrize("alpha", [-float_info.epsilon, 1.0 + float_info.epsilon])
def test_alpha_outside_the_closed_interval_is_rejected(alpha: float) -> None:
    """Reject values just outside the range, without relying on subnormals."""
    row = json.loads(_ROW)
    row["preview_alpha"] = alpha
    with pytest.raises(ValueError, match="preview_alpha"):
        MaterialProperties(**row)


@pytest.mark.parametrize("value", ["1.25", None])
def test_nonnumeric_property_is_rejected(value: str | None) -> None:
    """Do not silently coerce a numeric-looking string or a JSON null."""
    row = json.loads(_ROW)
    row["density_lb_per_ft3"] = value
    with pytest.raises(ValueError, match="number"):
        MaterialProperties(**row)

"""The simulation tab's acceptance text must describe what the UJ lab renders (#6407).

``visualization_acceptance.v1.json`` is acceptance evidence, so its nonvisual
alternative must name the Universal-Joint Pendulum Lab readouts that exist and
must not claim the constraint-power readout that #6407 removed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
ACCEPTANCE = ROOT / "src" / "rate_of_closure" / "visualization_acceptance.v1.json"
PANEL = ROOT / "src/rate_of_closure/web/src/components/UniversalJointLabPanel.tsx"


def _simulation_context() -> dict[str, str]:
    payload = json.loads(ACCEPTANCE.read_text(encoding="utf-8"))
    contexts = [
        tab["context"]
        for tab in payload["tabs"]
        if "Universal-Joint Pendulum Lab"
        in tab["context"].get("nonvisual_alternative", "")
    ]
    if len(contexts) != 1:
        raise AssertionError(
            f"expected one tab naming the UJ lab, found {len(contexts)}"
        )
    context: dict[str, str] = contexts[0]
    return context


def test_acceptance_text_does_not_claim_removed_constraint_power() -> None:
    text = _simulation_context()["nonvisual_alternative"].lower()
    assert "constraint power" not in text
    assert "constraint power" not in PANEL.read_text(encoding="utf-8").lower()


def test_acceptance_text_names_the_rendered_lab_readouts() -> None:
    text = _simulation_context()["nonvisual_alternative"]
    for readout in ("speed ratio", "torque ratio", "constraint torque"):
        assert readout in text, readout
    assert "gimbal outer angle" in _simulation_context()["keyboard_path"].lower()

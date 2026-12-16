"""Python side of the Screw Axis Lab kernel fixture (#6393).

``screw_axis_kernel_v1.json`` holds a non-uniformly sampled three-joint series
from the Python reference. The web kernel ``screwAxisKernel.ts`` must match it
at every sample, endpoints included; this test keeps the stored values equal
to what ``analyze_joint_motion`` produces today.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rate_of_closure.simulation.screw_analysis import analyze_joint_motion

FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/rate_of_closure/web/src/model/__fixtures__/screw_axis_kernel_v1.json"
)


def test_kernel_fixture_matches_python_reference() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    times = np.array(fixture["times_s"])
    spacing = np.diff(times)
    assert not np.allclose(spacing, spacing[0]), "fixture must be non-uniform"
    series = analyze_joint_motion(
        times, np.array(fixture["joint_positions_m"]), tuple(fixture["joint_ids"])
    )
    atol = float(fixture["tolerance"]["absolute"])
    expected = fixture["expected"]
    pairs = (
        (series.angular_velocity_rad_s, "angular_velocity_rad_s"),
        (series.contribution_velocity_m_s, "contribution_m_s"),
        (series.endpoint_velocity_m_s, "endpoint_velocity_m_s"),
        (series.reconstruction_residual_m_s, "residual_m_s"),
    )
    for actual, key in pairs:
        np.testing.assert_allclose(actual, expected[key], rtol=0, atol=atol)

"""Exact nonuniform joint derivatives shared with the browser kernel (#6391)."""

import json
from pathlib import Path

import numpy as np
import pytest

from rate_of_closure._contracts import PreconditionError
from rate_of_closure.simulation._screw_stencil import JointStencil
from rate_of_closure.simulation.screw_analysis import analyze_joint_motion

_FIXTURE = Path(__file__).resolve().parents[2] / (
    "src/rate_of_closure/web/src/model/__fixtures__/screw_joint_stencil_v1.json"
)
_CASE = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_MAX = np.finfo(float).max


@pytest.mark.parametrize("exponent", _CASE["step_exponents"])
def test_unit_link_on_uneven_grid(exponent: int) -> None:
    """The interpolant is (1-f, f, 0) with f(u) = u(5-u)/4 in step units."""
    step = 2.0**exponent
    times = np.array(_CASE["time_in_steps"]) * step
    with np.errstate(all="raise"):
        series = analyze_joint_motion(
            times, np.array(_CASE["joint_positions_m"]), ("pin",)
        )
    np.testing.assert_array_equal(
        series.angular_velocity_rad_s[:, 0, 2],
        np.array(_CASE["omega_z_rad_per_step"]) / step,
    )
    np.testing.assert_array_equal(
        series.reconstruction_residual_m_s,
        np.array(_CASE["residual_m_per_step"]) / step,
    )


@pytest.mark.parametrize("exponent", _CASE["step_exponents"])
def test_rigid_translation_preserves_constant_offset(exponent: int) -> None:
    """The moving base contributes exactly 1 m/s to the endpoint residual."""
    times = np.array([0, 1, 4, 5, 8]) * 2.0**exponent
    points = np.zeros((times.size, 2, 3))
    points[:, :, 0] = times[:, None]
    points[:, 1, 1] = 1
    series = analyze_joint_motion(times, points, ("pin",))
    expected = np.tile([1, 0, 0], (times.size, 1))
    np.testing.assert_array_equal(series.endpoint_velocity_m_s, expected)
    np.testing.assert_array_equal(series.angular_velocity_rad_s, 0)
    np.testing.assert_array_equal(series.reconstruction_residual_m_s, 1)


@pytest.mark.parametrize(
    "grid",
    [[-_MAX, _MAX / 2, _MAX], [-_MAX, 0, _MAX], [0, 2.0**-600, 2.0**600]],
    ids=["interval-overflow", "span-overflow", "weight-underflow"],
)
def test_unrepresentable_stencil_fails_closed(grid: list[float]) -> None:
    """Invalid spacings cannot certify a stationary joint even for constant data."""
    points = np.zeros((3, 2, 3))
    points[:, 1, 1] = 1
    with np.errstate(all="raise"), pytest.raises(PreconditionError):
        analyze_joint_motion(np.array(grid), points, ("pin",))


@pytest.mark.parametrize("exponent", [-360, 360])
def test_stencil_differentiates_two_quadratics_at_every_sample(exponent: int) -> None:
    """Check both endpoint stencils and the interior weights for multiple links."""
    times = np.array([0, 1, 4, 5, 8]) * 2.0**exponent
    coefficients = np.array([[1, 0, -2], [0, 3, 1]])
    positions = times[:, None, None] ** 2 * coefficients
    expected = 2 * times[:, None, None] * coefficients
    np.testing.assert_array_equal(JointStencil(times).rates(positions), expected)

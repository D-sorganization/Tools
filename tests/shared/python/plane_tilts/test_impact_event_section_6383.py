"""Impact event-section oracle for the Plane Tilts Lab (#6383).

The oracle is checked two ways: against closed-form identities (the projection
removes the flow direction, a head-on crossing has transversality 1) and against
the hash-pinned golden fixture the TypeScript port is already held to.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from shared.python.plane_tilts.impact_event_section import (
    GRAZING_TRANSVERSALITY,
    EventSectionError,
    event_projection,
    event_time_shift_row,
    section_jacobian,
    transversality,
    transversality_reliability,
)

pytestmark = pytest.mark.unit

FIXTURE = (
    Path(__file__).resolve().parents[4]
    / "src/rate_of_closure/web/src/model/__fixtures__"
    / "impact_outcome_map_golden_v1.json"
)
#: golden entries are float64 round-trips of the same closed forms
GOLDEN_ATOL = 1e-12
#: the grazing case has entries near 5e3, so its float64 round-off is relative
GOLDEN_RTOL = 1e-12
DIM = 12


def _golden_cases() -> list[dict[str, Any]]:
    """Return the fixture cases (the fixture is committed, so absence is a failure)."""
    return list(json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"])


def _matrix(rows: list[list[Any]]) -> np.ndarray:
    """Decode a fixture matrix; the fixture writes unavailable entries as ``"NaN"``."""
    return np.array(
        [[math.nan if v == "NaN" else v for v in row] for row in rows], dtype=float
    )


def _maps(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every recorded map (``fd`` and, when present, ``analytic``)."""
    return [case[key] for key in ("fd", "analytic") if key in case]


@pytest.mark.parametrize("case", _golden_cases(), ids=lambda c: c["name"])
def test_matches_the_golden_event_section(case: dict[str, Any]) -> None:
    gradient = np.array(case["event"]["gradient"])
    flow = np.array(case["flow"])
    for recorded in _maps(case):
        np.testing.assert_allclose(
            event_time_shift_row(gradient, flow),
            recorded["event_time_shift_row"],
            rtol=0.0,
            atol=GOLDEN_ATOL,
        )
        np.testing.assert_allclose(
            event_projection(gradient, flow),
            recorded["projection"],
            rtol=0.0,
            atol=GOLDEN_ATOL,
        )
        assert transversality(gradient, flow) == pytest.approx(
            recorded["transversality"], abs=GOLDEN_ATOL
        )
        assert (
            transversality_reliability(recorded["transversality"])
            == (recorded["reliability"])
        )


@pytest.mark.parametrize("case", _golden_cases(), ids=lambda c: c["name"])
def test_golden_jacobian_is_fixed_time_times_projection(case: dict[str, Any]) -> None:
    """J = J_fixed Pi, and the recorded rates are J_fixed f."""
    gradient = np.array(case["event"]["gradient"])
    flow = np.array(case["flow"])
    for recorded in _maps(case):
        fixed = _matrix(recorded["jacobian_fixed_time"])
        expected = _matrix(recorded["jacobian"])
        got = section_jacobian(fixed, gradient, flow)
        np.testing.assert_allclose(
            got, expected, rtol=GOLDEN_RTOL, atol=GOLDEN_ATOL, equal_nan=True
        )
        rates = np.array(
            [math.nan if v == "NaN" else v for v in recorded["outcome_rates"]],
            dtype=float,
        )
        np.testing.assert_allclose(
            fixed @ flow, rates, rtol=GOLDEN_RTOL, atol=GOLDEN_ATOL, equal_nan=True
        )


@pytest.mark.parametrize("case", _golden_cases(), ids=lambda c: c["name"])
def test_section_jacobian_annihilates_the_flow(case: dict[str, Any]) -> None:
    """A pure time shift along the flow changes no event outcome: J f = 0."""
    gradient = np.array(case["event"]["gradient"])
    flow = np.array(case["flow"])
    for recorded in _maps(case):
        fixed = _matrix(recorded["jacobian_fixed_time"])
        scale = float(np.nanmax(np.abs(fixed @ flow))) + 1.0
        residual = section_jacobian(fixed, gradient, flow) @ flow
        assert np.nanmax(np.abs(residual)) <= GOLDEN_ATOL * scale


def test_unavailable_rows_stay_nan() -> None:
    fixed = np.ones((3, DIM))
    fixed[1] = math.nan
    gradient = np.arange(1.0, DIM + 1.0)
    flow = np.ones(DIM)
    out = section_jacobian(fixed, gradient, flow)
    assert np.isnan(out[1]).all()
    assert np.isfinite(out[[0, 2]]).all()


def test_head_on_crossing_has_unit_transversality_and_inverse_speed_shift() -> None:
    gradient = np.zeros(DIM)
    flow = np.zeros(DIM)
    gradient[2] = 1.0
    flow[2] = -4.0
    assert transversality(gradient, flow) == pytest.approx(1.0)
    row = event_time_shift_row(gradient, flow)
    assert row[2] == pytest.approx(0.25)
    assert np.count_nonzero(row) == 1


def test_projection_removes_the_flow_and_is_idempotent() -> None:
    rng = np.random.default_rng(0)
    gradient = rng.normal(size=DIM)
    flow = rng.normal(size=DIM)
    pi = event_projection(gradient, flow)
    np.testing.assert_allclose(pi @ flow, 0.0, atol=GOLDEN_ATOL)
    np.testing.assert_allclose(pi @ pi, pi, atol=GOLDEN_ATOL)


def test_reliability_boundary_is_strict_below_the_grazing_threshold() -> None:
    assert transversality_reliability(GRAZING_TRANSVERSALITY) == "LINEAR_OK"
    below = float(np.nextafter(GRAZING_TRANSVERSALITY, 0.0))
    assert transversality_reliability(below) == "UNRELIABLE_LINEAR_ESTIMATE"


def test_non_transversal_event_is_rejected() -> None:
    gradient = np.zeros(DIM)
    flow = np.zeros(DIM)
    gradient[0] = 1.0
    flow[1] = 1.0  # g . f == 0: the event time is undefined
    with pytest.raises(EventSectionError, match="not_transversal"):
        event_time_shift_row(gradient, flow)


@pytest.mark.parametrize(
    ("gradient", "flow", "code"),
    [
        (np.zeros(DIM), np.ones(DIM), "zero_vector"),
        (np.ones(DIM), np.zeros(DIM), "zero_vector"),
        (np.ones(DIM), np.ones(DIM - 1), "shape"),
        (np.ones((2, 3)), np.ones((2, 3)), "shape"),
        (np.full(DIM, math.nan), np.ones(DIM), "not_finite"),
        (np.ones(DIM), np.full(DIM, math.inf), "not_finite"),
        (np.array([True] * DIM), np.ones(DIM), "type"),
        (list("abcdefghijkl"), np.ones(DIM), "type"),
        (None, np.ones(DIM), "type"),
        (np.empty(0), np.empty(0), "shape"),
    ],
)
def test_bad_vectors_raise_with_a_code(gradient: Any, flow: Any, code: str) -> None:
    for call in (event_time_shift_row, event_projection, transversality):
        with pytest.raises(EventSectionError, match=code):
            call(gradient, flow)


def test_error_is_a_value_error_with_a_code_attribute() -> None:
    with pytest.raises(ValueError) as caught:
        event_time_shift_row(np.zeros(DIM), np.ones(DIM))
    assert isinstance(caught.value, EventSectionError)
    assert caught.value.code == "zero_vector"


@pytest.mark.parametrize(
    "value", [-0.1, 1.0000001, math.nan, math.inf, True, "0.5", None]
)
def test_reliability_rejects_a_non_unit_interval_value(value: Any) -> None:
    with pytest.raises(EventSectionError):
        transversality_reliability(value)


@pytest.mark.parametrize("value", [np.bool_(True), np.bool_(False)])
def test_reliability_rejects_a_numpy_bool(value: Any) -> None:
    with pytest.raises(EventSectionError, match="type"):
        transversality_reliability(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.float64(0.5), "LINEAR_OK"),
        (np.float32(0.5), "LINEAR_OK"),
        (np.float64(0.05), "UNRELIABLE_LINEAR_ESTIMATE"),
        (np.int64(1), "LINEAR_OK"),
        (np.int32(0), "UNRELIABLE_LINEAR_ESTIMATE"),
    ],
)
def test_reliability_accepts_numpy_real_scalars(value: Any, expected: str) -> None:
    assert transversality_reliability(value) == expected


@pytest.mark.parametrize(
    "fixed",
    [
        np.ones(DIM),
        np.ones((2, DIM - 1)),
        np.array([["a"] * DIM]),
        None,
        np.full((1, DIM), math.inf),
    ],
)
def test_section_jacobian_rejects_bad_fixed_time_matrix(fixed: Any) -> None:
    with pytest.raises(EventSectionError):
        section_jacobian(fixed, np.ones(DIM), np.ones(DIM))


def test_input_arrays_are_not_mutated() -> None:
    gradient = np.arange(1.0, DIM + 1.0)
    flow = np.arange(2.0, DIM + 2.0)
    fixed = np.ones((2, DIM))
    before = (gradient.copy(), flow.copy(), fixed.copy())
    event_projection(gradient, flow)
    section_jacobian(fixed, gradient, flow)
    for original, snapshot in zip((gradient, flow, fixed), before, strict=True):
        np.testing.assert_array_equal(original, snapshot)


def test_partially_unavailable_outcome_row_is_rejected() -> None:
    fixed = np.ones((2, DIM))
    fixed[0, 3] = math.nan
    with pytest.raises(EventSectionError, match="partial_nan"):
        section_jacobian(fixed, np.ones(DIM), np.ones(DIM))


# ---------------------------------------------------------------------------
# Scale invariance: large and tiny finite vectors must not overflow or underflow
# ---------------------------------------------------------------------------

_BASE_GRADIENT = np.array([1.0, 2.0, 3.0])
_BASE_FLOW = np.array([2.0, -1.0, 4.0])
#: (gradient scale, flow scale); every pair keeps |grad_g||f| >= 1 so the
#: absolute floor of the non-transversality test does not apply
_EXTREME_SCALES = [
    (1e200, 1e200),
    (1e200, 1.0),
    (1.0, 1e200),
    (1e-170, 1e170),
    (1e170, 1e-170),
    (1e154, 1e154),
]


@pytest.mark.parametrize(("gradient_scale", "flow_scale"), _EXTREME_SCALES)
def test_transversality_is_scale_free_for_extreme_finite_vectors(
    gradient_scale: float, flow_scale: float
) -> None:
    expected = transversality(_BASE_GRADIENT, _BASE_FLOW)
    value = transversality(_BASE_GRADIENT * gradient_scale, _BASE_FLOW * flow_scale)
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=0.0)
    np.testing.assert_array_less(-1e-300, value)
    np.testing.assert_array_less(value, 1.0 + 1e-12)
    if transversality_reliability(value) != transversality_reliability(expected):
        pytest.fail("reliability class changed with the vector scale")


@pytest.mark.parametrize(("gradient_scale", "flow_scale"), _EXTREME_SCALES)
def test_projection_is_scale_free_and_shift_row_scales_inversely_with_the_flow(
    gradient_scale: float, flow_scale: float
) -> None:
    gradient = _BASE_GRADIENT * gradient_scale
    flow = _BASE_FLOW * flow_scale
    np.testing.assert_allclose(
        event_projection(gradient, flow),
        event_projection(_BASE_GRADIENT, _BASE_FLOW),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        event_time_shift_row(gradient, flow) * flow_scale,
        event_time_shift_row(_BASE_GRADIENT, _BASE_FLOW),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("scale", [1e200, 1e-170, 1e300])
def test_head_on_crossing_of_extreme_vectors_is_transversal(scale: float) -> None:
    vector = np.array([scale, 0.0])
    np.testing.assert_allclose(transversality(vector, vector), 1.0, rtol=1e-12)
    if scale > 1.0:
        np.testing.assert_allclose(
            event_projection(vector, vector), [[0.0, 0.0], [0.0, 1.0]], atol=1e-12
        )


def test_tiny_nonzero_vector_is_not_reported_as_zero() -> None:
    tiny = np.array([1e-170, 0.0])
    np.testing.assert_allclose(transversality(tiny, tiny), 1.0, rtol=1e-12)
    subnormal = np.array([5e-324, 0.0])
    np.testing.assert_allclose(transversality(subnormal, subnormal), 1.0, rtol=1e-12)
    with pytest.raises(EventSectionError, match="zero_vector"):
        transversality(np.zeros(2), tiny)


def test_orthogonal_extreme_vectors_are_still_not_transversal() -> None:
    with pytest.raises(EventSectionError, match="not_transversal"):
        event_time_shift_row(np.array([1e200, 0.0]), np.array([0.0, 1e200]))


def test_subnormal_gradient_preserves_a_resolved_impact() -> None:
    """An exact 2^-39 crossing is above the absolute 1e-12 floor."""
    gradient = [2.0**-1062, 0.0]
    flow = [2.0**1023, -(2.0**1023)]
    np.testing.assert_array_equal(event_projection(gradient, flow), [[0, 0], [1, 1]])
    np.testing.assert_array_equal(
        event_time_shift_row(gradient, flow), [-(2.0**-1023), 0]
    )
    np.testing.assert_array_equal(section_jacobian([[2, 3]], gradient, flow), [[3, 3]])
    # Halving the normal puts the same crossing below the absolute floor.
    with pytest.raises(EventSectionError, match="not_transversal"):
        event_projection([2.0**-1063, 0.0], flow)


def test_overflowing_time_shift_does_not_invalidate_projection() -> None:
    """The projection exists even though the shift -2^1024 is out of range."""
    gradient, flow = [2.0**1023], [2.0**-1024]
    np.testing.assert_array_equal(event_projection(gradient, flow), [[0]])
    with pytest.raises(EventSectionError, match="not_finite"):
        event_time_shift_row(gradient, flow)


def test_subnormal_flow_can_have_a_finite_time_shift() -> None:
    """Two equal contributions give g·f = 1 and an exactly representable row."""
    gradient, flow = [2.0**1023] * 2, [2.0**-1024] * 2
    np.testing.assert_array_equal(
        event_time_shift_row(gradient, flow), [-(2.0**1023)] * 2
    )


@pytest.mark.parametrize(
    ("weak", "speed"),
    [(2.0**-500, 2.0**-600), (-3 * 2.0**-475, -(2.0**-599))],
)
def test_time_shift_retains_weak_gradient_components(weak: float, speed: float) -> None:
    """Only the first coordinate contributes to g·f, exactly 1 or -2."""
    large = 2.0**600
    expected = [-1 / speed, -weak / (large * speed)]
    with np.errstate(all="raise"):
        actual = event_time_shift_row([large, weak], [speed, 0.0])
    np.testing.assert_array_equal(actual, expected)


def test_time_shift_recovers_subnormal_when_scale_product_overflows() -> None:
    """The scale product is 2^1025 but the actual dot product is 2^991."""
    gradient = [2.0**1023, 2.0**-60, 0.0]
    flow = [2.0**-32, 0.0, 4.0]
    np.testing.assert_array_equal(
        event_time_shift_row(gradient, flow), [-(2.0**32), -(2.0**-1051), 0.0]
    )


def test_time_shift_rounds_once_when_the_crossing_rate_overflows() -> None:
    """The weak shift is -5/8 of a subnormal unit, which rounds away from zero."""
    gradient = [2.0**1023, 5 * 2.0**-52]
    np.testing.assert_array_equal(
        event_time_shift_row(gradient, [4, 0]), [-0.25, -(2.0**-1074)]
    )


def test_projection_retains_weak_rows_and_columns() -> None:
    """Pi[2, 1] = -4 * 2^-60 / 2^991, with its transpose on exchanging g and f."""
    gradient = [2.0**1023, 2.0**-60, 0.0]
    flow = [2.0**-32, 0.0, 4.0]
    with np.errstate(all="raise"):
        # The weak coordinate is orthogonal to the flow. Both norms round to
        # their largest coordinate, giving the exact binary64 ratio 2^-34.
        assert transversality(gradient, flow) == 2.0**-34
        assert transversality(flow, gradient) == 2.0**-34
        forward = event_projection(gradient, flow)
        reverse = event_projection(flow, gradient)
    assert forward[2, 1] == reverse[1, 2] == -(2.0**-1049)

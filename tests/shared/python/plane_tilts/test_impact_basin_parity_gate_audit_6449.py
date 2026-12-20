"""Audit-6449 regression tests: confirmed findings F1-F6 (adapted to actual API)."""

from __future__ import annotations

import math

import pytest

from shared.python.plane_tilts.impact_basin_parity_gate import (
    BasinCellInput,
    BasinCellResult,
    BasinParityReport,
    ImpactBasinGateError,
    ImpactOutcome,
    _validate_result_postconditions,
    classify_impact_basin,
    verify_basin_parity,
)

pytestmark = pytest.mark.unit


def _valid_inp(**kw: object) -> BasinCellInput:
    base: dict[str, object] = {
        "alpha_rad": 0.0,
        "initial_clearance_m": 1.0,
        "normal_velocity_m_s": 5.0,
        "restitution": 0.5,
        "t_max_s": 10.0,
        "g0_m_s2": 9.80665,
        "grazing_eps": 1e-9,
    }
    base.update(kw)
    return BasinCellInput(**base)  # type: ignore[arg-type]


def test_f1_rest_drop_impacts_and_captures_under_floor_gravity() -> None:
    res = classify_impact_basin(_valid_inp(normal_velocity_m_s=0.0))
    assert res.outcome is ImpactOutcome.CHATTERING_CAPTURE
    t1 = math.sqrt(2.0 / 9.80665)
    assert res.t_impact_s is not None
    assert math.isclose(res.t_impact_s, t1, rel_tol=1e-12)
    assert res.discriminant == pytest.approx(2.0 * 9.80665, rel=1e-12)
    assert res.impact_speed_m_s == pytest.approx(math.sqrt(2.0 * 9.80665), rel=1e-12)
    assert res.t_capture_s is not None
    assert math.isclose(res.t_capture_s, 3.0 * t1, rel_tol=1e-12)


@pytest.mark.parametrize(
    "tol_kw",
    [
        {"disc_tol": 1e9},
        {"time_tol": 1e9},
        {"speed_tol": 1e9},
        {"disc_tol": float("inf")},
        {"time_tol": float("nan")},
        {"speed_tol": -1e-9},
        {"disc_tol": True},
        {"time_tol": "1e-9"},  # type: ignore[dict-item]
    ],
)
def test_f2_rejects_widened_or_invalid_parity_tolerances(tol_kw: dict) -> None:
    inp = _valid_inp()
    ref = classify_impact_basin(inp)
    cand = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    with pytest.raises((ValueError, TypeError)):
        verify_basin_parity([inp], [cand], **tol_kw)


def test_f3_single_impact_postconditions_enforced() -> None:
    # Constructor-accepted results (built outside the raises block) that only
    # the postcondition validator can reject: impact after t_max, and a
    # non-positive discriminant for an impacting outcome.
    late = BasinCellResult(ImpactOutcome.SINGLE_IMPACT, 1.0, 11.0, None, 1.0)
    with pytest.raises(ValueError):
        _validate_result_postconditions(late, t_max_s=10.0)
    neg_disc = BasinCellResult(ImpactOutcome.SINGLE_IMPACT, -5.0, 1.0, None, 1.0)
    with pytest.raises(ValueError):
        _validate_result_postconditions(neg_disc, t_max_s=10.0)
    neg_disc_chatter = BasinCellResult(
        ImpactOutcome.CHATTERING_CAPTURE, -5.0, 1.0, 2.0, 1.0
    )
    with pytest.raises(ValueError):
        _validate_result_postconditions(neg_disc_chatter, t_max_s=10.0)
    bad_speed = BasinCellResult(ImpactOutcome.SINGLE_IMPACT, 4.0, 1.0, None, 3.0)
    with pytest.raises(ValueError):
        _validate_result_postconditions(bad_speed, t_max_s=10.0)


def test_f4_dto_post_init_blocks_forged_result_and_report() -> None:
    with pytest.raises((ValueError, TypeError)):
        BasinCellResult(ImpactOutcome.SINGLE_IMPACT, float("nan"), 0.5, None, 1.0)
    with pytest.raises((ValueError, TypeError)):
        BasinParityReport(
            passed=True,
            cells_checked=0,
            max_disc_err=0.0,
            max_time_err=0.0,
            max_speed_err=float("inf"),
        )
    with pytest.raises((ValueError, TypeError)):
        BasinCellResult(ImpactOutcome.FREE_FLIGHT, 1.0, 0.5, None, 0.0)


def test_f5_grazing_eps_upper_bound_blocks_false_grazing() -> None:
    with pytest.raises(ValueError):
        _valid_inp(normal_velocity_m_s=1.0, grazing_eps=1.0)


def test_f6_candidate_extra_keys_rejected_and_nan_fails_closed() -> None:
    inp = _valid_inp()
    ref = classify_impact_basin(inp)
    base = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    with pytest.raises(ValueError):
        verify_basin_parity([], [])
    extra = {**base, "rogue": 1}
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [extra])
    missing = dict(base)
    del missing["discriminant"]
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [missing])
    nan_cand = {**base, "impact_speed_m_s": float("nan")}
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [nan_cand])


def test_candidate_negative_values_rejected_at_tiny_scale() -> None:
    inp = _valid_inp(initial_clearance_m=1e-20, normal_velocity_m_s=0.0)
    ref = classify_impact_basin(inp)
    assert ref.t_impact_s is not None
    base = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    with pytest.raises(ValueError):
        verify_basin_parity(
            [inp], [{**base, "impact_speed_m_s": -ref.impact_speed_m_s}]
        )
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [{**base, "t_impact_s": -ref.t_impact_s}])
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [{**base, "discriminant": -ref.discriminant}])


def test_tiny_g0_capture_denominator_underflow_fails_closed() -> None:
    # g_perp = 5e-324 (smallest subnormal); g_perp*(1-e) underflows to 0.0,
    # so the capture-time division must raise the gate error, never leak a
    # bare ZeroDivisionError.
    with pytest.raises(ValueError):
        classify_impact_basin(
            _valid_inp(g0_m_s2=5e-324, normal_velocity_m_s=1.0, restitution=0.5)
        )


def test_capture_time_overflow_fails_closed() -> None:
    # t_capture = t1 + 2*e*v_imp / (g_perp*(1-e)) overflows float64 here;
    # a non-finite capture time must fail closed, not silently classify.
    with pytest.raises(ValueError):
        classify_impact_basin(
            _valid_inp(g0_m_s2=1e-310, normal_velocity_m_s=1.0, restitution=0.5)
        )


def _candidate(ref: BasinCellResult, **overrides: object) -> dict[str, object]:
    cand: dict[str, object] = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    cand.update(overrides)
    return cand


def test_free_flight_forged_nonzero_speed_rejected_despite_scaled_tolerance() -> None:
    # Structural postcondition: free_flight impact speed is exactly zero.
    # The scaled speed tolerance (1e-9 * sqrt(disc_scale) = 0.1 here) must
    # not let a forged nonzero speed pass parity.
    inp = _valid_inp(
        initial_clearance_m=1e12,
        normal_velocity_m_s=1e8,
        restitution=0.5,
        t_max_s=1e-9,
        g0_m_s2=10.0,
    )
    ref = classify_impact_basin(inp)
    assert ref.outcome is ImpactOutcome.FREE_FLIGHT
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [_candidate(ref, impact_speed_m_s=1e-3)])
    assert verify_basin_parity([inp], [_candidate(ref)]).passed


def test_tiny_scale_forged_zero_speed_rejected_for_impacting_outcome() -> None:
    # Structural postcondition: single_impact impact speed is > 0. At tiny
    # scale the absolute speed-tolerance floor would otherwise accept 0.
    inp = _valid_inp(
        initial_clearance_m=1e-20,
        normal_velocity_m_s=0.0,
        restitution=1.0,
        t_max_s=10.0,
        g0_m_s2=1.0,
    )
    ref = classify_impact_basin(inp)
    assert ref.outcome is ImpactOutcome.SINGLE_IMPACT
    assert 0.0 < ref.impact_speed_m_s < 1e-9
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [_candidate(ref, impact_speed_m_s=0.0)])
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [_candidate(ref, discriminant=0.0)])
    assert verify_basin_parity([inp], [_candidate(ref)]).passed


def test_tiny_scale_forged_speed_and_time_rejected_by_relative_tolerances() -> None:
    # Tolerances must scale with the recomputed reference/conditioning
    # magnitude at every scale, never a bare absolute floor of 1.0: at tiny
    # scale a forged candidate at 2x (or +9e-10 absolute) the reference
    # speed/time is orders of magnitude outside a relative tolerance.
    inp = _valid_inp(
        initial_clearance_m=1e-20,
        normal_velocity_m_s=0.0,
        restitution=1.0,
        t_max_s=10.0,
        g0_m_s2=1.0,
    )
    ref = classify_impact_basin(inp)
    assert ref.outcome is ImpactOutcome.SINGLE_IMPACT
    assert ref.impact_speed_m_s is not None and ref.t_impact_s is not None
    with pytest.raises(ValueError):
        verify_basin_parity(
            [inp], [_candidate(ref, impact_speed_m_s=ref.impact_speed_m_s + 9e-10)]
        )
    with pytest.raises(ValueError):
        verify_basin_parity(
            [inp], [_candidate(ref, impact_speed_m_s=2.0 * ref.impact_speed_m_s)]
        )
    with pytest.raises(ValueError):
        assert ref.t_impact_s is not None
        verify_basin_parity([inp], [_candidate(ref, t_impact_s=2.0 * ref.t_impact_s)])
    with pytest.raises(ValueError):
        assert ref.t_impact_s is not None
        verify_basin_parity([inp], [_candidate(ref, t_impact_s=ref.t_impact_s + 9e-10)])
    # A faithful (here exact) candidate still passes at tiny scale.
    assert verify_basin_parity([inp], [_candidate(ref)]).passed


def test_zero_parity_tolerances_rejected() -> None:
    inp = _valid_inp()
    ref = classify_impact_basin(inp)
    cand = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [cand], disc_tol=0.0)
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [cand], time_tol=0.0)
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [cand], speed_tol=0.0)


def test_discriminant_underflow_to_zero_fails_closed() -> None:
    # h>0, v>=0, g_perp>0 imply disc=v^2+2*g_perp*h>0 mathematically; at
    # extreme subnormal scale both terms underflow to 0.0 in float64, so the
    # classifier must fail closed instead of silently reporting grazing.
    with pytest.raises(ValueError):
        classify_impact_basin(
            _valid_inp(
                initial_clearance_m=1e-200,
                normal_velocity_m_s=1e-200,
                g0_m_s2=1e-200,
                t_max_s=10.0,
            )
        )
    with pytest.raises(ValueError):
        classify_impact_basin(
            _valid_inp(
                initial_clearance_m=1e-200,
                normal_velocity_m_s=0.0,
                g0_m_s2=1e-200,
                t_max_s=10.0,
            )
        )


def test_forged_zero_t_impact_rejected_in_scale_separated_chattering() -> None:
    # t_capture >> t_impact (restitution near 1): a shared max-time scale
    # would admit t_impact_s=0.0 forged at 100% relative error.
    inp = _valid_inp(
        normal_velocity_m_s=1.0,
        restitution=1.0 - 1e-9,
        t_max_s=1e18,
    )
    ref = classify_impact_basin(inp)
    assert ref.outcome is ImpactOutcome.CHATTERING_CAPTURE
    assert ref.t_impact_s is not None and ref.t_capture_s is not None
    assert ref.t_capture_s > 1e9 * ref.t_impact_s
    assert verify_basin_parity([inp], [_candidate(ref)]).passed
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [_candidate(ref, t_impact_s=0.0)])
    with pytest.raises(ValueError):
        verify_basin_parity([inp], [_candidate(ref, t_impact_s=ref.t_impact_s * 0.5)])


def test_forged_capture_before_impact_rejected() -> None:
    # With e=0, t_capture == t_impact. A 1-ULP deficit lies well inside the
    # default relative time tolerance, so only the exact cand_tcap < cand_t1
    # ordering guard rejects it with INVALID_CANDIDATE.
    inp = _valid_inp(
        initial_clearance_m=1.0,
        normal_velocity_m_s=0.0,
        restitution=0.0,
        t_max_s=10.0,
    )
    ref = classify_impact_basin(inp)
    assert ref.outcome is ImpactOutcome.CHATTERING_CAPTURE
    assert ref.t_impact_s is not None and ref.t_capture_s is not None
    assert ref.t_capture_s == ref.t_impact_s
    forged_tcap = math.nextafter(ref.t_impact_s, 0.0)
    with pytest.raises(ImpactBasinGateError, match="precedes") as exc_info:
        verify_basin_parity([inp], [_candidate(ref, t_capture_s=forged_tcap)])
    assert exc_info.value.code == "INVALID_CANDIDATE"
    assert verify_basin_parity([inp], [_candidate(ref)]).passed


@pytest.mark.parametrize("bad_t1", [True, float("nan"), float("inf"), "0.1", -1.0])
def test_forged_invalid_t_impact_rejected(bad_t1: object) -> None:
    inp = _valid_inp()
    ref = classify_impact_basin(inp)
    with pytest.raises((ValueError, TypeError)):
        verify_basin_parity([inp], [_candidate(ref, t_impact_s=bad_t1)])

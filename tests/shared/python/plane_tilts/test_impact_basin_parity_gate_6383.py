"""Failing-first TDD & DbC tests for Plane Tilts impact-basin parity gate (#6383)."""

from __future__ import annotations

import ast
import inspect
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from shared.python.plane_tilts import impact_basin_parity_gate as gate
from shared.python.plane_tilts.impact_basin_parity_gate import (
    BasinCellInput,
    BasinCellResult,
    ImpactBasinGateError,
    ImpactOutcome,
    classify_impact_basin,
    verify_basin_parity,
)

pytestmark = pytest.mark.unit

_SRC_DIR = Path(__file__).resolve().parents[4] / "src"


def _inp(**kw: object) -> BasinCellInput:
    defaults: dict[str, object] = {
        "alpha_rad": 0.0,
        "initial_clearance_m": 0.8,
        "normal_velocity_m_s": 4.0,
        "restitution": 0.5,
        "t_max_s": 1.0,
        "g0_m_s2": 10.0,
        "grazing_eps": 1e-9,
    }
    defaults.update(kw)
    return BasinCellInput(**defaults)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "exp_outcome", "exp_disc", "exp_t1", "exp_tcap", "exp_vimp"),
    [
        # Floor gravity (audit #6449 F1): disc = v^2 + 2*g*h, impact always
        # occurs unless t_1 > t_max.
        (
            {"normal_velocity_m_s": 0.0, "t_max_s": 0.39},
            ImpactOutcome.FREE_FLIGHT,
            16.0,
            None,
            None,
            0.0,
        ),
        (
            {"normal_velocity_m_s": 0.0},
            ImpactOutcome.SINGLE_IMPACT,
            16.0,
            0.4,
            None,
            4.0,
        ),
        (
            {"normal_velocity_m_s": 4.0, "t_max_s": 0.4},
            ImpactOutcome.SINGLE_IMPACT,
            32.0,
            0.16568542494923805,
            None,
            5.656854249492381,
        ),
        (
            {"normal_velocity_m_s": 5.0, "t_max_s": 0.5, "restitution": 0.5},
            ImpactOutcome.SINGLE_IMPACT,
            41.0,
            0.14031242374328487,
            None,
            6.4031242374328485,
        ),
        (
            {"normal_velocity_m_s": 5.0, "t_max_s": 10.0, "restitution": 0.5},
            ImpactOutcome.CHATTERING_CAPTURE,
            41.0,
            0.14031242374328487,
            1.4209372712298547,
            6.4031242374328485,
        ),
        (
            {"normal_velocity_m_s": 5.0, "t_max_s": 10.0, "restitution": 1.0},
            ImpactOutcome.SINGLE_IMPACT,
            41.0,
            0.14031242374328487,
            None,
            6.4031242374328485,
        ),
        (
            {"normal_velocity_m_s": 5.0, "t_max_s": 0.2, "restitution": 0.0},
            ImpactOutcome.CHATTERING_CAPTURE,
            41.0,
            0.14031242374328487,
            0.14031242374328487,
            6.4031242374328485,
        ),
        (
            {"normal_velocity_m_s": 3.0},
            ImpactOutcome.SINGLE_IMPACT,
            25.0,
            0.2,
            None,
            5.0,
        ),
    ],
)
def test_ac01_ac02_basin_classification_and_tie_breakers(
    kwargs: dict[str, object],
    exp_outcome: ImpactOutcome,
    exp_disc: float,
    exp_t1: float | None,
    exp_tcap: float | None,
    exp_vimp: float,
) -> None:
    res = classify_impact_basin(_inp(**kwargs))
    assert res.outcome is exp_outcome
    assert res.discriminant == pytest.approx(exp_disc, abs=1e-12)
    assert res.impact_speed_m_s == pytest.approx(exp_vimp, abs=1e-12)
    if res.discriminant == 0.0:
        assert not math.copysign(1.0, res.discriminant) < 0.0
    if exp_t1 is None:
        assert res.t_impact_s is None
    else:
        assert res.t_impact_s == pytest.approx(exp_t1, abs=1e-12)
    if exp_tcap is None:
        assert res.t_capture_s is None
    else:
        assert res.t_capture_s == pytest.approx(exp_tcap, abs=1e-12)


@pytest.mark.parametrize("alpha", [0.15, math.pi / 6.0, math.pi / 4.0])
def test_ac03_tilt_even_symmetry_across_domain(alpha: float) -> None:
    pos = classify_impact_basin(
        _inp(alpha_rad=alpha, normal_velocity_m_s=5.0, t_max_s=1.2)
    )
    neg = classify_impact_basin(
        _inp(alpha_rad=-alpha, normal_velocity_m_s=5.0, t_max_s=1.2)
    )
    assert pos.outcome is neg.outcome
    assert pos.discriminant == pytest.approx(neg.discriminant, abs=1e-12)
    assert pos.t_impact_s == pytest.approx(neg.t_impact_s, abs=1e-12)
    assert pos.t_capture_s == pytest.approx(neg.t_capture_s, abs=1e-12)
    assert pos.impact_speed_m_s == pytest.approx(neg.impact_speed_m_s, abs=1e-12)


def test_ac04_verify_basin_parity_pass_and_fail_closed() -> None:
    inputs = [
        _inp(normal_velocity_m_s=3.0),
        _inp(normal_velocity_m_s=4.0),
        _inp(normal_velocity_m_s=5.0),
    ]
    refs = [classify_impact_basin(x) for x in inputs]
    cands = [
        {
            "outcome": r.outcome.value,
            "discriminant": r.discriminant,
            "t_impact_s": r.t_impact_s,
            "t_capture_s": r.t_capture_s,
            "impact_speed_m_s": r.impact_speed_m_s,
        }
        for r in refs
    ]
    report = verify_basin_parity(inputs, cands)
    assert report.passed is True
    assert report.cells_checked == 3
    assert report.max_disc_err <= 1e-12

    flipped = [dict(c) for c in cands]
    flipped[1]["outcome"] = "free_flight"
    with pytest.raises(ImpactBasinGateError) as exc_flip:
        verify_basin_parity(inputs, flipped)
    assert exc_flip.value.code == "BASIN_CLASSIFICATION_MISMATCH"

    drifted = [dict(c) for c in cands]
    drifted[2]["discriminant"] = float(drifted[2]["discriminant"]) + 1e-6  # type: ignore[arg-type]
    with pytest.raises(ImpactBasinGateError) as exc_drift:
        verify_basin_parity(inputs, drifted, disc_tol=1e-9)
    assert exc_drift.value.code == "PARITY_TOLERANCE_EXCEEDED"


@pytest.mark.parametrize(
    ("bad_kwargs", "expected_code"),
    [
        ({"alpha_rad": True}, "BOOL_NOT_ALLOWED"),
        ({"normal_velocity_m_s": float("nan")}, "INVALID_SCALAR"),
        ({"t_max_s": float("inf")}, "INVALID_SCALAR"),
        ({"alpha_rad": (math.pi / 4.0) + 1e-6}, "TILT_OUT_OF_DOMAIN"),
        ({"restitution": 1.0001}, "RESTITUTION_OUT_OF_DOMAIN"),
        ({"initial_clearance_m": 0.0}, "DOMAIN_BOUND_VIOLATION"),
        ({"normal_velocity_m_s": -0.1}, "DOMAIN_BOUND_VIOLATION"),
    ],
)
def test_ac05_pre_coercion_and_domain_guards(
    bad_kwargs: dict[str, object], expected_code: str
) -> None:
    with pytest.raises(ImpactBasinGateError) as exc:
        classify_impact_basin(_inp(**bad_kwargs))
    assert exc.value.code == expected_code


def test_ac06_python_minus_O_survival_and_ast_hygiene() -> None:
    src = Path(inspect.getsourcefile(gate) or "").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    assert not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
        for n in ast.walk(tree)
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            "from shared.python.plane_tilts.impact_basin_parity_gate import "
            "BasinCellInput, ImpactBasinGateError\n"
            "try:\n"
            "    BasinCellInput(alpha_rad=True, initial_clearance_m=1.0, "
            "normal_velocity_m_s=1.0, restitution=0.5, t_max_s=1.0)\n"
            "except ImpactBasinGateError as e:\n"
            "    if e.code != 'BOOL_NOT_ALLOWED':\n"
            "        raise SystemExit(1)",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(_SRC_DIR)},
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_huge_int_scalar_fails_closed_with_gate_error() -> None:
    with pytest.raises(ImpactBasinGateError) as exc:
        _inp(alpha_rad=10**400)
    assert exc.value.code == "INVALID_SCALAR"


def test_parity_tolerances_are_relative_to_reference_scale() -> None:
    inp = _inp(
        normal_velocity_m_s=1e7,
        initial_clearance_m=0.8,
        restitution=1.0,
        t_max_s=1.0,
    )
    ref = classify_impact_basin(inp)
    cand = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant + 1e-3,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s + 1e-3,
    }
    report = verify_basin_parity([inp], [cand])
    assert report.passed is True


def test_large_scale_discriminant_is_floor_gravity_sum() -> None:
    # disc = v^2 + 2*g*h = 1e12 + 1e12 + 20 under floor gravity (audit F1);
    # capture time exceeds t_max, so this is a single impact at large scale.
    inp = _inp(
        normal_velocity_m_s=1e6,
        initial_clearance_m=5e10 + 1.0,
        t_max_s=200000.0,
    )
    res = classify_impact_basin(inp)
    assert res.outcome is ImpactOutcome.SINGLE_IMPACT
    assert res.discriminant == pytest.approx(2.0e12 + 20.0, rel=1e-12)


def test_parity_rejects_bool_nan_inf_and_wrong_types() -> None:
    inp = _inp(normal_velocity_m_s=5.0, t_max_s=0.5, restitution=0.5)
    ref = classify_impact_basin(inp)
    base = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    for field, bad in [
        ("discriminant", True),
        ("discriminant", float("nan")),
        ("impact_speed_m_s", float("inf")),
        ("t_impact_s", "0.2"),
        ("discriminant", 10**400),
    ]:
        cand = dict(base)
        cand[field] = bad
        with pytest.raises(ImpactBasinGateError):
            verify_basin_parity([inp], [cand])
    with pytest.raises(ImpactBasinGateError):
        verify_basin_parity([inp], [base], disc_tol=True)
    with pytest.raises(ImpactBasinGateError):
        verify_basin_parity([inp], [base], time_tol=float("nan"))


def test_verify_rejects_wrong_type_containers() -> None:
    inp = _inp(normal_velocity_m_s=5.0, t_max_s=0.5, restitution=0.5)
    ref = classify_impact_basin(inp)
    base = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    for bad_inputs, bad_cands in [
        (None, [base]),
        ([inp], None),
        ("x", [base]),
        ([inp], "x"),
        ((x for x in [inp]), [base]),
        ([inp], (x for x in [base])),
    ]:
        with pytest.raises(ImpactBasinGateError):
            verify_basin_parity(bad_inputs, bad_cands)  # type: ignore[arg-type]


def test_verify_rejects_forged_candidate_magnitudes() -> None:
    # Tolerances scale with the recomputed reference only: a candidate that
    # inflates its own discriminant/speed cannot widen its own tolerance.
    inp = _inp(normal_velocity_m_s=5.0, t_max_s=0.5, restitution=0.5)
    ref = classify_impact_basin(inp)
    base = {
        "outcome": ref.outcome.value,
        "discriminant": ref.discriminant,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    for field in ("discriminant", "impact_speed_m_s"):
        cand = dict(base)
        cand[field] = 1e12
        with pytest.raises(ImpactBasinGateError) as exc:
            verify_basin_parity([inp], [cand])
        assert exc.value.code == "PARITY_TOLERANCE_EXCEEDED"


def _exact_fma(a: float, b: float, c: float) -> float:
    """Single-rounded ``a*b + c`` on every supported Python version.

    ``math.fma`` only exists on Python 3.13+, but CI runs 3.11/3.12; exact
    rational arithmetic over the float64 operands then one rounding matches
    a hardware FMA (and Rust ``f64::mul_add``) bit for bit.
    """
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def _fma_candidate(inp: BasinCellInput, ref: BasinCellResult) -> dict[str, object]:
    """Candidate computed as an FMA-faithful float64 implementation would."""
    g_perp = inp.g0_m_s2 * math.cos(abs(inp.alpha_rad))
    disc = _exact_fma(
        inp.normal_velocity_m_s,
        inp.normal_velocity_m_s,
        2.0 * g_perp * inp.initial_clearance_m,
    )
    cand: dict[str, object] = {
        "outcome": ref.outcome.value,
        "discriminant": disc,
        "t_impact_s": ref.t_impact_s,
        "t_capture_s": ref.t_capture_s,
        "impact_speed_m_s": ref.impact_speed_m_s,
    }
    if disc > 0.0 and ref.outcome is ImpactOutcome.SINGLE_IMPACT:
        speed = math.sqrt(disc)
        cand["impact_speed_m_s"] = speed
        cand["t_impact_s"] = (2.0 * inp.initial_clearance_m) / (
            inp.normal_velocity_m_s + speed
        )
    return cand


def test_large_scale_parity_accepts_fma_discriminant() -> None:
    # Review 6424411854 repro (adapted to floor gravity, audit #6449 F1):
    # discriminant rounding error scales with max(v^2, 2*g_perp*h).
    inp = _inp(
        initial_clearance_m=1e8,
        normal_velocity_m_s=math.sqrt(2e8) * (1.0 + 1e-14),
        restitution=0.5,
        t_max_s=1e6,
        g0_m_s2=1.0,
    )
    ref = classify_impact_basin(inp)
    assert ref.outcome is ImpactOutcome.CHATTERING_CAPTURE
    report = verify_basin_parity([inp], [_fma_candidate(inp, ref)])
    assert report.passed is True


def test_large_scale_parity_accepts_one_ulp_of_v_squared() -> None:
    inp = _inp(
        normal_velocity_m_s=1e6,
        initial_clearance_m=5e10 + 1.0,
        t_max_s=200000.0,
        g0_m_s2=10.0,
    )
    ref = classify_impact_basin(inp)
    assert ref.outcome is ImpactOutcome.SINGLE_IMPACT
    cand = _fma_candidate(inp, ref)
    cand["discriminant"] = ref.discriminant + math.ulp(1e12)
    report = verify_basin_parity([inp], [cand])
    assert report.passed is True


def test_large_scale_single_parity_accepts_fma_candidate() -> None:
    inp = _inp(
        initial_clearance_m=5e10,
        normal_velocity_m_s=math.sqrt(2.0 * 10.0 * 5e10 + 5e3),
        restitution=1.0,
        t_max_s=1e6,
        g0_m_s2=10.0,
    )
    ref = classify_impact_basin(inp)
    assert ref.outcome is ImpactOutcome.SINGLE_IMPACT
    report = verify_basin_parity([inp], [_fma_candidate(inp, ref)])
    assert report.passed is True


def test_large_scale_parity_still_rejects_forged_values() -> None:
    inp = _inp(
        initial_clearance_m=5e10,
        normal_velocity_m_s=math.sqrt(2.0 * 10.0 * 5e10 + 5e3),
        restitution=1.0,
        t_max_s=1e6,
        g0_m_s2=10.0,
    )
    ref = classify_impact_basin(inp)
    base = _fma_candidate(inp, ref)
    for field, bad in [
        ("discriminant", ref.discriminant * 2.0),
        ("impact_speed_m_s", ref.impact_speed_m_s + 10.0),
    ]:
        cand = dict(base)
        cand[field] = bad
        with pytest.raises(ImpactBasinGateError) as exc:
            verify_basin_parity([inp], [cand])
        assert exc.value.code == "PARITY_TOLERANCE_EXCEEDED"

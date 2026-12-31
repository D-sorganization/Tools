"""Representability of the panel's RATTLE conservation measurements (#6559)."""

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from shared.python.falling_chain import (
    FIXTURE_RELATIVE_PATH,
    ChainMesh,
    ChainRun,
    FallingChainError,
    benchmarks,
    load_benchmark_fixture,
    run_free_fall_benchmark,
    run_supported_u_drop_benchmark,
    simulate,
)

_ErrorMode = Literal["ignore", "raise"]
_STEP = 1 / 128
_UNIT_LINK = ((0.0, 0.0), (1.0, 0.0))
_UNIT_MASSES = (1.0, 1.0)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize(
    ("mass", "speed"),
    [
        (2.0**1023, 0.0),  # Total mass overflows even at exact rest.
        (1.0, 2.0**512),  # Kinetic energy exceeds binary64.
        (1.0, 2.0**-600),  # Kinetic energy rounds to zero despite motion.
    ],
)
def test_invalid_initial_scales_fail_closed(
    mode: _ErrorMode, mass: float, speed: float
) -> None:
    """A zero or infinite denominator cannot certify a moving chain."""
    with np.errstate(all=mode), pytest.raises(FallingChainError):
        ChainMesh(
            lengths_m=(1.0,),
            masses_kg=(mass, mass),
            positions=_UNIT_LINK,
            velocities=((0.0, speed),) * 2,
            gravity_mps2=0.0,
        )


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_finite_speed_does_not_guarantee_finite_angular_scale(mode: _ErrorMode) -> None:
    """M and L are finite, but M L V_c = 2**1051 is unrepresentable."""
    length = 2.0**100
    with np.errstate(all=mode), pytest.raises(FallingChainError):
        mesh = ChainMesh(
            lengths_m=(length,),
            masses_kg=(2.0**950,) * 2,
            positions=((0.0, 0.0), (length, 0.0)),
            velocities=((1.0, 0.0),) * 2,
            gravity_mps2=0.0,
        )
        simulate(mesh, _STEP, _STEP)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("height", [2.0**1021, -(2.0**1021)])
def test_unrepresentable_potential_is_not_published(
    mode: _ErrorMode, height: float
) -> None:
    """A finite height difference cannot make the absolute energy representable."""
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=_UNIT_MASSES,
        positions=((0.0, height), (1.0, height)),
        gravity_mps2=4.0,
    )
    with np.errstate(all=mode), pytest.raises(FallingChainError):
        simulate(mesh, _STEP, _STEP)


@pytest.mark.parametrize("speed", [0.0, 2.0**-500, 2.0**500])
def test_representable_uniform_translation_preserves_exact_scales(speed: float) -> None:
    """Uniform transverse translation has K = speed² and zero net impulse."""
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=_UNIT_MASSES,
        positions=_UNIT_LINK,
        velocities=((0.0, speed),) * 2,
        gravity_mps2=0.0,
    )
    run = simulate(mesh, _STEP, _STEP)
    assert run.v_c == speed
    np.testing.assert_array_equal(run.kinetic_energy_j, [speed**2] * 2)
    assert run.energy_residual == run.linear_residual == run.angular_residual == 0.0


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_weight_below_energy_resolution_fails_closed(mode: _ErrorMode) -> None:
    """A positive gravity scale cannot use the exact-rest convention."""
    with np.errstate(all=mode), pytest.raises(FallingChainError):
        mesh = ChainMesh(
            lengths_m=(1.0,),
            masses_kg=(2.0**-500,) * 2,
            positions=_UNIT_LINK,
            gravity_mps2=2.0**-600,
        )
        simulate(mesh, _STEP, _STEP)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_nonfinite_angular_momentum_is_not_a_conservation_result(
    mode: _ErrorMode,
) -> None:
    """Large moment arms can overflow the sum even with finite cross products."""
    arm = 2.0**1022
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=_UNIT_MASSES,
        positions=((arm, 0.0), (arm, 1.0)),
        velocities=((0.0, 2.0),) * 2,
        gravity_mps2=0.0,
    )
    with np.errstate(all=mode), pytest.raises(FallingChainError):
        simulate(mesh, _STEP, _STEP)


def test_nonfinite_reduction_cannot_escape_in_the_run_record() -> None:
    """Reductions without a floating-point trap must still satisfy the contract."""
    mesh = ChainMesh(lengths_m=(1.0,), masses_kg=_UNIT_MASSES, positions=_UNIT_LINK)
    run = simulate(mesh, _STEP, _STEP)
    with pytest.raises(FallingChainError, match="linear_residual"):
        replace(run, linear_residual=float("nan"))
    with pytest.raises(FallingChainError, match="link_tension_n"):
        replace(run, link_tension_n=np.full_like(run.link_tension_n, np.inf))


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_unrepresentable_initial_separation_fails_closed(mode: _ErrorMode) -> None:
    """A finite pair of coordinates can have an unrepresentable separation."""
    radius = 2.0**1023
    with np.errstate(all=mode), pytest.raises(FallingChainError):
        ChainMesh(
            lengths_m=(1.0,),
            masses_kg=_UNIT_MASSES,
            positions=((-radius, 0.0), (radius, 0.0)),
            gravity_mps2=0.0,
        )


def _horizontal_rod(length: float, tip_speed: float = 0.0) -> ChainMesh:
    return ChainMesh(
        lengths_m=(length,),
        masses_kg=_UNIT_MASSES,
        positions=((0.0, 0.0), (length, 0.0)),
        velocities=((0.0, 0.0), (0.0, tip_speed)),
        gravity_mps2=0.0,
    )


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_zero_defect_bound_cannot_certify_a_stretched_rod(mode: _ErrorMode) -> None:
    """A transverse drift d/64 adds d²/4096, which rounds to zero in SI."""
    length = 2.0**-535
    dt = 1.0 / 64
    mesh = _horizontal_rod(length, tip_speed=length)
    assert length**2 + (length * dt) ** 2 == length**2
    with np.errstate(all=mode), pytest.raises(FallingChainError):
        simulate(mesh, dt, dt)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("exponent", [-518, 512])
def test_unresolved_squared_lengths_refuse_rest(
    mode: _ErrorMode, exponent: int
) -> None:
    """The browser and Python must both refuse a zero or infinite bound."""
    with np.errstate(all=mode), pytest.raises(FallingChainError):
        simulate(_horizontal_rod(2.0**exponent), _STEP, _STEP)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("exponent", [-517, 511])
def test_adjacent_resolved_lengths_retain_rest(mode: _ErrorMode, exponent: int) -> None:
    """The smallest nonzero defect bound is usable even under strict NumPy."""
    mesh = _horizontal_rod(2.0**exponent)
    with np.errstate(all=mode):
        run = simulate(mesh, _STEP, _STEP)
    np.testing.assert_array_equal(run.positions[-1], mesh.positions)
    np.testing.assert_array_equal(run.velocities[-1], mesh.velocities)
    np.testing.assert_array_equal(run.link_tension_n, 0.0)
    np.testing.assert_array_equal(run.support_impulse_n, 0.0)


_ANCHOR_CASES = (Path(__file__).resolve().parents[4] / FIXTURE_RELATIVE_PATH).with_name(
    "falling_chain_anchor_limits.json"
)


@pytest.mark.parametrize("row", json.loads(_ANCHOR_CASES.read_text(encoding="utf-8")))
@pytest.mark.parametrize("sign", [-1, 1])
def test_fixed_mass_sets_launch_tangency_limit(
    row: dict[str, float], sign: int
) -> None:
    """Check the browser boundary and its adjacent float against the Python solver."""

    def launch(axial: float) -> ChainMesh:
        return ChainMesh(
            lengths_m=(1.0,),
            masses_kg=(row["anchorKg"], 1.0),
            positions=((0.0, 0.0), (0.0, -1.0)),
            velocities=((0.0, 0.0), (4.0, sign * axial)),
            gravity_mps2=0.0,
            pinned={0: (0.0, 0.0)},
        )

    run = simulate(launch(row["limitMs"]), _STEP, _STEP)
    assert run.v_c == row["speedMs"]
    assert row["limitMs"] == 1e-10 * run.v_c
    assert row["outsideMs"] == math.nextafter(row["limitMs"], math.inf)
    with pytest.raises(FallingChainError, match="tangency"):
        launch(row["outsideMs"])


def test_nominal_step_limit_precedes_final_step_shortening() -> None:
    """A short observation window cannot legalize an excessive nominal step."""
    limit, duration = 0.02, 1 / 128
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=_UNIT_MASSES,
        positions=_UNIT_LINK,
        velocities=((0.0, 0.0),) * 2,
        gravity_mps2=1,
    )
    for dt in (math.nextafter(limit, 0), limit):
        run = simulate(mesh, dt, duration)
        np.testing.assert_array_equal(run.time_s, [0, duration])
        np.testing.assert_array_equal(run.velocities[-1, :, 1], [-duration] * 2)
    with pytest.raises(FallingChainError, match="dt_s"):
        simulate(mesh, math.nextafter(limit, math.inf), duration)


def test_gravity_limit_for_both_falling_chain_benchmarks() -> None:
    """Pin the inclusive mesh limit and its two binary64 neighbors for the mirror."""
    limit, timestep = 1_000.0, 2.0**-16
    for gravity in (math.nextafter(limit, 0), limit):
        free = run_free_fall_benchmark(
            timestep, links=2, gravity_m_s2=gravity, duration_s=timestep
        )
        assert free.gravity_m_s2 == gravity
        assert free.max_tension_n == 0
        drop = run_supported_u_drop_benchmark(
            timestep, chords=8, leg_segments=3, gravity_m_s2=gravity
        )
        assert drop.duration_s == 0.5 * math.sqrt(1 / gravity)
        assert drop.support_impulse_ns[1] > 0

    outside = math.nextafter(limit, math.inf)
    with pytest.raises(FallingChainError, match="gravity_mps2"):
        run_free_fall_benchmark(timestep, gravity_m_s2=outside)
    with pytest.raises(FallingChainError, match="gravity_mps2"):
        run_supported_u_drop_benchmark(timestep, gravity_m_s2=outside)


# At this step ½dt² ties between zero and the smallest positive binary64.
_HALF_SQUARE_TIE_S = 2.0**-537
_GRID_STEP_S = 2.0**-485  # One ulp here is exactly the tie step.


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize(
    ("step", "duration"),
    [
        (_HALF_SQUARE_TIE_S, _HALF_SQUARE_TIE_S),
        (_STEP, _HALF_SQUARE_TIE_S),
        (_GRID_STEP_S, math.nextafter(_GRID_STEP_S, math.inf)),
    ],
)
def test_unresolved_position_kick_rejects_entire_run(
    mode: _ErrorMode, step: float, duration: float
) -> None:
    """A nonzero velocity kick cannot certify a zero RATTLE position coefficient."""
    with np.errstate(all=mode), pytest.raises(FallingChainError, match="dt_s"):
        run_free_fall_benchmark(step, links=2, gravity_m_s2=8.0, duration_s=duration)


@pytest.mark.parametrize("nominal", [True, False])
@pytest.mark.parametrize(("gravity", "units"), [(1, 1), (3, 2), (8, 4), (1000, 500)])
def test_first_resolvable_position_kick_preserves_free_fall(
    nominal: bool, gravity: int, units: int
) -> None:
    """Just above the tie, g dt²/2 rounds to ceil(g/2) subnormal units."""
    duration = math.nextafter(_HALF_SQUARE_TIE_S, math.inf)
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=_UNIT_MASSES,
        positions=_UNIT_LINK,
        gravity_mps2=gravity,
    )
    run = simulate(mesh, duration if nominal else _STEP, duration)
    np.testing.assert_array_equal(run.positions[-1, :, 1], -units * math.ulp(0.0))
    np.testing.assert_array_equal(run.velocities[-1, :, 1], -gravity * duration)


def test_free_fall_rounds_once_when_gravity_restores_normal_range() -> None:
    """The exact binary64 product lies above a tie lost in g times dt."""
    step = math.ldexp(1.6, -516)
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=_UNIT_MASSES,
        positions=_UNIT_LINK,
        gravity_mps2=1000,
    )
    run = simulate(mesh, step, step)
    expected = -float.fromhex("0x1.4000000000001p-1022")
    np.testing.assert_array_equal(run.positions[-1, :, 1], expected)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_gravity_drift_straddling_the_apex(offset: int) -> None:
    """Adjacent launch speeds must finish on opposite sides of the launch plane."""
    dt = 0.0005
    # In binary64, 5 * dt is exactly 0.0025. The two large terms cancel.
    delta = offset * math.ulp(0.0025)
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=_UNIT_MASSES,
        positions=_UNIT_LINK,
        velocities=((0.0, 0.0025 + delta),) * 2,
        gravity_mps2=10,
    )
    run = simulate(mesh, dt, dt)
    np.testing.assert_array_equal(run.positions[-1, :, 1], delta * dt)
    np.testing.assert_array_equal(run.link_tension_n, 0.0)


def test_shared_nonzero_tangency_scale() -> None:
    """A tolerated launch defect still contributes to the peak before projection."""
    probe = load_benchmark_fixture()["tangency_probe"]
    length = probe["link_m"]
    mesh = ChainMesh(
        lengths_m=[length],
        masses_kg=_UNIT_MASSES,
        positions=[(0, 0), (length, 0)],
        velocities=[(0, 0), (probe["relative_speed_m_s"], 0)],
        gravity_mps2=probe["gravity_m_s2"],
    )
    run = simulate(mesh, _STEP, _STEP)
    # d = 2, V_c = 4 and Jv = 2^-33, all exact binary values.
    assert run.v_c == 4
    assert run.tangency_error == probe["peak_error"] == 2.0**-36


def test_free_fall_detects_common_transient_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A common velocity error can vanish before the final, partial step."""

    def disturbed(mesh: ChainMesh, dt: float, duration: float) -> ChainRun:
        run = simulate(mesh, dt, duration)
        run.velocities[1] += np.array([3.0, 4.0]) * dt
        return run

    monkeypatch.setattr(benchmarks, "simulate", disturbed)
    report = run_free_fall_benchmark(_STEP, gravity_m_s2=8, duration_s=1.5 * _STEP)
    assert report.node_acceleration_spread_m_s2 == 0
    assert report.max_mean_acceleration_error_m_s2 == 5

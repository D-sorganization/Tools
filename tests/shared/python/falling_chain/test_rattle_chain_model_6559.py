"""Failing-first contract tests for the canonical Falling-Chain RATTLE kernel.

Implements the slice of Tools#6559 (Panel th_2db7a57432f0): the planar
bilateral-link RATTLE solver, its fail-closed mesh contract, benchmark 1
(unsupported free fall) and the conservation residuals. The whip benchmark,
the folded U-drop transfer case and the mirrored browser JS core are tracked
as follow-up slices on #6559.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from shared.python.falling_chain.rattle_chain_model import (
    DRIFT_TOL,
    RESIDUAL_TOL,
    TANGENCY_TOL,
    ChainMesh,
    FallingChainError,
    simulate,
)

G = 9.80665


def _free_chain(nodes: int = 16, length_m: float = 1.0) -> ChainMesh:
    d = length_m / (nodes - 1)
    positions = tuple(
        (i * d * 0.7071067811865476, -i * d * 0.7071067811865476) for i in range(nodes)
    )
    return ChainMesh(
        lengths_m=(d,) * (nodes - 1),
        masses_kg=(0.25,) * nodes,
        positions=positions,
    )


def _pendulum_mesh() -> ChainMesh:
    return ChainMesh(
        lengths_m=(1.0,),
        masses_kg=(1.0, 1.0),
        positions=((0.0, 0.0), (1.0, 0.0)),
        pinned={0: (0.0, 0.0)},
        gravity_mps2=G,
    )


def test_free_fall_shape_is_preserved_and_every_node_accelerates_at_g() -> None:
    mesh = _free_chain()
    run = simulate(mesh, dt_s=1.0e-3, duration_s=0.2)
    t = run.time_s
    start = mesh.positions
    for i, (x0, y0) in enumerate(start):
        expected_y = y0 - 0.5 * G * t**2
        assert np.max(np.abs(run.positions[:, i, 1] - expected_y)) <= 1e-12
        # Sub-target floating-point noise on |e|^2 can fire Newton-SHAKE late
        # in the run; shape preservation is judged at the panel drift scale.
        assert np.max(np.abs(run.positions[:, i, 0] - x0)) <= 1e-10
        assert np.max(np.abs(run.velocities[:, i, 1] + G * t)) <= 1e-10
    # Zero tension to well below the mesh weight scale (0.25*G ~ 2.45 N/link);
    # the 1e-9 floor absorbs sub-target Newton-SHAKE noise firings.
    assert np.max(np.abs(run.link_tension_n)) <= 1e-6
    assert np.max(np.abs(run.support_impulse_n)) == 0.0


def test_free_fall_residuals_and_drifts_meet_panel_thresholds() -> None:
    run = simulate(_free_chain(), dt_s=1.0e-3, duration_s=0.2)
    assert run.link_length_drift <= DRIFT_TOL
    assert run.tangency_error <= TANGENCY_TOL
    assert run.energy_residual < RESIDUAL_TOL
    assert run.linear_residual < RESIDUAL_TOL
    assert run.angular_residual < RESIDUAL_TOL


@pytest.mark.parametrize(
    "height", [0.0, 2.0**40, -(2.0**40), 2.0**42, 2.0**44, -(2.0**44)]
)
def test_free_fall_energy_uses_the_recorded_drop(height: float) -> None:
    """A lost displacement must register as energy drift at either height sign."""
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=(1.0, 2.0),
        positions=((0.0, height), (1.0, height)),
        velocities=((1 / 16, 0.0), (1 / 16, 0.0)),
        gravity_mps2=4.0,
    )
    step = 1 / 64
    run = simulate(mesh, dt_s=step, duration_s=step)
    # At 2**44 even half the smaller adjacent spacing exceeds g dt² / 2.
    # At +2**42 the fall is one downward ulp, but the weighted sum loses it.
    resolved = abs(height) <= 2.0**42
    assert run.positions[-1, 0, 1] - height == (-1 / 2048 if resolved else 0)
    assert run.kinetic_energy_j[-1] - run.kinetic_energy_j[0] == 3 / 512
    assert run.energy_residual == (0 if resolved else 1 / 2048)


def test_supported_single_link_follows_the_rigid_pendulum_energy_integral() -> None:
    mesh = _pendulum_mesh()
    run = simulate(mesh, dt_s=2.5e-4, duration_s=0.4)
    pos, vel = run.positions, run.velocities
    assert np.max(np.linalg.norm(pos[:, 0], axis=1)) <= 1e-15  # support pinned exactly
    chord = np.linalg.norm(pos[:, 1] - pos[:, 0], axis=1)
    assert np.max(np.abs(chord - 1.0)) <= 1e-10  # link length drift
    drop = -pos[:, 1, 1]  # vertical descent from the horizontal release
    speed = np.linalg.norm(vel[:, 1], axis=1)
    assert np.max(np.abs(speed - np.sqrt(2.0 * G * np.clip(drop, 0.0, None)))) <= 1e-6
    # Rigid-rod reaction: T = 3 m g sin(phi), sin(phi) = vertical drop / length.
    tension = run.link_tension_n[:-1, 0]
    mid = slice(400, tension.shape[0])
    assert np.all(tension[mid] > 0.0)
    assert (
        np.max(np.abs(tension[mid] - 3.0 * 1.0 * G * drop[mid]))
        <= 5e-3 * tension[mid].max()
    )
    assert run.energy_residual < RESIDUAL_TOL
    assert run.linear_residual < RESIDUAL_TOL
    assert run.angular_residual < RESIDUAL_TOL


def test_supported_chain_meets_angular_gate_at_coarse_dt_and_non_origin_pin() -> None:
    coarse = simulate(_pendulum_mesh(), dt_s=1.0e-3, duration_s=0.4)
    assert coarse.angular_residual < RESIDUAL_TOL
    shifted = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=(1.0, 1.0),
        positions=((2.0, 3.0), (3.0, 3.0)),
        pinned={0: (2.0, 3.0)},
        gravity_mps2=G,
    )
    shifted_run = simulate(shifted, dt_s=5.0e-4, duration_s=0.4)
    assert shifted_run.energy_residual < RESIDUAL_TOL
    assert shifted_run.linear_residual < RESIDUAL_TOL
    assert shifted_run.angular_residual < RESIDUAL_TOL


def test_adjacent_pinned_nodes_simulate_cleanly_with_free_tail() -> None:
    mesh = ChainMesh(
        lengths_m=(1.0, 1.0),
        masses_kg=(1.0, 1.0, 1.0),
        positions=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)),
        pinned={0: (0.0, 0.0), 1: (1.0, 0.0)},
        gravity_mps2=G,
    )
    run = simulate(mesh, dt_s=5.0e-4, duration_s=0.2)
    assert (
        np.max(np.linalg.norm(run.positions[:, 0] - np.array([0.0, 0.0]), axis=1))
        <= 1e-15
    )
    assert (
        np.max(np.linalg.norm(run.positions[:, 1] - np.array([1.0, 0.0]), axis=1))
        <= 1e-15
    )
    assert run.positions[-1, 2, 1] < -0.1
    assert np.max(np.abs(run.link_tension_n[:, 0])) == 0.0
    assert run.link_length_drift <= DRIFT_TOL
    assert run.tangency_error <= TANGENCY_TOL
    assert run.energy_residual < RESIDUAL_TOL
    assert run.linear_residual < RESIDUAL_TOL
    assert run.angular_residual < RESIDUAL_TOL


def test_tangent_initial_velocity_at_zero_gravity_conserves_energy() -> None:
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=(1.0, 1.0),
        positions=((0.0, 0.0), (1.0, 0.0)),
        velocities=((0.0, 0.0), (0.0, 5.0)),
        pinned={0: (0.0, 0.0)},
        gravity_mps2=0.0,
    )
    run = simulate(mesh, dt_s=5.0e-4, duration_s=0.1)
    assert run.link_length_drift <= DRIFT_TOL
    assert run.tangency_error <= TANGENCY_TOL
    assert run.energy_residual < RESIDUAL_TOL
    assert run.angular_residual < RESIDUAL_TOL


def test_characteristic_velocity_scale_is_recorded() -> None:
    mesh = _pendulum_mesh()
    run = simulate(mesh, dt_s=2.5e-4, duration_s=0.1)
    assert run.v_c == pytest.approx(math.sqrt(G * 1.0), rel=1e-12)


def test_package_reexports_the_single_kernel_contract() -> None:
    """The package re-exports the kernel; there is no second solver module."""
    import shared.python.falling_chain as package
    import shared.python.falling_chain.mesh_contract as kernel_contract
    import shared.python.falling_chain.rattle_chain_model as kernel_model

    assert package.FallingChainError is kernel_model.FallingChainError
    assert package.ChainMesh is kernel_contract.ChainMesh
    assert kernel_model.ChainMesh is kernel_contract.ChainMesh
    assert package.simulate is kernel_model.simulate


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("masses_kg", (1.0, 0.0)),
        ("masses_kg", (1.0, -2.0)),
        ("masses_kg", (1.0, float("nan"))),
        ("masses_kg", (1.0, float("inf"))),
        ("masses_kg", (1.0, True)),
        ("masses_kg", (1.0, "2")),
        ("lengths_m", (0.0,)),
        ("lengths_m", (float("nan"),)),
        ("lengths_m", (-1.0,)),
        ("lengths_m", ("1",)),
        ("positions", ((0.0, 0.0), (1.0, float("inf")))),
        ("positions", ((0.0, 0.0),)),
        ("positions", ((0.0, 0.0), (1.5, 0.0))),
        ("velocities", ((0.0, 0.0), (float("nan"), 0.0))),
        ("velocities", ((0.0, 0.0), (5.0, 0.0))),
        ("velocities", ""),
        ("velocities", 123),
        ("pinned", [0]),
        ("gravity_mps2", True),
    ],
)
def test_mesh_contract_fails_closed(field: str, value: object) -> None:
    base: dict[str, object] = {
        "lengths_m": (1.0,),
        "masses_kg": (1.0, 1.0),
        "positions": ((0.0, 0.0), (1.0, 0.0)),
    }
    base[field] = value
    with pytest.raises(FallingChainError):
        ChainMesh(**base)  # type: ignore[arg-type]


def test_non_tangent_initial_velocity_at_zero_gravity_fails_closed() -> None:
    with pytest.raises(FallingChainError):
        ChainMesh(
            lengths_m=(1.0,),
            masses_kg=(1.0, 1.0),
            positions=((0.0, 0.0), (1.0, 0.0)),
            velocities=((0.0, 0.0), (5.0, 0.0)),
            gravity_mps2=0.0,
        )


def test_pinned_index_out_of_range_fails_closed() -> None:
    with pytest.raises(FallingChainError):
        ChainMesh(
            lengths_m=(1.0,),
            masses_kg=(1.0, 1.0),
            positions=((0.0, 0.0), (1.0, 0.0)),
            pinned={2: (0.0, 0.0)},
        )


@pytest.mark.parametrize(
    ("dt_s", "duration_s"),
    [
        (0.0, 0.1),
        (-1.0e-3, 0.1),
        (float("nan"), 0.1),
        (True, 0.1),
        (1.0e-3, 0.0),
        (1.0e-3, -0.5),
        (1.0e-3, 1.0e4),
        (math.ulp(0.0), 1.0),
        (1.0e-3, True),
        (0.5, 0.1),
    ],
)
def test_integrator_arguments_fail_closed(dt_s: float, duration_s: float) -> None:
    with pytest.raises(FallingChainError):
        simulate(_pendulum_mesh(), dt_s=dt_s, duration_s=duration_s)


@pytest.mark.parametrize(
    "duration", [0.00025, 0.00225, 0.00275, math.nextafter(0.002, math.inf)]
)
def test_partial_step_preserves_free_fall_to_requested_time(duration: float) -> None:
    """A short last step must advance velocity even below position resolution."""
    run = simulate(_free_chain(), dt_s=0.001, duration_s=duration)
    assert run.time_s[-1] == duration
    assert np.all(np.diff(run.time_s) > 0)
    np.testing.assert_allclose(run.velocities[-1, :, 1], -G * duration, rtol=1e-10)
    assert run.linear_residual < RESIDUAL_TOL


def test_partial_step_support_ledger_uses_only_elapsed_time() -> None:
    """A supported stationary vertical link transfers its full weight to the pin."""
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=(1.0, 2.0),
        positions=((2.0, 0.0), (2.0, -1.0)),
        pinned={0: (2.0, 0.0)},
        gravity_mps2=8.0,
    )
    run = simulate(mesh, dt_s=1 / 128, duration_s=5 / 256)
    np.testing.assert_array_equal(run.time_s, [0, 2 / 256, 4 / 256, 5 / 256])
    np.testing.assert_allclose(run.support_impulse_n[:, 1], 24 * run.time_s, rtol=1e-12)
    assert run.linear_residual < RESIDUAL_TOL
    assert run.angular_residual < RESIDUAL_TOL


@pytest.mark.parametrize("origin", [0.0, 2.0**40, -(2.0**40)])
def test_pin_cannot_move_by_a_link_after_a_change_of_origin(origin: float) -> None:
    """A support one metre from the supplied node is a different constraint."""
    with pytest.raises(FallingChainError, match="must start at its anchor"):
        ChainMesh(
            lengths_m=(1.0,),
            masses_kg=(1.0, 1.0),
            positions=((origin, 0.0), (origin + 1.0, 0.0)),
            pinned={0: (origin, 1.0)},
        )


@pytest.mark.parametrize("speed", [1.0, -(2.0**-42), math.ulp(0.0)])
def test_fixed_node_cannot_carry_transverse_momentum(speed: float) -> None:
    """A fixed support cannot discard velocity at the first kick."""
    with pytest.raises(FallingChainError, match="must start at rest"):
        ChainMesh(
            lengths_m=(1.0,),
            masses_kg=(1.0, 1.0),
            positions=((0.0, 0.0), (1.0, 0.0)),
            velocities=((0.0, 0.0), (0.0, speed)),
            pinned={1: (1.0, 0.0)},
        )


def test_pin_requires_the_supplied_coordinate_even_at_one_ulp() -> None:
    """A prescribed coordinate is never solved for by Newton-SHAKE."""
    with pytest.raises(FallingChainError, match="must start at its anchor"):
        ChainMesh(
            lengths_m=(1.0,),
            masses_kg=(1.0, 1.0),
            positions=((0.0, 0.0), (1.0, 0.0)),
            pinned={1: (math.nextafter(1.0, 2.0), 0.0)},
        )


@pytest.mark.parametrize(
    ("height", "speed", "dt", "expected_height"),
    [
        (1.0 + 2.0**-52, 2.0**-27, 2.0**-26, 1.0 + 2.0**-52),
        (-(2.0**-53), 1.0, 2.0**-53, -(2.0**-107)),
        (2.0**-52, -1.0, 2.0**-52, -(2.0**-105)),
    ],
)
def test_free_fall_cancellation(
    height: float, speed: float, dt: float, expected_height: float
) -> None:
    """Resolve both symmetric apex crossings and cancellations of linear drift."""
    mesh = ChainMesh(
        lengths_m=(1.0,),
        masses_kg=(1.0, 2.0),
        positions=((0.0, height), (1.0, height)),
        velocities=((0.0, speed),) * 2,
        gravity_mps2=1.0,
    )
    run = simulate(mesh, dt, dt)
    np.testing.assert_array_equal(run.positions[-1, :, 1], expected_height)
    np.testing.assert_array_equal(run.velocities[-1, :, 1], speed - dt)
    np.testing.assert_array_equal(run.link_tension_n, 0.0)


@pytest.mark.parametrize("nominal", [2.0**-40, 2.0**-29])
def test_short_kick_transmits_weight_to_both_supports(nominal: float) -> None:
    """A short nominal or terminal step still carries the full static load."""
    mesh = ChainMesh(
        lengths_m=(1.0, 1.0, 1.0),
        masses_kg=(1.0, 2.0, 4.0, 8.0),
        positions=((0.0, 1.0), (0.0, 0.0), (1.0, 0.0), (1.0, -1.0)),
        pinned={1: (0.0, 0.0), 2: (1.0, 0.0)},
        gravity_mps2=8.0,
    )
    # The final kick is below the scaled Jv tolerance. The upper link is
    # compressed, the lower one is in tension and the fixed span carries none.
    duration = nominal + 2.0**-41
    run = simulate(mesh, nominal, duration)
    np.testing.assert_array_equal(run.link_tension_n, [[-8, 0, 64]] * 2)
    np.testing.assert_array_equal(run.support_reaction_n[:, :, 1], [[0, 24, 96, 0]] * 2)
    np.testing.assert_array_equal(run.support_impulse_n[:, 1], 120 * run.time_s)
    np.testing.assert_array_equal(run.velocities, 0.0)
    assert run.linear_residual == run.angular_residual == 0.0

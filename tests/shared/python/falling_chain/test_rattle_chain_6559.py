"""Acceptance tests for the canonical planar bilateral-link RATTLE solver (#6559).

The solver is the canonical Falling-Chain/Whip core specified by expert-panel
record ``th_2db7a57432f0``. It models a planar chain as point masses ``m_i`` at
Cartesian positions ``q_i`` joined by bilateral links of length ``d_i``::

    C_i(q) = 0.5 * (||q_{i+1} - q_i||**2 - d_i**2) = 0

with RATTLE position/velocity projection, O(N) tridiagonal Newton-SHAKE on the
squared-length defect, and support-reaction impulse recovery at fixed nodes.
"""

from __future__ import annotations

import numpy as np
import pytest

from shared.python.falling_chain import (
    ChainState,
    ChainTopology,
    ConstraintSolverError,
    RattleSolver,
)

pytestmark = pytest.mark.unit

GRAVITY = 9.80665
LINK_LENGTH_DRIFT_LIMIT = 1e-10
TANGENCY_LIMIT = 1e-10


def _uniform_topology(
    n_links: int,
    *,
    length_m: float = 1.0,
    total_mass_kg: float = 1.0,
    fixed: tuple[int, ...] = (),
) -> ChainTopology:
    link_length = length_m / n_links
    node_masses = np.full(n_links + 1, total_mass_kg / (n_links + 1), dtype=np.float64)
    return ChainTopology(
        link_lengths_m=np.full(n_links, link_length, dtype=np.float64),
        node_masses_kg=node_masses,
        fixed_node_indices=fixed,
    )


def _straight_along_x(topology: ChainTopology) -> ChainState:
    x = np.concatenate(([0.0], np.cumsum(topology.link_lengths_m)))
    positions = np.column_stack((x, np.zeros_like(x)))
    velocities = np.zeros_like(positions)
    return ChainState(positions_m=positions, velocities_m_s=velocities)


def _hanging_state(topology: ChainTopology) -> ChainState:
    """Return a chain at rest hanging straight down from a fixed top node."""
    y = -np.concatenate(([0.0], np.cumsum(topology.link_lengths_m)))
    positions = np.column_stack((np.zeros_like(y), y))
    return ChainState(positions_m=positions, velocities_m_s=np.zeros_like(positions))


def _link_lengths(positions: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(positions, axis=0), axis=1)


def _relative_link_drift(positions: np.ndarray, topology: ChainTopology) -> float:
    measured = _link_lengths(positions)
    return float(
        np.max(np.abs(measured - topology.link_lengths_m) / topology.link_lengths_m)
    )


def _max_tangency_error(state: ChainState, topology: ChainTopology) -> float:
    gap = np.diff(state.positions_m, axis=0)
    relative_velocity = np.diff(state.velocities_m_s, axis=0)
    axial = np.sum(gap * relative_velocity, axis=1)
    return float(np.max(np.abs(axial) / topology.link_lengths_m))


def test_free_fall_preserves_shape_and_carries_no_tension() -> None:
    """An unsupported straight chain accelerates rigidly at g with zero tension."""
    topology = _uniform_topology(6)
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    state = _straight_along_x(topology)
    dt = 1e-4

    for _ in range(500):
        step = solver.step(state, dt)
        state = step.state
        assert (
            float(np.max(np.abs(step.link_tensions_n)))
            <= 1e-10 * topology.node_masses_kg.max() * GRAVITY
        )

    expected_velocity = -GRAVITY * 500 * dt
    vel_scale = abs(expected_velocity)
    assert np.allclose(
        state.velocities_m_s[:, 1], expected_velocity, rtol=1e-12, atol=0.0
    )
    assert np.allclose(
        state.velocities_m_s[:, 0], 0.0, rtol=0.0, atol=1e-12 * vel_scale
    )
    assert _relative_link_drift(state.positions_m, topology) <= LINK_LENGTH_DRIFT_LIMIT
    start = _straight_along_x(topology).positions_m
    displacement = state.positions_m - start
    disp_scale = float(np.linalg.norm(displacement[0]))
    assert np.allclose(
        displacement,
        np.repeat(displacement[:1], len(displacement), axis=0),
        rtol=1e-12,
        atol=1e-12 * disp_scale,
    )


def test_hanging_chain_at_rest_reports_static_link_tensions() -> None:
    """A hanging chain at rest must stay still and carry the weight below each link."""
    topology = _uniform_topology(5, total_mass_kg=0.6, fixed=(0,))
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    state = _hanging_state(topology)

    step = solver.step(state, 1e-4)

    length_scale = topology.total_length_m
    speed_scale = solver.characteristic_speed_m_s
    assert np.allclose(
        step.state.positions_m, state.positions_m, rtol=1e-12, atol=1e-12 * length_scale
    )
    assert np.allclose(
        step.state.velocities_m_s, 0.0, rtol=0.0, atol=1e-12 * speed_scale
    )
    weight_below = np.cumsum(topology.node_masses_kg[::-1])[::-1][1:]
    force_scale = topology.total_mass_kg * GRAVITY
    assert np.allclose(
        step.link_tensions_n,
        GRAVITY * weight_below,
        rtol=1e-10,
        atol=1e-12 * force_scale,
    )


def test_supported_drop_keeps_constraints_and_tangency() -> None:
    """Link lengths and velocity tangency hold to the panel limit over a swing."""
    topology = _uniform_topology(8, fixed=(0,))
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    start = _hanging_state(topology)
    state = ChainState(
        positions_m=start.positions_m,
        velocities_m_s=np.zeros_like(start.positions_m),
    )

    for _ in range(400):
        state = solver.step(state, 2e-4).state
        assert (
            _relative_link_drift(state.positions_m, topology) <= LINK_LENGTH_DRIFT_LIMIT
        )
        assert _max_tangency_error(state, topology) <= TANGENCY_LIMIT


def test_unsupported_fold_transfer_is_governed_by_resolved_link_dynamics() -> None:
    """An L-bent unsupported chain with relative motion exercises fold dynamics."""
    topology = _uniform_topology(10)
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    link = float(topology.link_lengths_m[0])
    # L-bent chain: link 0 is vertical (length d), links 1..9 are horizontal (length d).
    folded = np.zeros((topology.node_count, 2), dtype=np.float64)
    folded[1:, 1] = link
    folded[1:, 0] = np.arange(topology.link_count, dtype=np.float64) * link
    assert _relative_link_drift(folded, topology) <= LINK_LENGTH_DRIFT_LIMIT

    # Tangency-consistent non-zero relative velocity (J v = 0 at t = 0):
    # link 0 is vertical -> v_0y == v_1y (0), while v_0x != v_1x swings link 0;
    # links 1..9 are horizontal -> v_1x == ... == v_10x (0), while v_y varies.
    initial_velocities = np.zeros_like(folded)
    initial_velocities[0, 0] = 1.5
    initial_velocities[1:, 1] = 1.5 * np.linspace(0.0, 1.0, topology.link_count)
    initial_state = ChainState(positions_m=folded, velocities_m_s=initial_velocities)
    assert _max_tangency_error(initial_state, topology) <= TANGENCY_LIMIT
    initial_relative = folded[1:] - folded[0]

    def run_fold(dt_s: float, steps: int) -> tuple[float, float, float, float]:
        state = initial_state
        start_energy = solver.total_energy_j(state)
        max_drift = 0.0
        max_tangency = 0.0
        for _ in range(steps):
            state = solver.step(state, dt_s).state
            max_drift = max(
                max_drift, _relative_link_drift(state.positions_m, topology)
            )
            max_tangency = max(max_tangency, _max_tangency_error(state, topology))
        scale = solver.mass_kg * solver.characteristic_speed_m_s**2
        energy_loss = abs(solver.total_energy_j(state) - start_energy) / scale
        rel_delta = (state.positions_m[1:] - state.positions_m[0]) - initial_relative
        relative_motion = float(np.max(np.linalg.norm(rel_delta, axis=1)))
        return energy_loss, relative_motion, max_drift, max_tangency

    coarse_loss, coarse_motion, coarse_drift, coarse_tangency = run_fold(2e-4, 300)
    fine_loss, fine_motion, fine_drift, fine_tangency = run_fold(1e-4, 600)

    assert coarse_motion > 0.5 * link
    assert fine_motion > 0.5 * link
    assert coarse_drift <= LINK_LENGTH_DRIFT_LIMIT
    assert fine_drift <= LINK_LENGTH_DRIFT_LIMIT
    assert coarse_tangency <= TANGENCY_LIMIT
    assert fine_tangency <= TANGENCY_LIMIT
    assert coarse_loss < 1e-6
    assert fine_loss < 1e-6
    assert fine_loss < 0.3 * coarse_loss


def test_support_impulse_recovered_from_multipliers_matches_momentum_balance() -> None:
    """Support reaction from constraint multipliers equals (delta P - M g dt)."""
    topology = _uniform_topology(6, fixed=(0,))
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    state = _hanging_state(topology)
    state = ChainState(state.positions_m, np.zeros_like(state.positions_m))
    dt = 1e-4

    step = solver.step(state, dt)

    gravity_impulse = solver.mass_kg * np.array([0.0, -GRAVITY]) * dt
    from_momentum = topology.node_masses_kg @ step.state.velocities_m_s
    from_momentum = from_momentum - (topology.node_masses_kg @ state.velocities_m_s)
    expected = from_momentum - gravity_impulse
    scale = solver.mass_kg * solver.characteristic_speed_m_s * dt
    assert np.allclose(
        step.support_impulse_ns.sum(axis=0), expected, rtol=0.0, atol=1e-8 * scale
    )
    assert np.linalg.norm(step.support_impulse_ns) > 0.0


def test_support_impulse_is_applied_only_at_fixed_nodes() -> None:
    """The reaction impulse must live on the supported nodes, nowhere else."""
    topology = _uniform_topology(6, fixed=(0, 3))
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    link = float(topology.link_lengths_m[0])
    # U-loop between fixed anchors 0=(0,0) and 3=(d,0), plus tail 4..6 hanging from 3.
    positions = np.array(
        [
            [0.0, 0.0],
            [0.0, -link],
            [link, -link],
            [link, 0.0],
            [link, -link],
            [link, -2.0 * link],
            [link, -3.0 * link],
        ],
        dtype=np.float64,
    )
    assert _relative_link_drift(positions, topology) <= LINK_LENGTH_DRIFT_LIMIT
    state = ChainState(positions_m=positions, velocities_m_s=np.zeros_like(positions))

    step = solver.step(state, 1e-4)

    assert step.support_impulse_ns.shape == state.positions_m.shape
    moving = np.ones(len(topology.node_masses_kg), dtype=bool)
    moving[list(topology.fixed_node_indices)] = False
    assert np.allclose(step.support_impulse_ns[moving], 0.0, atol=0.0)
    assert np.linalg.norm(step.support_impulse_ns[0]) > 0.0
    assert np.linalg.norm(step.support_impulse_ns[3]) > 0.0


def test_singular_taut_collinear_span_raises_constraint_solver_error() -> None:
    """A taut collinear span between two fixed anchors has a singular Jacobian."""
    topology = _uniform_topology(6, fixed=(0, 3))
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    state = _hanging_state(topology)
    with pytest.raises(ConstraintSolverError, match="singular"):
        solver.step(state, 1e-4)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"link_lengths_m": np.array([0.5, -0.5]), "node_masses_kg": np.ones(3)},
            "link_lengths_m",
        ),
        (
            {
                "link_lengths_m": np.array([0.5, 0.5]),
                "node_masses_kg": np.array([1.0, 0.0, 1.0]),
            },
            "node_masses_kg",
        ),
        (
            {
                "link_lengths_m": np.array([0.5, 0.5]),
                "node_masses_kg": np.ones(3),
                "fixed_node_indices": (3,),
            },
            "fixed_node_indices",
        ),
        (
            {
                "link_lengths_m": np.array([0.5, 0.5]),
                "node_masses_kg": np.ones(3),
                "fixed_node_indices": (1, 1),
            },
            "fixed_node_indices",
        ),
    ],
)
def test_topology_rejects_invalid_geometry(
    kwargs: dict[str, object], message: str
) -> None:
    """Invalid geometry is refused at the boundary instead of silently propagating."""
    with pytest.raises(ValueError, match=message):
        ChainTopology(**kwargs)


def test_solver_rejects_non_positive_timestep() -> None:
    """The integrator refuses a zero or negative step."""
    solver = RattleSolver(_uniform_topology(3), gravity_m_s2=GRAVITY)
    state = _straight_along_x(_uniform_topology(3))
    with pytest.raises(ValueError, match="dt_s"):
        solver.step(state, 0.0)


def test_solver_rejects_mismatched_state_shape() -> None:
    """A state whose position/velocity shapes disagree is refused."""
    topology = _uniform_topology(3)
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    state = ChainState(
        positions_m=np.zeros((4, 2)),
        velocities_m_s=np.zeros((5, 2)),
    )
    with pytest.raises(ValueError):
        solver.step(state, 1e-4)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_solver_rejects_nonfinite_state_entries(bad_value: float) -> None:
    """Non-finite positions or velocities are rejected at step entry."""
    topology = _uniform_topology(2)
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    base = _straight_along_x(topology)
    bad_pos = base.positions_m.copy()
    bad_pos[1, 0] = bad_value
    with pytest.raises(ValueError, match="finite"):
        solver.step(ChainState(bad_pos, base.velocities_m_s), 1e-4)
    bad_vel = base.velocities_m_s.copy()
    bad_vel[1, 1] = bad_value
    with pytest.raises(ValueError, match="finite"):
        solver.step(ChainState(base.positions_m, bad_vel), 1e-4)


def test_swinging_chain_is_time_reversible_and_conserves_energy() -> None:
    """Symplectic RATTLE reverses to initial state and keeps energy residual < 1e-6."""
    topology = _uniform_topology(4, fixed=(0,))
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    start = _straight_along_x(topology)
    dt = 2e-4
    steps = 150

    state = start
    energy_start = solver.total_energy_j(start)
    for _ in range(steps):
        state = solver.step(state, dt).state

    scale = solver.mass_kg * solver.characteristic_speed_m_s**2
    energy_residual = abs(solver.total_energy_j(state) - energy_start) / scale
    assert energy_residual < 1e-6

    reversed_state = ChainState(
        positions_m=state.positions_m.copy(),
        velocities_m_s=-state.velocities_m_s.copy(),
    )
    for _ in range(steps):
        reversed_state = solver.step(reversed_state, dt).state

    assert np.allclose(
        reversed_state.positions_m,
        start.positions_m,
        rtol=1e-9,
        atol=1e-9 * topology.total_length_m,
    )
    assert np.allclose(
        reversed_state.velocities_m_s,
        0.0,
        rtol=0.0,
        atol=1e-9 * solver.characteristic_speed_m_s,
    )


@pytest.mark.parametrize(
    "bad_gravity",
    [True, False, float("nan"), float("inf"), float("-inf"), -1.0, "9.8"],
)
def test_solver_rejects_invalid_gravity(bad_gravity: object) -> None:
    """Gravity must be a finite non-negative real number, never bool/NaN/inf/str."""
    topology = _uniform_topology(2)
    with pytest.raises((TypeError, ValueError)):
        RattleSolver(topology, gravity_m_s2=bad_gravity)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_dt",
    [True, False, float("nan"), float("inf"), float("-inf"), -1e-4, 0.0, "1e-4"],
)
def test_solver_rejects_invalid_timestep_edge_cases(bad_dt: object) -> None:
    """Timestep rejects bool, NaN, inf, non-positive, and wrong-type inputs."""
    topology = _uniform_topology(2)
    solver = RattleSolver(topology, gravity_m_s2=GRAVITY)
    state = _straight_along_x(topology)
    with pytest.raises((TypeError, ValueError)):
        solver.step(state, bad_dt)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"link_lengths_m": [True, 0.5], "node_masses_kg": [1.0, 1.0, 1.0]},
        {"link_lengths_m": [0.5, 0.5], "node_masses_kg": [1.0, True, 1.0]},
        {"link_lengths_m": [float("nan"), 0.5], "node_masses_kg": [1.0, 1.0, 1.0]},
        {"link_lengths_m": [0.5, 0.5], "node_masses_kg": [1.0, float("inf"), 1.0]},
        {
            "link_lengths_m": [0.5, 0.5],
            "node_masses_kg": [1.0, 1.0, 1.0],
            "fixed_node_indices": (True,),
        },
        {
            "link_lengths_m": [0.5, 0.5],
            "node_masses_kg": [1.0, 1.0, 1.0],
            "fixed_node_indices": (0, 1),
        },
    ],
)
def test_topology_rejects_bool_nonfinite_and_adjacent_fixed_inputs(
    kwargs: dict[str, object],
) -> None:
    """Boundary validation rejects bools, NaN/inf, and adjacent fixed nodes."""
    with pytest.raises((TypeError, ValueError)):
        ChainTopology(**kwargs)  # type: ignore[arg-type]

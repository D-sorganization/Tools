"""Tools #6210: unconstrained polynomial triple runs are one native call.

Anything the Rust kernel does not model (joint limits, torque saturation,
Coulomb friction) stays on the Python solver.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import numpy as np
import pytest

from double_pendulum_golf import native_backend, simulation_triple
from double_pendulum_golf.physics import JointLimitsNDOF
from double_pendulum_golf.physics_triple import TriplePendulumParams
from double_pendulum_golf.torque_utils import make_polynomial_torque

COEFFS = [[2.0, -1.0], [1.0, 0.5, -0.4], [0.5]]
STATE0 = np.array([0.3, -0.2, 0.1, 0.0, 0.5, -0.3])
T_END, DT = 0.6, 0.005
# Parity bounds on the Python output grid: the Rust kernel is RK45
# (rtol 1e-6, atol 1e-9, h_max 0.01) and the reference is DOP853
# (rtol 1e-9, atol 1e-12); cubic resampling adds O(h_max^4) error.
# Measured on this case: 5.2e-8 rad and 8.5e-7 rad/s (~20x headroom).
ANGLE_TOL = 1e-6  # rad
RATE_TOL = 1e-5  # rad/s

native_only = pytest.mark.skipif(
    not native_backend.golfer_native_available(),
    reason="pendulum_core Rust extension not installed (maturin develop)",
)


def _params(**overrides: float) -> TriplePendulumParams:
    base = {"m1": 2.0, "m2": 1.5, "m3": 0.4, "L1": 0.4, "L2": 0.6, "L3": 1.0}
    return TriplePendulumParams(**{**base, "b1": 0.05, "b2": 0.02, **overrides})


def _run(params: TriplePendulumParams, **kwargs: Any) -> Any:
    kwargs.setdefault("poly_coeffs", COEFFS)
    torque = make_polynomial_torque(*COEFFS)
    return simulation_triple.run_simulation(params, STATE0, T_END, torque, dt=DT, **kwargs)


class _FakeNative:
    """Stand-in for ``native_backend.simulate_triple`` on a dense grid."""

    def __init__(self, reach: float = T_END, value: float = 0.0) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.reach, self.value = reach, value

    def __call__(self, *args: Any) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append(args)
        t = np.linspace(0.0, self.reach, 400)
        return t, np.full((t.size, 6), self.value) + t[:, None]


@pytest.fixture
def fake_native(monkeypatch: pytest.MonkeyPatch) -> _FakeNative:
    fake = _FakeNative()
    monkeypatch.setattr(simulation_triple, "triple_native_enabled", lambda: True)
    monkeypatch.setattr(simulation_triple, "simulate_triple", fake)
    return fake


def test_polynomial_run_is_one_native_call(
    fake_native: _FakeNative, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_python_solver(*_: Any, **__: Any) -> None:
        raise AssertionError("Python solve_ivp path must not run")

    monkeypatch.setattr(simulation_triple, "integrate_ode", _no_python_solver)

    result = _run(_params())

    assert len(fake_native.calls) == 1
    _, q0, qdot0, coeffs, n_per_joint, t_span, _ = fake_native.calls[0]
    assert (q0, qdot0, t_span) == (list(STATE0[:3]), list(STATE0[3:]), (0.0, T_END))
    assert n_per_joint == 3
    assert coeffs == [2.0, -1.0, 0.0, 1.0, 0.5, -0.4, 0.5, 0.0, 0.0]
    assert result.t[0] == 0.0 and result.t[-1] == pytest.approx(T_END)
    np.testing.assert_allclose(np.diff(result.t[:-1]), DT)
    np.testing.assert_allclose(result.states[:, 0], result.t, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limits": JointLimitsNDOF(np.full(3, -3.0), np.full(3, 3.0))},
        {"torque_limits": np.array([1.0, 1.0, 1.0])},
        {"clamp": np.array([1.0, 1.0, 1.0])},
        {"params": _params(mu2=0.1)},
        {"poly_coeffs": None},
    ],
    ids=["limits", "torque_limits", "clamp", "coulomb", "no_coeffs"],
)
def test_unsupported_runs_stay_on_python(
    fake_native: _FakeNative, kwargs: dict[str, Any]
) -> None:
    _run(kwargs.pop("params", _params()), **kwargs)

    assert fake_native.calls == []


@pytest.mark.parametrize("fake", [_FakeNative(reach=T_END / 2), _FakeNative(value=np.nan)])
def test_failed_native_postcondition_falls_back(
    fake: _FakeNative, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(simulation_triple, "triple_native_enabled", lambda: True)
    monkeypatch.setattr(simulation_triple, "simulate_triple", fake)

    result = _run(_params())

    assert len(fake.calls) == 1
    assert np.all(np.isfinite(result.states))
    assert not np.allclose(result.states[:, 0], result.t)


def test_poly_coeffs_must_match_torque_func(fake_native: _FakeNative) -> None:
    with pytest.raises(ValueError, match="disagree with torque_func"):
        _run(_params(), poly_coeffs=[[9.0], [0.0], [0.0]])
    with pytest.raises(ValueError, match="three joints"):
        _run(_params(), poly_coeffs=COEFFS[:2])
    assert fake_native.calls == []


@native_only
def test_native_matches_python_reference_on_output_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = _run(_params())
    monkeypatch.setattr(simulation_triple, "triple_native_enabled", lambda: False)
    reference = _run(_params(), rtol=1e-9, atol=1e-12)

    np.testing.assert_array_equal(native.t, reference.t)
    np.testing.assert_allclose(native.states[:, :3], reference.states[:, :3], atol=ANGLE_TOL)
    np.testing.assert_allclose(native.states[:, 3:], reference.states[:, 3:], atol=RATE_TOL)


@native_only
@pytest.mark.benchmark
@pytest.mark.skipif(
    bool(os.environ.get("PYTEST_XDIST_WORKER")) or (os.cpu_count() or 1) < 2,
    reason="wall-clock overlap needs two idle cores; run serially (-n0)",
)
def test_native_solve_releases_the_gil() -> None:
    """Two concurrent solves must overlap instead of serialising on the GIL."""
    params = native_backend._to_rust_triple_params(_params())
    flat = [2.0, -1.0, 0.0, 1.0, 0.5, -0.4, 0.5, 0.0, 0.0]

    def solve() -> None:
        native_backend._pendulum_core.py_simulate_triple(
            params, [0.3, -0.2, 0.1], [0.0, 0.5, -0.3], flat, 3, (0.0, 40.0), 10_000_000
        )

    def wall(n_threads: int) -> float:
        threads = [threading.Thread(target=solve) for _ in range(n_threads)]
        start = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return time.perf_counter() - start

    solve()  # warm-up
    one = min(wall(1) for _ in range(3))
    two = min(wall(2) for _ in range(3))

    # Serialised solves take ~2x; overlapping ones stay near 1x.
    assert two < 1.6 * one, f"1 solve {one:.3f}s, 2 concurrent {two:.3f}s"

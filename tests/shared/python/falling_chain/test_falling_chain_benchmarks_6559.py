"""Panel-spec benchmarks and convergence gate for the RATTLE falling chain (#6559).

Acceptance thresholds come from expert-panel record ``th_2db7a57432f0``:

* relative link-length drift and scaled velocity-tangency error ``<= 1e-10``;
* normalised energy, linear-momentum and angular-momentum residuals ``< 1e-6``;
* whip amplification ``> 1.0`` at every tested resolution;
* timestep halving / mesh doubling change each measured quantity by ``<= 1%``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shared.python.falling_chain import (
    FIXTURE_RELATIVE_PATH,
    benchmark_fixture_parameters,
    load_benchmark_fixture,
    run_free_fall_benchmark,
    run_supported_u_drop_benchmark,
    run_tapered_whip_benchmark,
)

pytestmark = pytest.mark.unit

RESIDUAL_LIMIT = 1e-6
TANGENCY_LIMIT = 1e-10
WORK_MATCH_LIMIT = 1e-6
REFINEMENT_LIMIT = 0.01


def _relative_change(new: float, old: float) -> float:
    return abs(new - old) / abs(old)


def test_free_fall_benchmark_is_rigid_and_tension_free() -> None:
    """Benchmark 1: shape preserved, every node at g, all link tensions zero."""
    report = run_free_fall_benchmark(timestep_s=2e-4, links=8)

    assert report.shape_drift_m <= 1e-12 * report.length_m
    assert report.max_tension_n <= 1e-10 * report.total_mass_kg * report.gravity_m_s2
    assert report.energy_residual < RESIDUAL_LIMIT
    assert report.linear_momentum_residual < RESIDUAL_LIMIT
    assert report.angular_momentum_residual < RESIDUAL_LIMIT
    assert report.node_acceleration_spread_m_s2 <= 1e-10 * report.gravity_m_s2


def test_supported_u_drop_is_lossless_and_momentum_consistent() -> None:
    """Benchmark 2: constraints hold and support impulse balances momentum."""
    report = run_supported_u_drop_benchmark(timestep_s=4e-4, chords=8, leg_segments=3)

    assert report.max_relative_link_drift <= TANGENCY_LIMIT
    assert report.support_impulse_consistency_residual < RESIDUAL_LIMIT
    assert report.angular_momentum_residual < RESIDUAL_LIMIT
    assert report.energy_residual < RESIDUAL_LIMIT
    assert report.support_impulse_norm_ns > 0.0
    assert np.isfinite(report.support_impulse_ns).all()


def test_supported_u_drop_energy_residual_meets_panel_budget() -> None:
    """Benchmark 2 panel gate: normalized energy residual below 1e-6."""
    report = run_supported_u_drop_benchmark(timestep_s=1e-4, chords=8, leg_segments=3)

    assert report.energy_residual < RESIDUAL_LIMIT
    assert report.angular_momentum_residual < RESIDUAL_LIMIT


def test_supported_u_drop_energy_error_is_second_order_in_timestep() -> None:
    """True symplectic RATTLE energy error shrinks quadratically with dt."""
    coarse = run_supported_u_drop_benchmark(timestep_s=2e-4, chords=8, leg_segments=3)
    fine = run_supported_u_drop_benchmark(timestep_s=1e-4, chords=8, leg_segments=3)

    assert fine.energy_residual < coarse.energy_residual
    assert fine.energy_residual <= 0.3 * coarse.energy_residual


def test_supported_u_drop_support_impulse_converges_under_refinement() -> None:
    """Benchmark 2 gate: timestep halving and mesh doubling move the impulse <= 1%."""
    base = run_supported_u_drop_benchmark(timestep_s=1e-4, chords=8, leg_segments=3)
    finer_time = run_supported_u_drop_benchmark(
        timestep_s=5e-5, chords=8, leg_segments=3
    )
    finer_mesh = run_supported_u_drop_benchmark(
        timestep_s=1e-4, chords=16, leg_segments=6
    )

    assert (
        _relative_change(
            finer_time.support_impulse_norm_ns, base.support_impulse_norm_ns
        )
        <= REFINEMENT_LIMIT
    )
    assert (
        _relative_change(
            finer_mesh.support_impulse_norm_ns, base.support_impulse_norm_ns
        )
        <= REFINEMENT_LIMIT
    )


def test_supported_u_drop_impulse_converges_under_independent_refinement() -> None:
    """Benchmark 2 gate: refining legs or chords alone moves impulse <= 1%.

    Equal-per-node masses hide behind simultaneous refinement because the
    (wrong) mass ratio of unequal links is preserved; independent refinement
    of leg segments (chords fixed) and of chords (legs fixed) must each
    converge for a uniform chain lumped by adjacent link length.
    """
    base = run_supported_u_drop_benchmark(timestep_s=1e-4, chords=8, leg_segments=3)
    finer_legs = run_supported_u_drop_benchmark(
        timestep_s=1e-4, chords=8, leg_segments=12
    )
    finer_chords = run_supported_u_drop_benchmark(
        timestep_s=1e-4, chords=16, leg_segments=3
    )

    assert (
        _relative_change(
            finer_legs.support_impulse_norm_ns, base.support_impulse_norm_ns
        )
        <= REFINEMENT_LIMIT
    )
    assert (
        _relative_change(
            finer_chords.support_impulse_norm_ns, base.support_impulse_norm_ns
        )
        <= REFINEMENT_LIMIT
    )


def test_tapered_whip_matches_launch_work_and_amplifies() -> None:
    """Benchmark 3: matched launch work, residuals < 1e-6, and amplification."""
    report = run_tapered_whip_benchmark(timestep_s=2e-4, links=24)

    assert report.work_relative_mismatch <= WORK_MATCH_LIMIT
    assert report.max_initial_tangency_error <= TANGENCY_LIMIT
    assert report.energy_residual < RESIDUAL_LIMIT
    assert report.linear_momentum_residual < RESIDUAL_LIMIT
    assert report.angular_momentum_residual < RESIDUAL_LIMIT
    assert report.amplification_ratio > 1.0


@pytest.mark.parametrize(("timestep_s", "links"), [(2e-4, 20), (2e-4, 24), (2e-4, 32)])
def test_tapered_whip_amplifies_at_every_tested_resolution(
    timestep_s: float, links: int
) -> None:
    """Benchmark 3 gate: amplification is a resolved effect, not an artifact."""
    report = run_tapered_whip_benchmark(timestep_s=timestep_s, links=links)

    assert report.work_relative_mismatch <= WORK_MATCH_LIMIT
    assert report.energy_residual < RESIDUAL_LIMIT
    assert report.amplification_ratio > 1.0


def test_tapered_whip_ratio_converges_under_refinement() -> None:
    """Benchmark 3 gate: ratio moves <= 1% under timestep halving and mesh doubling."""
    base = run_tapered_whip_benchmark(timestep_s=2e-4, links=20)
    finer_time = run_tapered_whip_benchmark(timestep_s=1e-4, links=20)
    finer_mesh = run_tapered_whip_benchmark(timestep_s=2e-4, links=40)

    assert (
        _relative_change(finer_time.amplification_ratio, base.amplification_ratio)
        <= REFINEMENT_LIMIT
    )
    assert (
        _relative_change(finer_mesh.amplification_ratio, base.amplification_ratio)
        <= REFINEMENT_LIMIT
    )


def test_shared_fixture_records_parameters_and_matches_python_goldens() -> None:
    """The fixture is the single source of truth shared with the browser JS mirror."""
    fixture = load_benchmark_fixture()
    parameters = benchmark_fixture_parameters()

    assert fixture["schema"] == "falling_chain_rattle_parity_v1"
    assert fixture["parameters"] == parameters
    assert Path(FIXTURE_RELATIVE_PATH).name == fixture["source_fixture"]

    goldens = fixture["goldens"]
    drop = run_supported_u_drop_benchmark(**parameters["supported_drop"])
    whip_inputs = parameters["whip"].copy()
    del whip_inputs["velocity_norm"]  # Describes the profile, not a solver argument.
    whip = run_tapered_whip_benchmark(**whip_inputs)

    assert drop.energy_residual == pytest.approx(
        goldens["supported_drop_peak_energy_residual"], rel=1e-9, abs=0.0
    )
    assert whip.energy_residual == pytest.approx(
        goldens["whip_peak_energy_residual"], rel=1e-9, abs=0.0
    )
    assert drop.duration_s == goldens["supported_drop_duration_s"]
    np.testing.assert_allclose(
        drop.support_impulse_ns, goldens["support_impulse_ns"], rtol=1e-9, atol=1e-11
    )
    assert drop.support_impulse_norm_ns == pytest.approx(
        goldens["support_impulse_norm_ns"], rel=1e-9
    )
    assert whip.launch_work_j == pytest.approx(goldens["launch_work_j"], rel=1e-9)
    assert whip.amplification_ratio == pytest.approx(
        goldens["whip_amplification_ratio"], rel=1e-9
    )
    assert whip.uniform_peak_tip_speed_m_s == pytest.approx(
        goldens["uniform_peak_tip_speed_m_s"], rel=1e-9
    )
    assert whip.tapered_peak_tip_speed_m_s == pytest.approx(
        goldens["tapered_peak_tip_speed_m_s"], rel=1e-9
    )


def test_shared_fixture_is_valid_json_with_normalisation_record() -> None:
    """The recorded velocity-tangency normalisation is machine readable."""
    fixture_path = Path(FIXTURE_RELATIVE_PATH)
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))

    normalisation = payload["parameters"]["whip"]["velocity_norm"]
    assert normalisation["profile"] == "(1 - 4*s/L)_+^2"
    assert normalisation["tangency"] == "J v = 0 at t = 0"
    assert payload["goldens"]["amplification_exceeds_unity"] is True


def test_benchmarks_reject_bool_nan_inf_and_wrong_types() -> None:
    """Benchmark entry points validate bools, NaN/inf, and out-of-range inputs."""
    with pytest.raises((TypeError, ValueError)):
        run_free_fall_benchmark(timestep_s=True)
    with pytest.raises((TypeError, ValueError)):
        run_free_fall_benchmark(links=True)
    with pytest.raises((TypeError, ValueError)):
        run_supported_u_drop_benchmark(timestep_s=float("nan"))
    with pytest.raises((TypeError, ValueError)):
        run_supported_u_drop_benchmark(chords=True)
    with pytest.raises((TypeError, ValueError)):
        run_tapered_whip_benchmark(taper_ratio=float("inf"))
    with pytest.raises((TypeError, ValueError)):
        run_tapered_whip_benchmark(launch_work_j=True)


def _installed_layout_root(tmp_path: Path) -> Path:
    """Lay the shipped ``shared.python.falling_chain`` package out as a wheel does.

    A wheel installs ``shared/python/falling_chain`` under ``site-packages`` and
    ships no ``src`` tree, so the parent packages are stubs and only the
    falling-chain package is copied.
    """
    source = Path(__file__).resolve().parents[4] / "src" / "shared" / "python"
    site_packages = tmp_path / "site-packages"
    parents = site_packages / "shared" / "python"
    parents.mkdir(parents=True)
    (site_packages / "shared" / "__init__.py").write_text("", encoding="utf-8")
    (parents / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(source / "falling_chain", parents / "falling_chain")
    return site_packages


def test_installed_layout_imports_and_runs_without_the_repository_src_tree(
    tmp_path: Path,
) -> None:
    """The shipped wheel imports and runs with no repository tree on sys.path.

    Regression for the packaging blocker: ``benchmarks`` used to import the
    kernel as ``src.falling_chain.rattle_chain_model``, which only resolves
    with the repository root on the path, so the installed wheel raised
    ``ModuleNotFoundError: No module named 'src'``.
    """
    site_packages = _installed_layout_root(tmp_path)
    probe = (
        "import os; "
        "import shared.python.falling_chain as falling_chain; "
        "import shared.python.falling_chain.rattle_chain_model as kernel; "
        "site = os.environ['PROBE_SITE'].replace('\\\\', '/').lower(); "
        "paths = [falling_chain.__file__.replace('\\\\', '/').lower(), "
        "kernel.__file__.replace('\\\\', '/').lower()]; "
        "assert all(p.startswith(site) for p in paths), paths; "
        "assert kernel.ChainMesh is falling_chain.ChainMesh; "
        "fall = falling_chain.run_free_fall_benchmark(timestep_s=1e-3, links=4); "
        "assert fall.shape_drift_m <= 1e-12 * fall.length_m; "
        "drop = falling_chain.run_supported_u_drop_benchmark("
        "timestep_s=2e-4, chords=8, leg_segments=3); "
        "assert drop.support_impulse_norm_ns > 0.0; "
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(site_packages)
    env["PROBE_SITE"] = str(site_packages)
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_gravity_benchmarks_stop_at_the_requested_horizon() -> None:
    """Neither benchmark can include the next full step in its report."""
    assert run_free_fall_benchmark(duration_s=0.00005).duration_s == 0.00005
    drop = run_supported_u_drop_benchmark()
    assert drop.duration_s == 0.5 * np.sqrt(1.0 / drop.gravity_m_s2)


def test_whip_peak_excludes_samples_after_the_window() -> None:
    """Reference from 42 steps of 3/256 s and a separate restart for 2/256 s."""
    whip = run_tapered_whip_benchmark(3 / 256, links=2, launch_work_j=0.5)
    assert whip.window_s == 0.5
    assert whip.uniform_peak_tip_speed_m_s == pytest.approx(
        0.6221518018007826, rel=1e-10
    )
    assert whip.tapered_peak_tip_speed_m_s == pytest.approx(
        0.6846466461003633, rel=1e-10
    )

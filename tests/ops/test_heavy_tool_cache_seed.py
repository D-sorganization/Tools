"""The heavy lane resolves Python from a seeded, job-local tool cache (#6482).

The fleet's job-started hook links ``$RUNNER_TEMP/_tool_cache/Python`` to the
runner's persistent cache. Heavy pointed setup-python at that path, so its
``pip install`` wrote into the shared interpreter (run 51137360624 reports every
requirement under ``_work/_tool``). The lane now seeds a tree of its own, which
the hook never creates, and hands that tree to setup-python.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

from tests.ops.test_seed_python_toolcache import (
    FAKE_PYTHON,
    HEAVY_WORKFLOW,
    REPO_ROOT,
    _write_fake_python,
    nix_only,
)

SEED_SCRIPT = ".github/scripts/seed-python-toolcache.sh"
RUNNER_TEMP_EXPRESSION = "${{ runner.temp }}"
HOOK_LINKED_CACHE = f"{RUNNER_TEMP_EXPRESSION}/_tool_cache"
ENTRY = Path("Python") / "3.11.18" / "x64"
FAKE_PYTHON_311 = FAKE_PYTHON.replace("3.12.11", "3.11.18")


def _heavy_job() -> dict[str, Any]:
    workflow = yaml.safe_load(HEAVY_WORKFLOW.read_text(encoding="utf-8"))
    job: dict[str, Any] = workflow["jobs"]["run-heavy-tests"]
    return job


def _seed_index(steps: list[dict[str, Any]]) -> int:
    (index,) = [i for i, step in enumerate(steps) if SEED_SCRIPT in step.get("run", "")]
    return index


def _setup_index(steps: list[dict[str, Any]]) -> int:
    (index,) = [
        i
        for i, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    ]
    return index


def test_heavy_seeds_before_setup_python_and_cannot_skip_a_failure() -> None:
    steps = _heavy_job()["steps"]
    seed = steps[_seed_index(steps)]

    assert _seed_index(steps) < _setup_index(steps)
    assert "if" not in seed
    assert "continue-on-error" not in seed
    commands = seed["run"].replace("\\\n", " ").strip().splitlines()
    assert len(commands) == 1, "nothing may run after the seed and mask its status"
    assert commands[0].startswith(f"bash {SEED_SCRIPT} ")
    assert not any(token in commands[0] for token in ("||", "&&", ";", "|"))


def test_heavy_binds_one_pin_and_the_runner_architecture() -> None:
    job = _heavy_job()
    steps = job["steps"]

    assert job["env"]["PYTHON_VERSION"] == "3.11"
    setup = steps[_setup_index(steps)]
    assert setup["with"]["python-version"] == "${{ env.PYTHON_VERSION }}"
    assert '"$PYTHON_VERSION" "$RUNNER_ARCH"' in steps[_seed_index(steps)]["run"]


def test_heavy_reads_the_seeded_tree_and_not_the_hook_linked_one() -> None:
    steps = _heavy_job()["steps"]
    seeded = steps[_seed_index(steps)]["env"]["SEEDED_TOOL_CACHE"]

    assert steps[_setup_index(steps)]["env"]["AGENT_TOOLSDIRECTORY"] == seeded
    assert seeded.startswith(f"{RUNNER_TEMP_EXPRESSION}/")
    assert seeded != HOOK_LINKED_CACHE, (
        "the job-started hook links that path to the shared cache, which the "
        "seed refuses to write to (exit 8)"
    )


@nix_only
def test_heavy_seed_step_isolates_the_job_when_the_hook_linked_the_cache(
    tmp_path: Path,
) -> None:
    """Run the workflow's own step on the directory layout the hook leaves."""
    shared = tmp_path / "_tool"
    runner_temp = tmp_path / "_temp"
    _write_fake_python(shared / ENTRY, body=FAKE_PYTHON_311)
    linked = runner_temp / "_tool_cache" / "Python"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(shared / "Python", target_is_directory=True)

    job = _heavy_job()
    step = job["steps"][_seed_index(job["steps"])]
    seeded = Path(
        step["env"]["SEEDED_TOOL_CACHE"].replace(
            RUNNER_TEMP_EXPRESSION, str(runner_temp)
        )
    )
    env = {
        **os.environ,
        "PYTHON_VERSION": job["env"]["PYTHON_VERSION"],
        "RUNNER_ARCH": "X64",
        "RUNNER_TOOL_CACHE": str(shared),
        "SEEDED_TOOL_CACHE": str(seeded),
    }
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    python = seeded / ENTRY / "bin" / "python"
    assert (seeded / ENTRY.parent / "x64.complete").is_file()
    assert python.resolve().is_relative_to(seeded.resolve())
    assert not python.samefile(shared / ENTRY / "bin" / "python")

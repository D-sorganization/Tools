"""Contract and behaviour tests for the job-local Python tool-cache seed (#6476).

The container step in ``collate-changes.yml`` redirects ``RUNNER_TOOL_CACHE`` to
a job-local copy of the runner cache. Two properties are load-bearing and are
pinned here:

* the copy is *content* private -- a real copy, never hard links, so a write in
  the job-local tree cannot reach the shared runner cache;
* an entry is published (and only then gets its ``<arch>.complete`` marker)
  only after the interpreter passes the same semantic check
  ``clean-python-toolcache.sh`` applies, so a truncated source cache can never
  resolve as a usable interpreter.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = REPO_ROOT / ".github" / "scripts" / "seed-python-toolcache.sh"
COLLATE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "collate-changes.yml"
STEP_NAME = "Isolate Python tool cache (prevent shared-cache races)"
HEAVY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "heavy-integration-tests.yml"
HEAVY_SEED_STEP = "Seed job-local Python tool cache"
HEAVY_SETUP_STEP = "Set up Python 3.11"
HEAVY_TOOL_CACHE = "${{ runner.temp }}/_tool_cache"

FAKE_PYTHON = """#!/usr/bin/env bash
case "$*" in
  *zlib*) echo 3.12.11 ;;
  *'pip --version'*) echo 'pip 25.0 from /fixture/pip (python 3.12)' ;;
  *) exit 1 ;;
esac
"""


def _isolate_step() -> dict[str, str]:
    workflow = yaml.safe_load(COLLATE_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["collate"]["steps"]
    return next(step for step in steps if step.get("name") == STEP_NAME)


def test_workflow_delegates_the_seed_to_the_checked_in_script() -> None:
    run = _isolate_step()["run"]

    assert ".github/scripts/seed-python-toolcache.sh" in run
    assert "cp -al" not in run, (
        "hard links are not isolation; the copy lives in the script"
    )


def test_workflow_redirect_is_inside_the_container_guard() -> None:
    run = _isolate_step()["run"]
    redirect = 'echo "RUNNER_TOOL_CACHE=$_job_tc" >> "$GITHUB_ENV"'

    assert "/.dockerenv" in run
    assert redirect in run, "one spelling of the destination, redirected once"
    assert run.index("/.dockerenv") < run.index(redirect), (
        "the redirect must only happen where the seeded tree is consumed"
    )
    assert "2>/dev/null" not in run, (
        "an unmet precondition must stay visible in the log"
    )


def _heavy_step(name: str) -> tuple[int, dict[str, object]]:
    workflow = yaml.safe_load(HEAVY_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["run-heavy-tests"]["steps"]
    for index, step in enumerate(steps):
        if step.get("name") == name:
            return index, step
    raise AssertionError(f"missing step {name!r} in heavy-integration-tests.yml")


def test_heavy_workflow_seeds_the_cache_before_setup_python() -> None:
    checkout_index, _ = _heavy_step("Checkout repository")
    seed_index, _ = _heavy_step(HEAVY_SEED_STEP)
    setup_index, _ = _heavy_step(HEAVY_SETUP_STEP)

    assert checkout_index < seed_index, "the seed step runs from the checked-out script"
    assert seed_index < setup_index, (
        "setup-python must resolve from a populated job-local tree; an "
        "unseeded AGENT_TOOLSDIRECTORY makes it report 0 cached versions "
        "and kills the merge-queue lane (Tools #6476)"
    )


def test_heavy_seed_delegates_to_the_shared_script_into_the_override_dir() -> None:
    _, seed = _heavy_step(HEAVY_SEED_STEP)
    _, setup = _heavy_step(HEAVY_SETUP_STEP)
    run = str(seed["run"])

    assert seed.get("shell") == "bash"
    assert ".github/scripts/seed-python-toolcache.sh" in run
    assert "cp -al" not in run, "hard links are not isolation"
    assert "2>/dev/null" not in run, "a failed seed must stay visible"
    assert setup["name"] == HEAVY_SETUP_STEP
    env = setup["env"]
    assert isinstance(env, dict)
    assert env["AGENT_TOOLSDIRECTORY"] == HEAVY_TOOL_CACHE, (
        "the isolation override stays in place"
    )
    assert '"${RUNNER_TEMP}/_tool_cache"' in run, (
        "one spelling of the seed destination, matching the step override"
    )


def test_script_copies_content_privately_and_never_links() -> None:
    code = [
        line
        for line in SEED.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]

    assert not any("cp -al" in line for line in code), "hard links are not isolation"
    assert any("cp -a " in line for line in code)


def _write_fake_python(arch_dir: Path, body: str = FAKE_PYTHON) -> None:
    python = arch_dir / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(body, encoding="utf-8")
    python.chmod(python.stat().st_mode | stat.S_IXUSR)


def _run_seed(src_root: Path, dst_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SEED), str(src_root), str(dst_root)],
        check=False,
        capture_output=True,
        text=True,
    )


nix_only = pytest.mark.skipif(os.name == "nt", reason="Linux tool-cache contract")


@nix_only
def test_seeds_a_validated_entry_as_a_content_private_copy(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    _write_fake_python(arch_dir)
    payload = arch_dir / "lib" / "payload.txt"
    payload.parent.mkdir()
    payload.write_text("shared", encoding="utf-8")
    src_marker = src / "Python" / "3.12.11" / "x64.complete"
    src_marker.write_text("fixture", encoding="utf-8")

    result = _run_seed(src, dst)

    assert result.returncode == 0, result.stderr
    seeded_payload = dst / "Python" / "3.12.11" / "x64" / "lib" / "payload.txt"
    assert seeded_payload.read_text(encoding="utf-8") == "shared"
    assert (dst / "Python" / "3.12.11" / "x64.complete").is_file()
    assert "seeded 1" in result.stdout

    seeded_payload.write_text("mutated in the job", encoding="utf-8")
    assert payload.read_text(encoding="utf-8") == "shared", (
        "hard links would let a job-local write reach the shared cache"
    )
    assert seeded_payload.stat().st_ino != payload.stat().st_ino


@nix_only
def test_truncated_source_entry_never_publishes_a_marker(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    truncated = src / "Python" / "3.12.11" / "x64"
    truncated.mkdir(parents=True)
    (truncated / "lib").mkdir()
    # A marker already exists in the shared cache and a stale one in the job tree.
    (src / "Python" / "3.12.11" / "x64.complete").write_text(
        "fixture", encoding="utf-8"
    )
    stale = dst / "Python" / "3.12.11"
    stale.mkdir(parents=True)
    (stale / "x64.complete").write_text("stale", encoding="utf-8")

    result = _run_seed(src, dst)

    assert result.returncode == 0, result.stderr
    assert not (dst / "Python" / "3.12.11" / "x64.complete").exists(), (
        "a marker may only exist for content that was fully seeded and verified"
    )
    assert "::warning::" in result.stdout + result.stderr
    assert "skipped 1" in result.stdout


@nix_only
def test_semantically_invalid_interpreter_is_not_published(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    _write_fake_python(
        src / "Python" / "3.12.11" / "x64",
        body=FAKE_PYTHON.replace("echo 3.12.11", "echo 3.11.9"),
    )

    result = _run_seed(src, dst)

    assert result.returncode == 0, result.stderr
    assert not list((dst / "Python").rglob("*.complete"))
    assert "3.11.9" in result.stdout + result.stderr


@nix_only
def test_source_absent_is_reported_and_skipped(tmp_path: Path) -> None:
    result = _run_seed(tmp_path / "missing", tmp_path / "job")

    assert result.returncode == 0, result.stderr
    assert "source absent" in result.stdout
    assert not (tmp_path / "job" / "Python").exists()


@nix_only
def test_one_bad_entry_does_not_block_a_good_one(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    _write_fake_python(src / "Python" / "3.12.11" / "x64")
    broken = src / "Python" / "3.11.15" / "x64"
    broken.mkdir(parents=True)

    result = _run_seed(src, dst)

    assert result.returncode == 0, result.stderr
    assert (dst / "Python" / "3.12.11" / "x64.complete").is_file()
    assert not (dst / "Python" / "3.11.15").exists()
    assert "seeded 1" in result.stdout
    assert "skipped 1" in result.stdout


@nix_only
def test_seed_is_idempotent_across_reruns(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    _write_fake_python(arch_dir)
    payload = arch_dir / "lib" / "payload.txt"
    payload.parent.mkdir()
    payload.write_text("shared", encoding="utf-8")

    first = _run_seed(src, dst)
    second = _run_seed(src, dst)

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert second.stderr == ""
    seeded_payload = dst / "Python" / "3.12.11" / "x64" / "lib" / "payload.txt"
    assert seeded_payload.read_text(encoding="utf-8") == "shared"
    assert len(list(dst.glob("Python/3.12.11/x64/lib/payload.txt"))) == 1

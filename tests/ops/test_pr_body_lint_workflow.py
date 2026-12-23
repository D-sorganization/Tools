"""Contracts for the vendored, report-only PR body lint workflow (RM #2427)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/pr-body-lint.yml"
TEXT = WORKFLOW.read_text(encoding="utf-8")
DOC: dict[Any, Any] = yaml.safe_load(TEXT)
# YAML 1.1 parses the bare ``on`` key as boolean True.
TRIGGERS: dict[str, Any] = DOC[True] if True in DOC else DOC["on"]
MODULE_CALL = "python3 -m shared_scripts.pr_closing_ref"


def _run_step() -> dict[str, Any]:
    steps = DOC["jobs"]["lint"]["steps"]
    return next(s for s in steps if MODULE_CALL in s.get("run", ""))


def _write_fake_module(root: Path, source: str) -> None:
    """Stand a minimal ``shared_scripts.pr_closing_ref`` in a base tree."""
    package = root / "shared_scripts"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "pr_closing_ref.py").write_text(source, encoding="utf-8")


def _contract_module(
    contract_line: str | None = "PR_BODY_LINT_CONTRACT=2",
    contract_exit: int = 0,
) -> str:
    """Base module whose ``--contract-version`` readback is configurable."""
    lines = ["import sys", "", 'if "--contract-version" in sys.argv:']
    if contract_line is not None:
        lines.append(f"    print({contract_line!r})")
    lines.append(f"    raise SystemExit({contract_exit})")
    lines.extend(["", 'print("PR_BODY_LINT=OK")', "raise SystemExit(0)"])
    return "\n".join(lines) + "\n"


def _write_python3_shim(workdir: Path) -> Path:
    """Return a shim dir whose ``python3`` is this interpreter (Refs #6478).

    Windows Git Bash may lack ``python3`` or hit the Microsoft Store stub;
    the workflow run block stays verbatim and the harness supplies the
    interpreter once, instead of branching per test or per OS.
    """
    shim_dir = workdir / ".python3-shim"
    shim_dir.mkdir(exist_ok=True)
    executable = sys.executable.replace("\\", "/")
    shim = shim_dir / "python3"
    shim.write_text(
        f'#!/bin/sh\nexec "{executable}" "$@"\n', encoding="utf-8", newline="\n"
    )
    if os.name == "posix":
        shim.chmod(0o755)
    return shim_dir


def _run_step_script(workdir: Path) -> subprocess.CompletedProcess[str]:
    """Execute the workflow's run block in bash against ``workdir``.

    ``workdir`` plays the trusted base checkout: the probe and the module
    calls resolve ``shared_scripts`` from it, so each test controls what the
    base ships. ``PYTHONPATH`` is dropped so the Tools checkout itself
    cannot satisfy the import.

    Preconditions: ``workdir`` is a ``Path`` to an existing directory.
    The script is invoked by relative name with ``cwd=workdir`` because
    Windows absolute paths are mangled by Git Bash/WSL argv handling.
    """
    if not isinstance(workdir, Path):
        raise TypeError(f"workdir must be Path, got {type(workdir).__name__}")
    if not workdir.is_dir():
        raise FileNotFoundError(
            f"workdir does not exist or is not a directory: {workdir}"
        )
    script = workdir / "step.sh"
    script.write_text(_run_step()["run"], encoding="utf-8", newline="\n")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["GITHUB_OUTPUT"] = str(workdir / "github_output.txt")
    env["GITHUB_STEP_SUMMARY"] = str(workdir / "github_step_summary.md")
    if not env["GITHUB_OUTPUT"] or not env["GITHUB_STEP_SUMMARY"]:
        raise RuntimeError("GITHUB_OUTPUT/GITHUB_STEP_SUMMARY not set by harness")
    shim_dir = _write_python3_shim(workdir)
    path_entries = [str(shim_dir).replace("\\", "/")]
    if env.get("PATH"):
        path_entries.append(env["PATH"])
    env["PATH"] = os.pathsep.join(path_entries)
    return subprocess.run(
        ["bash", "-e", script.name],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_no_cross_visibility_call_and_no_pull_request_target() -> None:
    """Public Tools cannot call an internal reusable workflow (zero-job failure)."""
    assert not {"workflow_call", "pull_request_target"} & set(TRIGGERS)
    jobs = DOC["jobs"].values()
    assert all("uses" not in job for job in jobs)
    uses = [s.get("uses", "") for j in jobs for s in j["steps"]]
    assert not any("Repository_Management" in item for item in uses)


def test_triggers_permissions_runner_and_fork_guard() -> None:
    types = {"opened", "edited", "synchronize", "reopened"}
    types |= {"labeled", "unlabeled", "ready_for_review"}  # waiver re-lint
    assert set(TRIGGERS["pull_request"]["types"]) == types
    assert "merge_group" in TRIGGERS
    assert DOC["permissions"] == {"contents": "read"}
    assert "${{ secrets." not in TEXT
    for name, event in (("lint", "pull_request"), ("merge-group-noop", "merge_group")):
        job = DOC["jobs"][name]
        assert job["runs-on"] == "d-sorg-fleet"
        assert "head.repo.full_name == github.repository" in job["if"]
        assert event in job["if"]


def test_checkout_is_the_trusted_base() -> None:
    steps = DOC["jobs"]["lint"]["steps"]
    checkout = next(s for s in steps if "checkout@" in s.get("uses", ""))
    ref = "${{ github.event.pull_request.base.sha }}"  # trusted base, never head
    assert checkout["with"] == {"ref": ref, "persist-credentials": False}


def test_run_step_binds_no_contributor_metadata_into_the_log() -> None:
    """The step preamble echoes every ``env:`` value into the run log.

    Run 50760064859 leaked PR title, body and author that way; the event
    payload file is the only input the step may rely on.
    """
    step = _run_step()
    assert "env" not in step
    for leaked in (
        "PR_TITLE",
        "PR_BODY_JSON",
        "PR_LABELS_JSON",
        "PR_NUMBER",
        "PR_AUTHOR",
        "toJSON",
    ):
        assert leaked not in TEXT


def test_no_masking_and_module_exit_codes_propagate() -> None:
    for job in DOC["jobs"].values():
        assert "continue-on-error" not in job
        assert all("continue-on-error" not in step for step in job["steps"])
    lines = [line.strip() for line in _run_step()["run"].splitlines()]
    call_index = lines.index(MODULE_CALL)
    assert "||" not in lines[call_index]
    # After the real call nothing swallows exit 1 (policy) or 2 (tool error).
    assert not any(line in {"exit 0", "true", ": "} for line in lines[call_index:])


def test_base_contract_skip_never_echoes_probe_stdout() -> None:
    """Probe stdout is untrusted base code output; notices are fixed text."""
    run = _run_step()["run"]
    for line in run.splitlines():
        if "echo" in line or "::notice" in line or "::error" in line:
            assert "$contract" not in line
            assert "$expected" not in line
    assert "::notice::trusted base pr-body-lint contract is" not in run
    assert "older or different than 2; report-only skip" in run


def test_base_contract_failures_are_distinct_typed_outcomes() -> None:
    """An unsupported base and a broken probe must not collapse into one skip."""
    run = _run_step()["run"]
    assert "PR_BODY_LINT=SKIP reason=base_contract_absent" in run
    assert "PR_BODY_LINT=SKIP reason=base_contract_version" in run
    assert "PR_BODY_LINT=ERROR reason=base_contract_probe" in run
    assert "PR_BODY_LINT=ERROR reason=base_contract_discovery" in run
    assert "PR_BODY_LINT=ERROR reason=base_contract_readback" in run


def test_discovery_present_and_loadable_reaches_the_module(tmp_path: Path) -> None:
    """A loadable base module runs the lint; no base-contract state is printed."""
    _write_fake_module(tmp_path, _contract_module())
    result = _run_step_script(tmp_path)
    assert result.returncode == 0, result
    assert "base_contract" not in result.stdout
    assert "PR_BODY_LINT=OK" in result.stdout


def test_discovery_genuinely_absent_is_a_typed_skip(tmp_path: Path) -> None:
    """A base that predates the module is the one case that may read absent."""
    result = _run_step_script(tmp_path)
    assert result.returncode == 0, result
    assert "PR_BODY_LINT=SKIP reason=base_contract_absent" in result.stdout


def test_discovery_probe_fault_is_never_reported_as_absent(tmp_path: Path) -> None:
    """A base module that cannot load is a probe failure, not an absent base."""
    _write_fake_module(tmp_path, 'raise RuntimeError("broken base module")\n')
    result = _run_step_script(tmp_path)
    assert result.returncode == 2, result
    assert "PR_BODY_LINT=ERROR reason=base_contract_discovery" in result.stdout
    assert "base_contract_absent" not in result.stdout


def test_older_contract_is_a_typed_skip_not_a_read_error(tmp_path: Path) -> None:
    """A readable but different contract stays a skip, not a read failure."""
    _write_fake_module(tmp_path, _contract_module("PR_BODY_LINT_CONTRACT=1"))
    result = _run_step_script(tmp_path)
    assert result.returncode == 0, result
    assert "PR_BODY_LINT=SKIP reason=base_contract_version" in result.stdout


def test_missing_contract_readback_is_its_own_state(tmp_path: Path) -> None:
    """Exit 0 with no contract line is a read failure, never an older base."""
    _write_fake_module(tmp_path, _contract_module(contract_line=None))
    result = _run_step_script(tmp_path)
    assert result.returncode == 2, result
    assert "PR_BODY_LINT=ERROR reason=base_contract_readback" in result.stdout
    assert "base_contract_absent" not in result.stdout
    assert "base_contract_version" not in result.stdout


def test_truncated_contract_readback_is_its_own_state(tmp_path: Path) -> None:
    """A truncated contract line is a read failure, not a different contract."""
    _write_fake_module(tmp_path, _contract_module("PR_BODY_LINT_CONTRACT="))
    result = _run_step_script(tmp_path)
    assert result.returncode == 2, result
    assert "PR_BODY_LINT=ERROR reason=base_contract_readback" in result.stdout
    assert "base_contract_absent" not in result.stdout
    assert "base_contract_version" not in result.stdout


def test_step_script_path_is_bash_portable(tmp_path: Path) -> None:
    """Windows Git Bash mangles an absolute ``D:\\...`` argv path (Refs #6478)."""
    _write_fake_module(tmp_path, _contract_module())
    result = _run_step_script(tmp_path)
    assert result.returncode == 0, result.stderr


def test_step_script_uses_lf_line_endings(tmp_path: Path) -> None:
    _run_step_script(tmp_path)
    raw = (tmp_path / "step.sh").read_bytes()
    assert b"\r\n" not in raw


def test_run_step_script_rejects_non_path_workdir() -> None:
    with pytest.raises(TypeError):
        _run_step_script("not-a-path")  # type: ignore[arg-type]


def test_base_contract_is_verified_not_probed() -> None:
    run = _run_step()["run"]
    assert "--contract-version" in run
    assert "PR_BODY_LINT_CONTRACT=2" in run
    # Incompatible base is a typed skip with a reason, never a silent pass.
    assert "PR_BODY_LINT=SKIP reason=base_contract" in run
    # Existence is not capability: no `[ -f ... ]` probe decides the run.
    assert "[ ! -f shared_scripts/pr_closing_ref.py ]" not in run

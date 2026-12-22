"""Contract and behaviour tests for the job-local Python tool-cache seed (#6476).

The container step in ``collate-changes.yml`` redirects ``RUNNER_TOOL_CACHE`` to
a job-local copy of the runner cache. These properties are load-bearing and are
pinned here:

* the copy is *content* private -- a real copy, never hard links, so a write in
  the job-local tree cannot reach the shared runner cache;
* the seed is *contained* -- ``cp -a`` keeps symlinks, so every entry in the
  seeded tree must resolve inside the cache root;
* an entry is published (and only then gets its ``<arch>.complete`` marker)
  only after the interpreter passes the same semantic check
  ``clean-python-toolcache.sh`` applies;
* the seed *fails closed* -- a missing or unusable source, a traversal error
  (permission denied, broken entry, unreadable directory) or a requested
  Python/architecture that was not seeded is an error, not a silent fallback
  to a fresh install;
* the requested pin is matched on version *and* architecture together -- a
  3.13 x64 entry cannot satisfy a 3.11 request and an arm64 entry cannot
  satisfy an x64 request;
* the canary proves the requested pin, the interpreter at its resolved path,
  and that the shared source is unchanged by the seed.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = REPO_ROOT / ".github" / "scripts" / "seed-python-toolcache.sh"
COLLATE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "collate-changes.yml"
STEP_NAME = "Isolate Python tool cache (prevent shared-cache races)"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
HEAVY_WORKFLOW = WORKFLOWS / "heavy-integration-tests.yml"
HEAVY_SETUP_STEP = "Set up Python 3.11"
HEAVY_TOOL_CACHE = "${{ runner.temp }}/_tool_cache"
FAKE_PYTHON = """#!/usr/bin/env bash
case "$*" in
  *sys.executable*) realpath "$0" ;;
  *ensurepip*) echo 25.0 ;;
  *zlib*) echo 3.12.11 ;;
  *'pip --version'*) echo 'pip 25.0 from /fixture/pip (python 3.12)' ;;
  *) exit 1 ;;
esac
"""

# Stands in for a coreutils binary that dies mid-operation (permission denied,
# ENOSPC, a device that disappears): the seed must treat it as fatal, never as
# an entry to be skipped.
FAILING_COMMAND = "#!/usr/bin/env bash\nexit 1\n"

# Second-filesystem probe: ``TOOLS_SEED_ALT_DEVICE_DIR`` overrides it for hosts
# where the shared-memory mount is elsewhere. B108 only knows the path shape --
# this is the POSIX shm mount, and it is never a fixture's secret store.
ALT_DEVICE_DIR_ENV = "TOOLS_SEED_ALT_DEVICE_DIR"
ALT_DEVICE_DIR_DEFAULTS = ("/dev/shm",)  # nosec: B108


def _collate_job() -> dict[str, Any]:
    workflow: dict[str, Any] = yaml.safe_load(
        COLLATE_WORKFLOW.read_text(encoding="utf-8")
    )
    job: dict[str, Any] = workflow["jobs"]["collate"]
    return job


def _isolate_step() -> dict[str, Any]:
    steps: list[dict[str, Any]] = _collate_job()["steps"]
    return next(step for step in steps if step.get("name") == STEP_NAME)


def test_workflow_delegates_the_seed_to_the_checked_in_script() -> None:
    run = _isolate_step()["run"]

    assert ".github/scripts/seed-python-toolcache.sh" in run
    assert "cp -al" not in run, (
        "hard links are not isolation; the copy lives in the script"
    )


def test_workflow_seeds_the_pin_that_setup_python_installs() -> None:
    job = _collate_job()
    setup = next(
        step
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/setup-python")
    )

    assert job["env"]["PYTHON_VERSION"] == "3.12"
    assert setup["with"]["python-version"] == "${{ env.PYTHON_VERSION }}"
    assert '"$PYTHON_VERSION"' in _isolate_step()["run"], (
        "the seed must be told which pin the job will ask setup-python for"
    )


def test_workflow_redirect_is_inside_the_container_guard() -> None:
    run = _isolate_step()["run"]
    redirect = 'echo "RUNNER_TOOL_CACHE=$_job_tc" >> "$GITHUB_ENV"'

    guard = re.search(
        r"^if \[ ! -f /\.dockerenv \]; then\n(?:\s+echo .*\n)?\s+exit 0\nfi$",
        run,
        re.MULTILINE,
    )
    assert guard, "host jobs (no /.dockerenv) must exit before the seed"
    assert redirect in run, "one spelling of the destination, redirected once"
    assert guard.end() < run.index(redirect), (
        "the redirect must only happen where the seeded tree is consumed"
    )
    assert "2>/dev/null" not in run, (
        "an unmet precondition must stay visible in the log"
    )


def test_seed_call_cannot_be_swallowed() -> None:
    """A failed seed must fail the step before the redirect is exported."""
    step = _isolate_step()
    commands = step["run"].replace("\\\n", " ").splitlines()
    calls = [line for line in commands if "seed-python-toolcache.sh" in line]
    calls = [line for line in calls if not line.lstrip().startswith("#")]

    assert len(calls) == 1
    assert calls[0].lstrip().startswith("bash "), "not a condition or a substitution"
    assert not any(token in calls[0] for token in ("||", "&&", ";", "|"))
    assert "set +e" not in step["run"]
    assert "continue-on-error" not in step


def test_seed_is_wired_to_a_single_canary_consumer() -> None:
    """Only the collate lane seeds in this PR (single-canary gate).

    Seeding a second self-hosted workflow in the same PR as the canary was a
    CHANGES_REQUESTED scope defect at bf9b3008f (review 6444486960): the other
    consumers get the seed in a follow-up once the canary lane is proven, not
    bundled into its first landing.
    """
    consumers = [
        path.name
        for path in sorted(WORKFLOWS.glob("*.y*ml"))
        if "seed-python-toolcache" in path.read_text(encoding="utf-8")
    ]

    assert consumers == [COLLATE_WORKFLOW.name]


def test_canary_leaves_the_heavy_isolation_override_untouched() -> None:
    """The pre-existing heavy override is main's content, not this PR's."""
    workflow = yaml.safe_load(HEAVY_WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["run-heavy-tests"]["steps"]
    setup = next(step for step in steps if step.get("name") == HEAVY_SETUP_STEP)

    assert setup["env"]["AGENT_TOOLSDIRECTORY"] == HEAVY_TOOL_CACHE
    seed_uses = "./.github/actions/seed-python-toolcache"
    assert all(step.get("uses") != seed_uses for step in steps)


def test_script_copies_content_privately_and_never_links() -> None:
    code = [
        line
        for line in SEED.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    ]

    assert not any("cp -al" in line for line in code), "hard links are not isolation"
    assert any("cp -a " in line for line in code)


def _write_fake_python(arch_dir: Path, body: str = FAKE_PYTHON) -> Path:
    python = arch_dir / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(body, encoding="utf-8")
    python.chmod(python.stat().st_mode | stat.S_IXUSR)
    # setup-python writes this marker last; the seed only takes marked entries.
    (arch_dir.parent / f"{arch_dir.name}.complete").touch()
    return python


def _run_seed(
    src_root: Path,
    dst_root: Path,
    requested: str | None = None,
    requested_arch: str | None = None,
) -> subprocess.CompletedProcess[str]:
    command = ["bash", str(SEED), str(src_root), str(dst_root)]
    if requested is not None:
        command.append(requested)
    if requested_arch is not None:
        command.append(requested_arch)
    return subprocess.run(command, check=False, capture_output=True, text=True)


def _output(result: subprocess.CompletedProcess[str]) -> str:
    return result.stdout + result.stderr


def _markers(dst: Path) -> list[Path]:
    python = dst / "Python"
    return list(python.rglob("*.complete")) if python.exists() else []


@contextlib.contextmanager
def _shadow_command(tmp_path: Path, name: str, body: str) -> Iterator[None]:
    """Make $name resolve to $body for subprocesses spawned inside the block."""
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir(exist_ok=True)
    stub = stub_bin / name
    stub.write_text(body, encoding="utf-8")
    stub.chmod(0o755)
    previous = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{stub_bin}{os.pathsep}{previous}"
    try:
        yield
    finally:
        os.environ["PATH"] = previous


nix_only = pytest.mark.skipif(os.name == "nt", reason="Linux tool-cache contract")


def _running_as_root() -> bool:
    """Return True when the effective uid is 0 (POSIX only; False elsewhere)."""
    geteuid = getattr(os, "geteuid", None)
    return geteuid is not None and geteuid() == 0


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


def _alternate_device_dir(reference: Path) -> Path:
    """Return a writable scratch directory that lives on a different device."""
    configured = os.environ.get(ALT_DEVICE_DIR_ENV)
    candidates = (configured,) if configured else ALT_DEVICE_DIR_DEFAULTS
    for candidate in candidates:
        root = Path(candidate)
        if not root.is_dir() or not os.access(root, os.W_OK):
            continue
        if os.stat(root).st_dev != os.stat(reference).st_dev:
            return root
    pytest.skip("no writable scratch directory on a second filesystem")


@nix_only
def test_seed_across_filesystems_is_content_private(tmp_path: Path) -> None:
    """The canary's real shape: source cache and job tree on different mounts.

    Reported by review 6444486960 as probed but untested. A container job's
    ``RUNNER_TEMP`` is not on the device that holds the runner cache, and a
    cross-device seed is where a link-based copy fails outright -- ``cp -al``
    cannot span devices -- rather than silently sharing content on a host where
    both trees happen to sit on one filesystem.
    """
    other_device = _alternate_device_dir(tmp_path)
    src = tmp_path / "shared"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    _write_fake_python(arch_dir)
    payload = arch_dir / "lib" / "payload.txt"
    payload.parent.mkdir()
    payload.write_text("shared", encoding="utf-8")
    run_root = Path(
        tempfile.mkdtemp(prefix="seed-6476-cross-device-", dir=other_device)
    )
    dst = run_root / "job"

    try:
        result = _run_seed(src, dst, requested="3.12", requested_arch="x64")

        assert result.returncode == 0, _output(result)
        published = dst / "Python" / "3.12.11" / "x64"
        assert (published / "bin" / "python").is_file()
        assert (dst / "Python" / "3.12.11" / "x64.complete").is_file()
        assert "seeded 1" in result.stdout

        seeded_payload = published / "lib" / "payload.txt"
        assert seeded_payload.read_text(encoding="utf-8") == "shared"
        seeded_payload.write_text("mutated in the job", encoding="utf-8")
        assert payload.read_text(encoding="utf-8") == "shared", (
            "the shared source must stay untouched when the copy is a clone"
        )
    finally:
        shutil.rmtree(run_root, ignore_errors=True)


@nix_only
@pytest.mark.parametrize(
    "target", ["/etc/passwd", "../../../../../../../../../../outside"]
)
def test_symlink_escaping_the_cache_root_is_rejected(
    tmp_path: Path, target: str
) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    _write_fake_python(arch_dir)
    (arch_dir / "lib").mkdir()
    os.symlink(target, arch_dir / "lib" / "escape")

    result = _run_seed(src, dst)

    assert result.returncode != 0, "an escaping link must fail closed"
    assert "escaping the cache root" in _output(result)
    assert _markers(dst) == []
    assert not list(dst.glob(".seed-*")), "the rejected staging tree must be removed"


@nix_only
def test_in_tree_interpreter_symlink_is_allowed(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    real = _write_fake_python(arch_dir)
    python = arch_dir / "bin" / "python"
    python.rename(real.with_name("python-real"))
    os.symlink("python-real", python)

    result = _run_seed(src, dst)

    assert result.returncode == 0, _output(result)
    seeded = dst / "Python" / "3.12.11" / "x64" / "bin" / "python"
    assert seeded.is_symlink(), "the link is preserved, not dereferenced"
    resolved = Path(os.path.realpath(seeded))
    assert resolved.is_relative_to(Path(os.path.realpath(dst)))


@nix_only
def test_interpreter_must_be_the_one_at_the_resolved_path(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    body = FAKE_PYTHON.replace(
        '*sys.executable*) realpath "$0" ;;',
        "*sys.executable*) echo /usr/bin/python ;;",
    )
    _write_fake_python(src / "Python" / "3.12.11" / "x64", body=body)

    result = _run_seed(src, dst)

    assert result.returncode != 0
    assert "/usr/bin/python" in _output(result)
    assert _markers(dst) == []


@nix_only
def test_interpreter_that_cannot_create_a_venv_is_not_published(
    tmp_path: Path,
) -> None:
    """A Debian system Python without python3-venv must never be seeded.

    ``python -m venv`` on such an interpreter dies with "ensurepip is not
    available"; publishing it would move that failure from the seed (where it
    is diagnosed) to every later venv step (where it is not).
    """
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    body = FAKE_PYTHON.replace(
        "*ensurepip*) echo 25.0 ;;",
        "*ensurepip*) echo 'No module named ensurepip' >&2; exit 1 ;;",
    )
    _write_fake_python(src / "Python" / "3.12.11" / "x64", body=body)

    result = _run_seed(src, dst)

    assert result.returncode != 0
    assert "ensurepip" in _output(result)
    assert _markers(dst) == []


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

    assert result.returncode != 0, "nothing usable was seeded, so the step must fail"
    assert "no usable Python entry seeded" in _output(result)
    assert not (dst / "Python" / "3.12.11" / "x64.complete").exists(), (
        "a marker may only exist for content that was fully seeded and verified"
    )
    assert "::warning::" in _output(result)
    assert "skipped 1" in result.stdout


@nix_only
def test_source_entry_without_its_marker_is_not_published(tmp_path: Path) -> None:
    """Review 6450198237: an interrupted install must not become complete."""
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    _write_fake_python(src / "Python" / "3.12.11" / "x64")
    (src / "Python" / "3.12.11" / "x64.complete").unlink()

    result = _run_seed(src, dst)

    assert result.returncode == 4, _output(result)
    assert "incomplete source entry" in _output(result)
    assert "skipped 1" in result.stdout
    assert _markers(dst) == []
    assert not (dst / "Python" / "3.12.11").exists()


@nix_only
def test_semantically_invalid_interpreter_is_not_published(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    _write_fake_python(
        src / "Python" / "3.12.11" / "x64",
        body=FAKE_PYTHON.replace("echo 3.12.11", "echo 3.11.9"),
    )

    result = _run_seed(src, dst)

    assert result.returncode != 0
    assert _markers(dst) == []
    assert "3.11.9" in _output(result)


@nix_only
def test_missing_source_fails_closed(tmp_path: Path) -> None:
    result = _run_seed(tmp_path / "missing", tmp_path / "job")

    assert result.returncode != 0, (
        "a missing seed must not fall back to a fresh install"
    )
    assert "no Python cache at" in _output(result)
    assert not (tmp_path / "job" / "Python").exists()


@nix_only
def test_empty_source_cache_fails_closed_before_the_pin_check(
    tmp_path: Path,
) -> None:
    """A present-but-empty ``Python/`` is a failed seed, not a silent no-op.

    Reported by review 6444486960 as probed but untested. Unlike a missing
    source, the traversal here succeeds and lists nothing, so only the
    zero-published guard stands between this shape and a step that reports
    success and lets setup-python install a fresh interpreter unnoticed.
    """
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    (src / "Python").mkdir(parents=True)

    result = _run_seed(src, dst, requested="3.12", requested_arch="x64")

    assert result.returncode == 4, _output(result)
    assert "seeded 0" in result.stdout
    assert "no usable Python entry seeded" in _output(result)
    assert "was not seeded from" not in _output(result), (
        "the empty cache is the failure; the pin message would mask its cause"
    )
    assert _markers(dst) == []
    assert not (dst / "Python").exists()
    assert not list(dst.glob(".seed-*"))


@nix_only
def test_requested_pin_must_be_seeded(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    _write_fake_python(
        src / "Python" / "3.11.15" / "x64",
        body=FAKE_PYTHON.replace("3.12.11", "3.11.15"),
    )

    wrong = _run_seed(src, tmp_path / "job", requested="3.12", requested_arch="x64")
    right = _run_seed(
        src, tmp_path / "job-pinned", requested="3.11", requested_arch="x64"
    )

    assert wrong.returncode != 0, "the pin setup-python will ask for must be present"
    assert "requested Python 3.12 for x64 was not seeded" in _output(wrong)
    assert right.returncode == 0, _output(right)


@nix_only
def test_requested_pin_matches_version_and_architecture_together(
    tmp_path: Path,
) -> None:
    src = tmp_path / "shared"
    _write_fake_python(src / "Python" / "3.12.11" / "x64")
    _write_fake_python(
        src / "Python" / "3.13.2" / "arm64",
        body=FAKE_PYTHON.replace("3.12.11", "3.13.2"),
    )

    wrong_version = _run_seed(
        src, tmp_path / "job-version", requested="3.11", requested_arch="x64"
    )
    wrong_arch = _run_seed(
        src, tmp_path / "job-arch", requested="3.12", requested_arch="arm64"
    )
    right = _run_seed(src, tmp_path / "job-ok", requested="3.12", requested_arch="x64")

    assert wrong_version.returncode != 0, "a 3.12 x64 cache is not a 3.11 interpreter"
    assert "requested Python 3.11 for x64 was not seeded" in _output(wrong_version)
    assert wrong_arch.returncode != 0, (
        "3.12 is seeded and arm64 is seeded, but not together: the matcher "
        "must not accept one for the other"
    )
    assert "requested Python 3.12 for arm64 was not seeded" in _output(wrong_arch)
    assert right.returncode == 0, _output(right)


@nix_only
def test_seed_leaves_the_shared_source_unchanged(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    _write_fake_python(arch_dir)
    payload = arch_dir / "lib" / "payload.txt"
    payload.parent.mkdir()
    payload.write_text("shared", encoding="utf-8")

    def snapshot() -> list[tuple[str, bytes]]:
        return sorted(
            (item.relative_to(src).as_posix(), item.read_bytes())
            for item in src.rglob("*")
            if item.is_file()
        )

    before = snapshot()
    result = _run_seed(src, dst)

    assert result.returncode == 0, _output(result)
    assert snapshot() == before, "the second read must match the first"


@nix_only
def test_source_mutation_during_the_seed_is_detected(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    payload = arch_dir / "lib" / "payload.txt"
    payload.parent.mkdir(parents=True)
    payload.write_text("shared", encoding="utf-8")
    body = FAKE_PYTHON.replace(
        "echo 3.12.11 ;;", f'echo 3.12.11; echo mutated >> "{payload}" ;;'
    )
    _write_fake_python(arch_dir, body=body)

    result = _run_seed(src, dst)

    assert result.returncode != 0, "a canary that cannot detect a change is vacuous"
    assert "source cache changed while seeding" in _output(result)
    assert not (dst / "Python" / "3.12.11" / "x64.complete").exists()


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


@nix_only
def test_console_script_shebangs_point_at_the_published_tree(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    _write_fake_python(arch_dir)
    (arch_dir / "bin" / "pip").write_text(
        f"#!{arch_dir / 'bin' / 'python'}\nprint('fixture pip')\n", encoding="utf-8"
    )
    (arch_dir / "bin" / "envish").write_text(
        "#!/usr/bin/env python3\nprint('resolves via PATH')\n", encoding="utf-8"
    )

    result = _run_seed(src, dst)

    published = dst / "Python" / "3.12.11" / "x64"
    assert result.returncode == 0, _output(result)
    pip_line = (published / "bin" / "pip").read_text(encoding="utf-8").splitlines()[0]
    assert pip_line == f"#!{published / 'bin' / 'python'}", (
        "a copied console script whose shebang names the shared source runs the "
        "shared interpreter: pip installs through to the runner cache while the "
        "job reads its own empty tree (canary run 50813371189, Tools #6476)"
    )
    assert str(src) not in (published / "bin" / "pip").read_text(encoding="utf-8")
    envish_line = (
        (published / "bin" / "envish").read_text(encoding="utf-8").splitlines()[0]
    )
    assert envish_line == "#!/usr/bin/env python3", "PATH-resolved shebangs stay as-is"


@nix_only
def test_traversal_error_fails_closed(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    _write_fake_python(src / "Python" / "3.12.11" / "x64")
    dst = tmp_path / "job"

    with _shadow_command(tmp_path, "find", FAILING_COMMAND):
        result = _run_seed(src, dst)

    assert result.returncode == 7, "a traversal error has its own fixed exit code"
    assert "could not traverse" in _output(result)
    assert "no usable Python entry seeded" not in _output(result), (
        "a failed traversal must end the step, not be read as an empty cache"
    )
    assert _markers(dst) == []
    assert not list(dst.glob(".seed-*")), "the staging tree must be removed"


@nix_only
@pytest.mark.skipif(_running_as_root(), reason="root can read a 000 directory")
def test_unreadable_source_directory_fails_closed(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    _write_fake_python(src / "Python" / "3.12.11" / "x64")
    blocked = src / "Python" / "3.12.11" / "x64" / "lib"
    blocked.mkdir()
    (blocked / "payload.txt").write_text("shared", encoding="utf-8")
    blocked.chmod(0)
    try:
        result = _run_seed(src, tmp_path / "job")
    finally:
        blocked.chmod(0o755)

    assert result.returncode != 0, "an unreadable entry must not be skipped silently"
    assert "could not traverse" in _output(result)
    assert "copy from" not in _output(result), (
        "the traversal error must abort before the copy, not surface as a copy failure"
    )
    assert _markers(tmp_path / "job") == []


@nix_only
def test_publish_mv_failure_removes_the_staging_tree(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    _write_fake_python(src / "Python" / "3.12.11" / "x64")
    dst = tmp_path / "job"

    with _shadow_command(tmp_path, "mv", FAILING_COMMAND):
        result = _run_seed(src, dst)

    assert result.returncode == 7, _output(result)
    assert "cannot publish" in _output(result)
    assert _markers(dst) == []
    assert not list(dst.glob(".seed-*")), (
        "a failed publish must not leave the staging tree behind"
    )


@nix_only
def test_copy_failure_mid_seed_fails_closed_and_leaves_no_residue(
    tmp_path: Path,
) -> None:
    """A copy that dies partway is fatal and leaves neither marker nor staging.

    Reported by review 6444486960 as probed but untested: the seed must not read
    a torn ``cp`` as an entry to skip and carry on publishing a partial tree.
    """
    src = tmp_path / "shared"
    dst = tmp_path / "job"
    arch_dir = src / "Python" / "3.12.11" / "x64"
    _write_fake_python(arch_dir)
    payload = arch_dir / "lib" / "payload.txt"
    payload.parent.mkdir()
    payload.write_text("shared", encoding="utf-8")

    with _shadow_command(tmp_path, "cp", FAILING_COMMAND):
        result = _run_seed(src, dst)

    assert result.returncode == 7, _output(result)
    assert "copy from" in _output(result)
    assert "entry not published" not in _output(result), (
        "a failed copy must abort the seed, not be counted as a skipped entry"
    )
    assert "seeded 1" not in result.stdout
    assert _markers(dst) == []
    assert not list(dst.glob(".seed-*")), "the partial staging tree must be removed"


@nix_only
def test_unusable_destination_fails_closed(tmp_path: Path) -> None:
    src = tmp_path / "shared"
    _write_fake_python(src / "Python" / "3.12.11" / "x64")
    dst = tmp_path / "job"
    dst.write_text("not a directory", encoding="utf-8")

    result = _run_seed(src, dst)

    assert result.returncode != 0
    assert "cannot create the destination cache root" in _output(result)

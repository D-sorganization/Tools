"""
TDD validation tests for issue #2870:
[Sidekick] Operationalize Rust ai_backend via Maturin CI Pipeline

These tests assert the acceptance criteria BEFORE implementation so that
the green phase proves the pipeline is correctly wired up.

Run with:
    pytest tests/unit/rust/test_ai_backend_workspace.py -v
"""

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any, cast

import pytest
import yaml

# Resolve repo root relative to this test file (tests/unit/rust/ -> repo root)
REPO_ROOT = pathlib.Path(__file__).parent.parent.parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "maturin-ai-backend.yml"
AI_BACKEND_WORKFLOW_NAME = "maturin-ai-backend.yml"
PYTHON_VERSIONS = ["3.10", "3.11", "3.12", "3.13"]
LINUX_QUALIFY_JOB = "linux-wheel-qualify"
# d-sorg-fleet spans Linux, Windows and macOS hosts, so a bare fleet label can
# schedule a Linux-only job on a foreign OS. Build and qualify must also agree on
# architecture because artifact names embed runner.arch.
LINUX_ONLY_RUNNER = ["d-sorg-fleet", "Linux"]
LINUX_X64_RUNNER = ["self-hosted", "Linux", "X64", "d-sorg-fleet"]
LINUX_ONLY_JOBS = (
    "adapter-rust-path",
    "build-local-embeddings",
    "summary",
)
ORT_CARGO_TOML = REPO_ROOT / "rust_core" / "ai_backend" / "Cargo.toml"
AI_BACKEND_WORKFLOW_NAME = "maturin-ai-backend.yml"
AI_BACKEND_SETUP_DOC = REPO_ROOT / "docs" / "ai_backend_setup.md"


def _pinned_ort_versions_from_cargo() -> tuple[str, str]:
    """Return exact `ort` and `ort-sys` version pins from the crate manifest."""
    cargo_text = ORT_CARGO_TOML.read_text(encoding="utf-8")
    ort_match = re.search(r'^ort = \{ version = "(=.+?)"', cargo_text, re.MULTILINE)
    ort_sys_match = re.search(
        r'^ort-sys = \{ version = "(=.+?)"', cargo_text, re.MULTILINE
    )
    assert ort_match and ort_sys_match, (
        "rust_core/ai_backend/Cargo.toml must pin ort and ort-sys versions"
    )
    return ort_match.group(1), ort_sys_match.group(1)


def _workflow() -> dict[str, Any]:
    """Read the workflow as YAML so comments and cosmetic labels cannot pass."""
    return cast(dict[str, Any], yaml.safe_load(WORKFLOW.read_text(encoding="utf-8")))


def _workflow_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    """Return the workflow ``on`` mapping (YAML 1.1 may key it as bool True)."""
    on = workflow.get("on")
    if on is None and True in workflow:
        on = workflow[True]
    assert isinstance(on, dict), "workflow trigger block missing"
    return cast(dict[str, Any], on)


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    return next(step for step in job["steps"] if step.get("name") == name)


def _bash_executable() -> str:
    """Prefer the Git Bash shipped with Git on Windows test hosts."""
    if os.name == "nt":
        git_exe = shutil.which("git")
        if git_exe is not None:
            git_bash = pathlib.Path(git_exe).resolve().parents[1] / "bin" / "bash.exe"
            if git_bash.is_file():
                return str(git_bash)
    bash = shutil.which("bash")
    if bash is None:
        raise RuntimeError("Bash is required to exercise the workflow smoke step")
    return bash


@pytest.mark.unit
def test_primary_build_keeps_clippy_features_fork_guard_and_failure_propagation():
    """Matrix reduction must not weaken the existing native wheel checks."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "maturin-ai-backend.yml").read_text(
            encoding="utf-8"
        )
    )
    build = workflow["jobs"]["build-wheels"]
    steps = build["steps"]
    clippy = next(
        step
        for step in steps
        if step.get("name") == "Clippy - ai_backend (python feature)"
    )
    wheel = next(step for step in steps if step.get("name") == "Build wheel")

    assert build["timeout-minutes"] == 30
    assert "head.repo.full_name == github.repository" in build["if"]
    assert clippy["run"] == "cargo clippy --features python -- -D warnings"
    assert "--release --features python,extension-module" in wheel["run"]
    # Cache-save steps may continue-on-error (Wave 1 split, #6632); build
    # and verification steps must propagate failures.
    assert all(
        step.get("continue-on-error") is not True
        for step in steps
        if "cache/save" not in str(step.get("uses", ""))
    )


@pytest.mark.unit
def test_required_wheel_build_matrix_is_four_python_versions_on_one_native_runner():
    """Platform labels must not multiply Linux executions into fake OS cells."""
    build = _workflow()["jobs"]["build-wheels"]

    assert build["runs-on"] == LINUX_X64_RUNNER
    assert build["strategy"]["fail-fast"] is False
    assert build["strategy"]["matrix"] == {"python-version": PYTHON_VERSIONS}


@pytest.mark.unit
def test_linux_only_jobs_pin_a_linux_fleet_runner() -> None:
    """A bare d-sorg-fleet label may pick a Windows or macOS host (#5684)."""
    jobs = _workflow()["jobs"]

    assert jobs["build-wheels"]["runs-on"] == LINUX_X64_RUNNER
    assert jobs[LINUX_QUALIFY_JOB]["runs-on"] == LINUX_X64_RUNNER
    for job_name in LINUX_ONLY_JOBS:
        assert jobs[job_name]["runs-on"] == LINUX_ONLY_RUNNER, job_name
        assert not any(
            str(label).endswith("-latest") for label in jobs[job_name]["runs-on"]
        ), f"{job_name}: hosted runners are not authorised for this issue"


@pytest.mark.unit
def test_build_job_asserts_the_host_really_is_native_linux() -> None:
    """The Linux contract must fail closed if routing ever lands elsewhere."""
    build = _workflow()["jobs"]["build-wheels"]
    step = _step(build, "Assert native Linux host")

    assert "platform.system()" in step["run"]
    assert '"Linux"' in step["run"]
    assert "exit 1" in step["run"]


@pytest.mark.unit
def test_native_qualification_is_dispatch_only_with_an_operator_supplied_runner() -> (
    None
):
    """#5684: native OS selection exists without inventing macOS capacity."""
    workflow = _workflow()
    dispatch = _workflow_triggers(workflow)["workflow_dispatch"]
    inputs = dispatch["inputs"]

    assert inputs["native_runner"]["default"] == ""
    assert set(inputs["native_platform"]["options"]) == {"Windows", "Darwin", "Linux"}

    job = workflow["jobs"]["native-wheel-qualify"]
    assert job["runs-on"] == "${{ fromJSON(inputs.native_runner) }}"
    assert "github.event_name == 'workflow_dispatch'" in job["if"]
    assert "inputs.native_runner != ''" in job["if"]
    assert "needs" not in job, "native evidence must not depend on a Linux build"


@pytest.mark.unit
def test_native_qualification_asserts_the_host_and_retains_its_evidence() -> None:
    """A Linux wheel under a macOS label is the fake pass #5684 rejects."""
    job = _workflow()["jobs"]["native-wheel-qualify"]
    assert_step = _step(job, "Assert native host platform")
    assert "platform.system()" in assert_step["run"]
    assert "${{ inputs.native_platform }}" in assert_step["run"]
    assert "exit 1" in assert_step["run"]

    qualify = _step(job, "Qualify native wheel")["run"]
    assert "qualify_ai_backend_wheel.py" in qualify
    assert '--require-platform "${{ inputs.native_platform }}"' in qualify

    upload = _step(job, "Upload native wheel evidence")["with"]
    assert upload["name"] == "native-wheel-evidence-${{ inputs.native_platform }}"
    assert "native-wheel-evidence.json" in upload["path"]


@pytest.mark.unit
def test_native_qualification_provisions_the_documented_interpreter_matrix() -> None:
    """#5684: a dispatched native run must be able to fill every Python row.

    The harness files a row only when an interpreter that reports that release
    exists on the host, so a bare authorised runner would leave three of four
    rows OPEN for want of an installer. Provisioning the documented matrix is
    capacity-neutral: it downloads interpreters onto the runner the operator
    already dispatched, it never schedules the job itself.
    """
    job = _workflow()["jobs"]["native-wheel-qualify"]
    names = [step.get("name", "") for step in job["steps"]]
    consumers = [
        names.index(name)
        for name in (
            "Assert native host platform",
            "Install maturin and pytest",
            "Qualify native wheel",
        )
    ]
    setup_positions = [
        index
        for index, step in enumerate(job["steps"])
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    ]
    assert setup_positions, "native-wheel-qualify provisions no interpreter"
    provisioned = {
        job["steps"][index]["with"]["python-version"] for index in setup_positions
    }
    assert provisioned == set(PYTHON_VERSIONS)
    assert max(setup_positions) < min(consumers), (
        "provisioning must precede every step that runs python in this job"
    )
    qualify_step = _step(job, "Qualify native wheel")
    assert qualify_step["working-directory"] == "rust_core/ai_backend", (
        "the qualify step must name the crate it builds so the workflow python "
        "floor policy sees its declared >=3.10 interpreter floor"
    )


@pytest.mark.unit
def test_no_job_hard_codes_native_or_hosted_runner_capacity() -> None:
    """Only the dispatch input may select a non-Linux runner (#5684)."""
    jobs = _workflow()["jobs"]
    for name, job in jobs.items():
        runs_on = job["runs-on"]
        labels = runs_on if isinstance(runs_on, list) else [runs_on]
        for label in labels:
            text = str(label)
            assert not text.endswith("-latest"), f"{name}: hosted runner {text}"
            assert text not in {"Windows", "macOS", "Darwin"}, (
                f"{name}: hard-coded native OS label {text}"
            )


@pytest.mark.unit
def test_wheel_cache_output_and_artifact_key_use_actual_runner_identity() -> None:
    """Cache, file and upload identities must use runner OS/architecture."""
    build = _workflow()["jobs"]["build-wheels"]
    steps = build["steps"]
    cache = _step(build, "Restore Cargo registry")["with"]
    build_step = _step(build, "Build wheel")
    upload = _step(build, "Upload wheel artifact")["with"]

    for value in (cache["key"], upload["name"], build_step["run"]):
        assert "${{ runner.os }}" in value
        assert "${{ runner.arch }}" in value
        assert "${{ matrix.python-version }}" in value
    assert upload["path"] == (
        "dist/${{ runner.os }}/${{ runner.arch }}/py${{ matrix.python-version }}/*"
    )
    assert "${{ matrix.platform }}" not in " ".join(
        str(value) for value in (cache["key"], upload["name"], build_step["run"])
    )
    identity = (
        "wheel-${{ runner.os }}-${{ runner.arch }}-py${{ matrix.python-version }}"
    )
    assert upload["name"] == identity
    smoke = _step(build, "Smoke-test wheel import")["run"]
    assert "dist/${{ runner.os }}/${{ runner.arch }}/" in smoke
    assert "py${{ matrix.python-version }}" in smoke
    assert any(step.get("name") == "Record native wheel evidence" for step in steps)


@pytest.mark.unit
def test_native_wheel_evidence_checks_runtime_and_installed_wheel_tag() -> None:
    """Reported qualification must come from the interpreter and built wheel."""
    build = _workflow()["jobs"]["build-wheels"]
    evidence = _step(build, "Record native wheel evidence")["run"]
    smoke = _step(build, "Smoke-test wheel import")["run"]

    for marker in (
        "platform.machine()",
        "sys.version",
        "sys.executable",
        "sys_tags()",
        "parse_wheel_filename",
    ):
        assert marker in evidence
    assert "assert" in evidence
    assert "ai_backend" in smoke
    assert "GITHUB_STEP_SUMMARY" in evidence
    assert (
        "wheel-${{ runner.os }}-${{ runner.arch }}-py${{ matrix.python-version }}"
        in evidence
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("wheel_names", "expected_returncode", "expected_install"),
    [
        ([], 1, None),
        (["one wheel.whl"], 0, "one wheel.whl"),
        (["one.whl", "two.whl"], 1, None),
    ],
)
def test_wheel_smoke_requires_exactly_one_match_before_install(
    tmp_path: pathlib.Path,
    wheel_names: list[str],
    expected_returncode: int,
    expected_install: str | None,
) -> None:
    """Execute the actual workflow step with only pip and Python stubbed."""
    workflow = _workflow()
    build = workflow["jobs"]["build-wheels"]
    smoke = _step(build, "Smoke-test wheel import")["run"]
    smoke = (
        smoke.replace("${{ runner.os }}", "Linux")
        .replace("${{ runner.arch }}", "X64")
        .replace("${{ matrix.python-version }}", "3.11")
    )
    wheel_dir = tmp_path / "dist" / "Linux" / "X64" / "py3.11"
    wheel_dir.mkdir(parents=True)
    for name in wheel_names:
        (wheel_dir / name).touch()

    pip_log = tmp_path / "pip-arguments.txt"
    python_log = tmp_path / "python-arguments.txt"
    stubs = (
        'pip() { printf "<%s>\\n" "$@" >> "$PIP_LOG"; }\n'
        'python() { printf "<%s>\\n" "$@" >> "$PYTHON_LOG"; }\n'
    )
    env = os.environ.copy()
    env.pop("BASH_ENV", None)
    env["PIP_LOG"] = str(pip_log)
    env["PYTHON_LOG"] = str(python_log)
    result = subprocess.run(
        [_bash_executable(), "--noprofile", "--norc", "-c", stubs + smoke],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )

    assert result.returncode == expected_returncode, result.stderr
    if expected_install is None:
        assert not pip_log.exists()
        assert not python_log.exists()
    else:
        # A bare ``pip`` may carry another runner slot's shebang.
        assert not pip_log.exists()
        assert python_log.read_text(encoding="utf-8").splitlines()[:4] == [
            "<-m>",
            "<pip>",
            "<install>",
            f"<{wheel_dir.relative_to(tmp_path).as_posix()}/{expected_install}>",
        ]


@pytest.mark.unit
def test_linux_wheel_qualify_job_runs_clean_install_auditwheel_smoke_and_mismatch() -> (
    None
):
    """Wave 1.3 / #5684 slice 3: oracles 2, 3, 5, 7 on every Linux matrix cell."""
    workflow = _workflow()
    jobs = workflow["jobs"]
    qualify = jobs[LINUX_QUALIFY_JOB]
    build = jobs["build-wheels"]

    needs = qualify["needs"]
    if isinstance(needs, str):
        needs = [needs]
    assert needs == ["build-wheels"]
    assert qualify["runs-on"] == LINUX_X64_RUNNER
    assert qualify["strategy"]["matrix"]["python-version"] == PYTHON_VERSIONS
    qualify_steps = {step.get("name"): step for step in qualify["steps"]}

    download = qualify_steps["Download wheel artifact"]
    artifact_name = download["with"]["name"]
    assert "${{ runner.os }}" in artifact_name
    assert "${{ matrix.python-version }}" in artifact_name
    anchor = qualify_steps["Anchor Python floor to ai_backend crate"]
    assert anchor["working-directory"] == "rust_core/ai_backend"
    clean = qualify_steps["Clean-install wheel in fresh venv (oracle 2)"]["run"]
    assert "python -m venv" in clean
    assert "--no-index" in clean
    assert "import ai_backend" in clean

    smoke = qualify_steps["Rust-path smoke (oracle 5)"]
    assert smoke["env"]["AI_BACKEND_WHEEL_REQUIRED"] == "1"
    assert "src" in smoke["env"]["PYTHONPATH"]
    assert "ai_backend_available" in smoke["run"]
    assert "RustAgentAdapter" in smoke["run"]
    assert "pytest tests/shared" not in smoke["run"]

    mismatch = qualify_steps["Reject cp312 wheel on Python 3.13 (oracle 7)"]
    assert mismatch["if"] == "matrix.python-version == '3.12'"
    assert "pip install" in mismatch["run"]

    audit = _step(build, "Assert wheel manylinux policy (oracle 3)")["run"]
    assert "auditwheel show" in audit
    assert "manylinux" in audit.lower()


@pytest.mark.unit
def test_adapter_gate_remains_independent_and_manual_feature_build_is_unchanged() -> (
    None
):
    """Keep the real consumer gate and opt-in local-embeddings path intact."""
    jobs = _workflow()["jobs"]
    adapter = jobs["adapter-rust-path"]
    optional = jobs["build-local-embeddings"]

    assert "needs" not in adapter
    assert adapter["timeout-minutes"] == 30
    adapter_build = _step(adapter, "Build ai_backend wheel (python feature only)")[
        "run"
    ]
    adapter_install = _step(adapter, "Install the built wheel")["run"]
    assert "--features python,extension-module" in adapter_build
    assert "--out ../../dist/adapter-gate" in adapter_build
    assert "dist/adapter-gate/*.whl" in adapter_install
    assert (
        "test_rust_adapter_wheel_smoke.py"
        in _step(
            adapter,
            "Exercise the RustAgentAdapter Rust path (wheel-installed smoke gate)",
        )["run"]
    )
    assert "workflow_dispatch" in optional["if"]
    assert (
        "local-embeddings" in _step(optional, "Build wheel (local-embeddings)")["run"]
    )


# shared.python.compatibility picks its StrEnum branch from sys.version_info at
# import time, so the checks must run in a fresh interpreter whose first import
# of it happens under a pinned pre-3.11 version tuple.
_STR_ENUM_COMPAT_CHILD = """\
import json
import sys

sys.path.insert(0, SRC)
sys.version_info = (3, 10, 0, "final", 0)

import importlib

import shared.python.compatibility as compatibility

backport = getattr(compatibility, "StrEnum", None)
if backport is None or backport.__module__ != "shared.python.compatibility":
    raise SystemExit(
        "shared.python.compatibility did not resolve its Python 3.10 backport"
    )

loaded = [importlib.import_module(name) for name in CHAIN]

# A shared module binding the stdlib class would ImportError on a real 3.10.
offenders = sorted(
    module.__name__
    for module in list(sys.modules.values())
    if getattr(module, "__name__", "").startswith("shared.")
    and getattr(module, "StrEnum", None) is not None
    and module.__dict__["StrEnum"] is not backport
)
if offenders:
    raise SystemExit("stdlib StrEnum bound by: " + ", ".join(offenders))

enum_bases = {}
for module_name, enum_name in ENUMS:
    enum_cls = getattr(importlib.import_module(module_name), enum_name)
    base = enum_cls.__mro__[1]
    if base is not backport:
        raise SystemExit(
            module_name
            + "."
            + enum_name
            + " subclasses "
            + base.__module__
            + "."
            + base.__qualname__
            + ", not the compatibility shim"
        )
    for member in enum_cls:
        if not isinstance(member, str) or str(member) != member.value:
            raise SystemExit(
                module_name
                + "."
                + enum_name
                + "."
                + member.name
                + " is not str-compatible"
            )
    enum_bases[module_name + "." + enum_name] = (
        base.__module__ + "." + base.__qualname__
    )

facade = []
for facade_module, member_name, origin_module in FACADE:
    facade_attr = getattr(importlib.import_module(facade_module), member_name)
    origin_attr = getattr(importlib.import_module(origin_module), member_name)
    if facade_attr is not origin_attr:
        raise SystemExit(
            facade_module
            + "."
            + member_name
            + " no longer re-exports "
            + origin_module
            + "."
            + member_name
        )
    facade.append(facade_module + "." + member_name)

print(
    json.dumps(
        {
            "chain": [module.__name__ for module in loaded],
            "backport": backport.__module__,
            "enum_bases": enum_bases,
            "facade": facade,
        }
    )
)
"""

_ORACLE5_IMPORT_CHAIN = (
    "shared.python.ai.adapters",
    "shared.python.lifecycle",
    "shared.python.ai.adapters.rust_adapter",
    "shared.python.ai.adapters.cli_subprocess_runner",
    "shared.python.ai.adapters.cli_prompt_delivery",
    "shared.python.sidekick.agent.cli_bridge",
)
_ORACLE5_STR_ENUMS = (
    ("shared.python.ai.adapters.cli_prompt_delivery", "PromptDelivery"),
    ("shared.python.lifecycle", "LifecycleStatus"),
    ("shared.python.sidekick.agent.cli_bridge", "CliBridgeLoopStatus"),
)
_RUNNER_FACADE_CHAIN = (
    "shared.python.ai.adapters.cli_subprocess_runner",
    "shared.python.ai.adapters.cli_prompt_delivery",
)
_RUNNER_FACADE_STR_ENUMS = (
    ("shared.python.ai.adapters.cli_prompt_delivery", "PromptDelivery"),
)
# Names the prompt-delivery split (#3271) moved to cli_prompt_delivery while
# subscription-CLI callers kept importing them from the runner facade.
_RUNNER_FACADE_REEXPORTS = (
    (
        "shared.python.ai.adapters.cli_subprocess_runner",
        "PromptDelivery",
        "shared.python.ai.adapters.cli_prompt_delivery",
    ),
    (
        "shared.python.ai.adapters.cli_subprocess_runner",
        "prepare_argv_and_prompt",
        "shared.python.ai.adapters.cli_prompt_delivery",
    ),
)


def _run_str_enum_compat_child(
    chain: tuple[str, ...],
    enums: tuple[tuple[str, str], ...],
    facade_reexports: tuple[tuple[str, str, str], ...],
) -> dict[str, Any]:
    """Import *chain* on the pinned pre-3.11 StrEnum branch in a fresh interpreter.

    The child fails unless every enum in *enums* subclasses the compatibility
    shim with str-compatible members, no loaded ``shared.*`` module binds the
    stdlib ``enum.StrEnum``, and every ``facade.module.member`` in
    *facade_reexports* still aliases ``origin.module.member``.
    """
    program = "\n".join(
        (
            f"CHAIN = {chain!r}",
            f"ENUMS = {enums!r}",
            f"FACADE = {facade_reexports!r}",
            f"SRC = {str(REPO_ROOT / 'src')!r}",
            _STR_ENUM_COMPAT_CHILD,
        )
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    if result.returncode != 0:
        pytest.fail(
            "Python 3.10 StrEnum import chain failed:\n" + result.stdout + result.stderr
        )
    return cast("dict[str, Any]", json.loads(result.stdout))


@pytest.mark.unit
def test_oracle5_import_chain_avoids_stdlib_strenum() -> None:
    """Oracle 5 loads adapters.__init__ and lifecycle before rust_adapter on 3.10."""
    report = _run_str_enum_compat_child(
        chain=_ORACLE5_IMPORT_CHAIN,
        enums=_ORACLE5_STR_ENUMS,
        facade_reexports=(),
    )
    assert report["chain"] == list(_ORACLE5_IMPORT_CHAIN)
    assert report["backport"] == "shared.python.compatibility"
    assert set(report["enum_bases"]) == {
        "shared.python.ai.adapters.cli_prompt_delivery.PromptDelivery",
        "shared.python.lifecycle.LifecycleStatus",
        "shared.python.sidekick.agent.cli_bridge.CliBridgeLoopStatus",
    }
    assert all(
        base == "shared.python.compatibility.StrEnum"
        for base in report["enum_bases"].values()
    )


@pytest.mark.unit
def test_operator_facing_ort_strings_match_cargo_pin() -> None:
    """Slice 1 (#5684): operator docs must not drift from Cargo.toml ort pins."""
    ort_pin, _ort_sys_pin = _pinned_ort_versions_from_cargo()
    rc_version = ort_pin.removeprefix("=")
    readme = (REPO_ROOT / "rust_core" / "ai_backend" / "README.md").read_text(
        encoding="utf-8"
    )
    preflight = (
        REPO_ROOT / "src" / "shared" / "python" / "ai" / "_onnx_preflight.py"
    ).read_text(encoding="utf-8")
    assert f'ort = "{ort_pin}"' in readme
    assert rc_version in preflight
    assert "rc.10" not in readme
    assert "rc.10" not in preflight


@pytest.mark.unit
def test_workflow_keeps_windows_and_macos_qualification_explicitly_open() -> None:
    """Removing duplicate Linux jobs must not imply three-OS qualification."""
    content = WORKFLOW.read_text(encoding="utf-8").lower()

    assert "windows/macos qualification remains open" in content
    assert "issue #5684" in content


@pytest.mark.unit
def test_workflow_dispatch_inputs_are_all_consumed() -> None:
    """Slice 4 + #5684: no dead dispatch input; native routing is wired."""
    workflow = _workflow()
    dispatch = _workflow_triggers(workflow)["workflow_dispatch"] or {}
    inputs = dispatch.get("inputs") or {}
    assert "publish" not in inputs
    rendered_jobs = yaml.safe_dump(workflow["jobs"])
    for name in inputs:
        assert f"inputs.{name}" in rendered_jobs, f"dispatch input {name} is unused"


@pytest.mark.unit
def test_ai_backend_setup_ort_pin_matches_cargo_toml() -> None:
    """Documented ort pins must match rust_core/ai_backend/Cargo.toml."""
    ort_pin, ort_sys_pin = _pinned_ort_versions_from_cargo()
    setup_text = AI_BACKEND_SETUP_DOC.read_text(encoding="utf-8")
    rc_version = ort_pin.removeprefix("=")

    assert f'`ort = "{ort_pin}"`' in setup_text
    assert f'`ort-sys = "{ort_sys_pin}"`' in setup_text
    assert f"ort {rc_version}" in setup_text


@pytest.mark.unit
def test_claude_md_does_not_claim_three_os_maturin_qualification() -> None:
    """CLAUDE.md must not imply hosted three-OS ai_backend wheel CI."""
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    claude_lower = claude.lower()
    assert "ubuntu-latest" not in claude_lower
    assert "windows-latest" not in claude_lower
    assert "macos-latest" not in claude_lower
    assert "native **linux** fleet runner" in claude_lower
    assert "#5684" in claude


@pytest.mark.unit
def test_ai_backend_in_cargo_workspace():
    """ai_backend must be a declared workspace member in the root Cargo.toml."""
    cargo_toml = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    assert "ai_backend" in cargo_toml, (
        "rust_core/ai_backend is not listed in the root workspace Cargo.toml members"
    )


@pytest.mark.unit
def test_ai_backend_cargo_toml_exists():
    """The ai_backend crate must have its own Cargo.toml."""
    crate_toml = REPO_ROOT / "rust_core" / "ai_backend" / "Cargo.toml"
    assert crate_toml.exists(), f"Missing crate manifest: {crate_toml}"


@pytest.mark.unit
def test_maturin_ci_workflow_exists():
    """A CI workflow file for maturin / ai_backend builds must exist."""
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    candidates = (
        list(workflows_dir.glob("*maturin*"))
        + list(workflows_dir.glob("*ai_backend*"))
        + list(workflows_dir.glob("*ai-backend*"))
    )
    assert len(candidates) > 0, (
        f"No maturin/ai_backend CI workflow found under {workflows_dir}. "
        "Expected a file matching *maturin* or *ai_backend* or *ai-backend*."
    )


@pytest.mark.unit
def test_maturin_ci_covers_all_platforms():
    """ai_backend is Linux-qualified only; other maturin workflows stay fleet Linux."""
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    candidates = (
        list(workflows_dir.glob("*maturin*"))
        + list(workflows_dir.glob("*ai_backend*"))
        + list(workflows_dir.glob("*ai-backend*"))
    )
    assert candidates, "No maturin CI workflow found — cannot check platform coverage."

    for wf_path in candidates:
        raw = wf_path.read_text(encoding="utf-8")
        parsed = cast(dict[str, Any], yaml.safe_load(raw))
        if wf_path.name == AI_BACKEND_WORKFLOW_NAME:
            build = parsed["jobs"]["build-wheels"]
            assert build["runs-on"] == LINUX_X64_RUNNER
            on_block = _workflow_triggers(parsed)
            dispatch = on_block.get("workflow_dispatch") or {}
            assert "publish" not in (dispatch.get("inputs") or {})
            continue

        content = wf_path.read_text(encoding="utf-8").lower()
        assert "windows" in content, f"{wf_path.name}: missing Windows runner"
        assert "ubuntu" in content or "linux" in content, (
            f"{wf_path.name}: missing Ubuntu/Linux runner"
        )
        assert "macos" in content or "mac" in content, (
            f"{wf_path.name}: missing macOS runner"
        )


@pytest.mark.unit
def test_maturin_ci_covers_python_versions():
    """Maturin CI must hard-gate supported fleet versions and document 3.13 gaps."""
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    candidates = (
        list(workflows_dir.glob("*maturin*"))
        + list(workflows_dir.glob("*ai_backend*"))
        + list(workflows_dir.glob("*ai-backend*"))
    )
    assert candidates, (
        "No maturin CI workflow found — cannot check Python version coverage."
    )

    fleet_toolcache_limited = {
        "maturin-data-processor-core.yml",
        "maturin-file-watcher.yml",
        "maturin-movement-optimizer.yml",
        "maturin-pendulum-core.yml",
    }
    for wf_path in candidates:
        content = wf_path.read_text(encoding="utf-8")
        for version in ["3.10", "3.11", "3.12"]:
            assert version in content, f"Python {version} not listed in {wf_path.name}"
        if wf_path.name in fleet_toolcache_limited:
            assert "3.13" in content, (
                f"{wf_path.name}: must document why Python 3.13 is not hard-gated"
            )
            assert "toolcache" in content.lower(), (
                f"{wf_path.name}: Python 3.13 deferral must cite runner "
                "toolcache limits"
            )
            continue
        assert "3.13" in content, f"Python 3.13 not listed in {wf_path.name}"


@pytest.mark.unit
def test_ort_dylib_documented_in_claude_md():
    """CLAUDE.md must document ORT_DYLIB_PATH for local-embeddings consumers."""
    claude_md = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "ORT_DYLIB_PATH" in claude_md, (
        "CLAUDE.md does not mention ORT_DYLIB_PATH. "
        "Add a section describing how to point ort at the system ONNX Runtime library."
    )


@pytest.mark.unit
def test_ai_backend_cargo_toml_declares_python_feature():
    """ai_backend Cargo.toml must declare a 'python' feature gating PyO3 bindings."""
    crate_toml = (REPO_ROOT / "rust_core" / "ai_backend" / "Cargo.toml").read_text(
        encoding="utf-8"
    )
    assert "python" in crate_toml, (
        "rust_core/ai_backend/Cargo.toml does not declare a 'python' feature. "
        "Maturin needs this feature to activate pyo3/extension-module linkage."
    )


@pytest.mark.unit
def test_ai_backend_cargo_toml_declares_local_embeddings_feature():
    """ai_backend Cargo.toml must declare a 'local-embeddings' feature."""
    crate_toml = (REPO_ROOT / "rust_core" / "ai_backend" / "Cargo.toml").read_text(
        encoding="utf-8"
    )
    assert "local-embeddings" in crate_toml, (
        "rust_core/ai_backend/Cargo.toml does not declare 'local-embeddings' feature."
    )


@pytest.mark.unit
def test_maturin_workflow_references_maturin_action_or_command():
    """CI workflow must actually invoke maturin (action or CLI command)."""
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    candidates = (
        list(workflows_dir.glob("*maturin*"))
        + list(workflows_dir.glob("*ai_backend*"))
        + list(workflows_dir.glob("*ai-backend*"))
    )
    assert candidates, "No maturin CI workflow found."

    for wf_path in candidates:
        content = wf_path.read_text(encoding="utf-8").lower()
        assert "maturin" in content, (
            f"{wf_path.name}: the workflow does not reference 'maturin' — "
            "it must call maturin build or use PyO3/maturin-action."
        )


@pytest.mark.unit
def test_cli_subprocess_runner_strenum_compatible_with_python310() -> None:
    """Maturin 3.10 smoke imports adapters.__init__ then the runner facade.

    The split (#3271) moved PromptDelivery/prepare_argv_and_prompt into
    cli_prompt_delivery, which reaches StrEnum through the compatibility
    shim; the runner must stay importable on the pre-3.11 branch and keep
    re-exporting those caller names.
    """
    report = _run_str_enum_compat_child(
        chain=_RUNNER_FACADE_CHAIN,
        enums=_RUNNER_FACADE_STR_ENUMS,
        facade_reexports=_RUNNER_FACADE_REEXPORTS,
    )
    assert report["backport"] == "shared.python.compatibility"
    assert (
        report["enum_bases"][
            "shared.python.ai.adapters.cli_prompt_delivery.PromptDelivery"
        ]
        == "shared.python.compatibility.StrEnum"
    )
    assert report["facade"] == [
        "shared.python.ai.adapters.cli_subprocess_runner.PromptDelivery",
        "shared.python.ai.adapters.cli_subprocess_runner.prepare_argv_and_prompt",
    ]


@pytest.mark.unit
def test_lifecycle_strenum_compatible_with_python310() -> None:
    """Rust-path Maturin 3.10 smoke imports lifecycle via cli_turn_lifecycle."""
    lifecycle_path = REPO_ROOT / "src/shared/python/lifecycle.py"
    source = lifecycle_path.read_text(encoding="utf-8")
    assert "shared.python.compatibility import StrEnum" in source
    assert not re.search(r"^from enum import StrEnum\s*$", source, re.MULTILINE)


@pytest.mark.unit
def test_summary_reports_native_windows_macos_as_open_blockers() -> None:
    """Summary renders missing native wheels as OPEN, never a job result (#5684)."""
    summary_job = _workflow()["jobs"]["summary"]
    report = _step(summary_job, "Report results")["run"]

    assert "--render-summary" in report
    assert "qualify_ai_backend_wheel.py" in report
    for platform_label in ("Native Windows", "Native macOS"):
        assert platform_label not in report
    assert "QUALIFIED" not in report
    assert summary_job["needs"] == ["build-wheels", "linux-wheel-qualify"]

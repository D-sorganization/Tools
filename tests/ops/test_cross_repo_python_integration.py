from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = (
    REPO_ROOT / ".github" / "workflows" / "cross-repo-python-integration.yml"
)
CONSUMER_REPOS = {
    "D-sorganization/Gasification_Model",
    "D-sorganization/UpstreamDrift",
}

REQUIRED_SPARSE_PATHS = {
    "D-sorganization/Gasification_Model": {
        "src",
        "tests/shared_contracts",
    },
    "D-sorganization/UpstreamDrift": {
        # UpstreamDrift moved its consumed packages under src/shared/python, so
        # this is the narrow root that carries them. Deliberately NOT bare `src`
        # -- see the assertions in the test below.
        "README.md",
        "build_hooks.py",
        "launch_golf_suite.py",
        "launch_upstream_drift.py",
        "pyproject.toml",
        "scripts",
        "src/__init__.py",
        "src/bunkershot3d",
        "src/config",
        "src/engines/__init__.py",
        "src/engines/pendulum_models/python/__init__.py",
        "src/engines/pendulum_models/python/double_pendulum_model",
        "src/launchers",
        "src/motion_capture",
        "src/shared",
        "tests/conftest.py",
        "tests/helpers",
        "tests/shared_contracts",
        "tests/support",
    },
}


def _workflow() -> dict[str, object]:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _consumer_matrix() -> list[dict[str, Any]]:
    """Return the downstream-consumer-contracts matrix legs."""
    workflow = cast("dict[str, Any]", _workflow())
    return cast(
        "list[dict[str, Any]]",
        workflow["jobs"]["downstream-consumer-contracts"]["strategy"]["matrix"][
            "downstream"
        ],
    )


def test_downstream_checkout_is_shallow_and_uses_matrix_sparse_scope() -> None:
    workflow = _workflow()
    steps = workflow["jobs"]["downstream-consumer-contracts"]["steps"]
    checkout = next(
        step
        for step in steps
        if step.get("name") == "Checkout ${{ matrix.downstream.repo }}"
    )

    assert checkout["with"]["fetch-depth"] == 1
    assert (
        checkout["with"]["sparse-checkout"]
        == "${{ matrix.downstream.sparse_checkout }}"
    )


def test_each_downstream_declares_its_required_sparse_scope() -> None:
    workflow = _workflow()
    downstreams = workflow["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]

    actual = {
        downstream["repo"]: set(downstream["sparse_checkout"].splitlines())
        for downstream in downstreams
    }

    assert actual == REQUIRED_SPARSE_PATHS
    upstream_scope = actual["D-sorganization/UpstreamDrift"]
    assert "src" not in upstream_scope
    assert "ui" not in upstream_scope


def test_upstream_scope_includes_every_imported_contract_package_root() -> None:
    workflow = _workflow()
    downstreams = workflow["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]
    upstream = next(
        downstream
        for downstream in downstreams
        if downstream["repo"] == "D-sorganization/UpstreamDrift"
    )

    scope = set(upstream["sparse_checkout"].splitlines())
    # The shared provider gateway imports UpstreamDrift's simulation-backend
    # package, whose wrench contract resolves bunkershot3d.postproc. Sparse
    # checkout must preserve all three import roots without pulling all of `src`.
    assert {
        "src/shared",
        "src/__init__.py",
        "src/bunkershot3d",
        "src/engines/__init__.py",
        "src/engines/pendulum_models/python/__init__.py",
        "src/engines/pendulum_models/python/double_pendulum_model",
    } <= scope


def test_upstream_scope_covers_cross_engine_parity_import_chain() -> None:
    """Tools #6375: UD#16683 made the physics package eagerly import its cross-engine
    parity contract, whose src roots must be checked out or collection aborts with
    ModuleNotFoundError: No module named 'src.config'."""
    workflow = _workflow()
    downstreams = workflow["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]
    upstream = next(
        downstream
        for downstream in downstreams
        if downstream["repo"] == "D-sorganization/UpstreamDrift"
    )

    scope = set(upstream["sparse_checkout"].splitlines())
    assert {"src/config", "src/launchers", "src/motion_capture"} <= scope


def test_upstream_install_uses_current_tools_without_repackaging_pinned_snapshot() -> (
    None
):
    workflow = _workflow()
    downstreams = workflow["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]
    upstream = next(
        downstream
        for downstream in downstreams
        if downstream["repo"] == "D-sorganization/UpstreamDrift"
    )

    assert upstream["install"] == (
        'CI= SKIP_UI_BUILD=1 pip install -e ".[dev,gui-test]"'
    )


def test_upstream_consumer_contracts_run_serially() -> None:
    workflow = _workflow()
    downstreams = workflow["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]
    upstream = next(
        downstream
        for downstream in downstreams
        if downstream["repo"] == "D-sorganization/UpstreamDrift"
    )

    assert " -n 0 " in upstream["test_command"]


def test_downstream_checkout_keeps_sparse_checkout_authoritative() -> None:
    workflow = _workflow()
    steps = workflow["jobs"]["downstream-consumer-contracts"]["steps"]
    checkout = next(
        step
        for step in steps
        if step.get("name") == "Checkout ${{ matrix.downstream.repo }}"
    )

    assert checkout["with"]["sparse-checkout-cone-mode"] == (
        "${{ matrix.downstream.sparse_cone }}"
    )
    assert not checkout["with"].get("filter")


def test_sparse_mode_preserves_each_downstream_packaging_contract() -> None:
    workflow = _workflow()
    downstreams = workflow["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]
    by_repo = {item["repo"]: item for item in downstreams}

    assert by_repo["D-sorganization/Gasification_Model"]["sparse_cone"] is True
    upstream = by_repo["D-sorganization/UpstreamDrift"]
    assert upstream["sparse_cone"] is False
    assert "README.md" in upstream["sparse_checkout"].splitlines()
    assert "build_hooks.py" in upstream["sparse_checkout"].splitlines()
    assert "pyproject.toml" in upstream["sparse_checkout"].splitlines()


def test_cross_repo_job_uses_persistent_python_toolcache_and_cold_cache_budget() -> (
    None
):
    workflow = _workflow()
    job = workflow["jobs"]["downstream-consumer-contracts"]
    setup_step = next(
        step for step in job["steps"] if step.get("name") == "Set up Python"
    )

    assert int(job["timeout-minutes"]) >= 60
    cache_step = next(
        step
        for step in job["steps"]
        if step.get("name") == "Select persistent Python tool cache"
    )
    assert "AGENT_TOOLSDIRECTORY=$RUNNER_TOOL_CACHE" in cache_step["run"]
    assert "runner.temp" not in cache_step["run"]
    assert setup_step["with"] == {
        "python-version": "3.11",
        "cache": "pip",
    }
    assert "${{ runner.temp }}/_tool_cache" not in setup_step.get("env", {}).values()


def test_missing_downstream_suite_fails_instead_of_skipping() -> None:
    """Tools #4920: no consumer suite means a failed lane, never a green skip."""
    workflow = _workflow()
    job = workflow["jobs"]["downstream-consumer-contracts"]
    steps = job["steps"]
    checkout = next(
        step
        for step in steps
        if step.get("name") == "Checkout ${{ matrix.downstream.repo }}"
    )
    assert "continue-on-error" not in checkout
    require = next(
        step
        for step in steps
        if step.get("name") == "Require the downstream consumer-contract suite"
    )
    assert "exit 1" in require["run"]
    assert "tests/shared_contracts" in require["run"]
    names = {step.get("name") for step in steps}
    assert "Summary (suite missing)" not in names
    assert "Summary (skipped)" not in names


def test_downstream_checkout_authorizes_consumer_with_least_privilege() -> None:
    """Tools #5305: downstream consumer checkout must use least-privilege token."""
    workflow = _workflow()
    job = workflow["jobs"]["downstream-consumer-contracts"]
    downstreams = job["strategy"]["matrix"]["downstream"]
    for item in downstreams:
        assert item.get("name") == item["repo"].split("/")[-1]

    steps = job["steps"]
    creds_step = next(
        step for step in steps if step.get("name") == "Check Jules app credentials"
    )
    assert creds_step["id"] == "app-creds"
    assert creds_step["env"] == {
        "JULES_APP_ID": "${{ secrets.JULES_APP_ID }}",
        "JULES_APP_PRIVATE_KEY": "${{ secrets.JULES_APP_PRIVATE_KEY }}",
    }
    assert "configured=true" in creds_step["run"]

    token_step = next(
        step for step in steps if step.get("name") == "Generate consumer checkout token"
    )
    assert token_step["id"] == "consumer_token"
    assert token_step["if"] == "steps.app-creds.outputs.configured == 'true'"
    assert token_step["uses"] == "actions/create-github-app-token@v3"
    assert token_step["with"]["app-id"] == "${{ secrets.JULES_APP_ID }}"
    assert token_step["with"]["private-key"] == "${{ secrets.JULES_APP_PRIVATE_KEY }}"
    assert token_step["with"]["owner"] == "${{ github.repository_owner }}"
    assert token_step["with"]["repositories"] == "${{ matrix.downstream.name }}"

    checkout_step = next(
        step
        for step in steps
        if step.get("name") == "Checkout ${{ matrix.downstream.repo }}"
    )
    assert checkout_step["with"]["token"] == (
        "${{ steps.app-creds.outputs.configured == 'true' && "
        "steps.consumer_token.outputs.token || "
        "secrets.RUNNER_CHECK_TOKEN || "
        "github.token }}"
    )
    assert "continue-on-error" not in checkout_step


def test_prepare_workspace_never_shadows_real_contracts_module() -> None:
    """An empty downstream contracts.py shadows Tools' real module.

    Downstream ``src`` precedes Tools on sys.path during consumer tests, so
    ``touch src/shared/python/contracts.py`` binds ``shared.python.contracts``
    to an empty module and every ``from shared.python.contracts import
    StateError`` in the Tools import chain (chat/sidekick) fails with
    ImportError. The prepare step must instead link the real Tools
    contracts.py (removing the stub alone breaks resolution entirely, since
    the downstream ``shared.python`` package __path__ is downstream-only).
    """
    workflow: dict[str, Any] = _workflow()
    steps = workflow["jobs"]["downstream-consumer-contracts"]["steps"]
    prepare = next(
        step
        for step in steps
        if step.get("name") == "Prepare Tools workspace for downstream tests"
    )
    run = prepare["run"]

    assert "touch src/shared/python/contracts.py" not in run
    for stub in (
        "src/shared/python/contracts.py",
        "vendor/ud-tools/src/shared/python/contracts.py",
    ):
        assert stub in run
    assert "${{ github.workspace }}/src/shared/python/contracts.py" in run
    # Tools #6539: the linking is delegated to the shared, digest-verified
    # injection helper instead of an open-coded `ln -sfn` loop, so a host that
    # refuses symlinks falls back to a verified copy rather than silently
    # leaving an empty stub in place.
    assert "scripts/ci/inject_downstream_module.py" in run
    assert "--requires StateError" in run
    # The only remaining `ln -sfn` is the Tools repository symlink itself.
    assert run.count("ln -sfn") == 1


def _steps(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    return workflow["jobs"]["downstream-consumer-contracts"]["steps"]


def _step_index(steps: list[dict[str, Any]], name: str) -> int:
    return next(i for i, step in enumerate(steps) if step.get("name") == name)


def test_pristine_ud_install_precedes_candidate_overlay() -> None:
    """Tools #6557: no vendor mutation before the clean editable install.

    UpstreamDrift's build hook rejects a dirty pinned vendor tree during
    metadata generation, so Prepare (which injects into vendor/ud-tools)
    must run only after the pristine ``pip install -e`` completes.
    """
    steps = _steps(_workflow())
    install = _step_index(steps, "Install downstream dependencies")
    prepare = _step_index(steps, "Prepare Tools workspace for downstream tests")
    assert install < prepare
    for step in steps[:install]:
        run = str(step.get("run", ""))
        assert "inject_downstream_module.py" not in run, step.get("name")
        assert "vendor/ud-tools/src" not in run, step.get("name")


def test_pristine_vendor_assertion_precedes_install() -> None:
    """Tools #6557: clean scoped status plus gitlink/HEAD equality gate."""
    steps = _steps(_workflow())
    install = _step_index(steps, "Install downstream dependencies")
    step = next(
        s
        for s in steps[:install]
        if s.get("name") == "Assert pristine pinned Tools vendor checkout"
    )
    assert "UpstreamDrift" in str(step.get("if", ""))
    run = step["run"]
    assert "status --porcelain=v1" in run
    assert "--untracked-files=all" in run
    assert "src/shared" in run
    assert "ls-tree" in run
    assert "rev-parse HEAD" in run
    assert "exit 1" in run


def test_vendor_pin_is_restored_before_the_pristine_gate() -> None:
    """Tools #6557: the reused workspace must start from the pin's own bytes.

    ``git submodule update --init`` leaves tracked files alone when the
    submodule already sits at the recorded gitlink, so the previous run's
    in-place candidate overlay survives into the next run. Without restoring
    the pin first, the pristine gate fails on every run after the first (and
    UpstreamDrift's editable metadata generation sees the same dirty tree this
    change exists to avoid).
    """
    steps = _steps(_workflow())
    init = _step_index(steps, "Initialize downstream vendor pins (UpstreamDrift)")
    assert init < _step_index(steps, "Assert pristine pinned Tools vendor checkout")
    run = str(steps[init]["run"])
    assert "submodule update --init" in run
    assert "reset --hard" in run
    assert "clean -ffdx" in run
    assert run.index("submodule update --init") < run.index("reset --hard")


def test_candidate_import_proof_precedes_downstream_tests() -> None:
    """Tools #6557: prove consumer-path and pinned-root imports before pytest."""
    steps = _steps(_workflow())
    prepare = _step_index(steps, "Prepare Tools workspace for downstream tests")
    verify = _step_index(steps, "Verify candidate Tools import")
    run_tests = _step_index(steps, "Run downstream consumer contracts")
    restore = _step_index(steps, "Restore pinned Tools vendor checkout")
    assert prepare < verify < run_tests < restore
    step = steps[verify]
    assert step.get("id") == "candidate_import"
    run = step["run"]
    for token in (
        "scripts/ci/inject_downstream_module.py",
        "prove-import",
        "shared.python.contracts",
        "src.shared.python.contracts",
        "vendor/ud-tools/src",
        "vendor/ud-tools/src/shared/python",
        "--requires StateError",
    ):
        assert token in run
    assert "continue-on-error" not in steps[run_tests]
    assert "steps.candidate_import.outcome == 'success'" in str(steps[run_tests]["if"])
    restore_step = steps[restore]
    assert "always()" in str(restore_step["if"])
    assert "UpstreamDrift" in str(restore_step["if"])
    assert "reset --hard" in str(restore_step["run"])
    assert "clean -ffdx" in str(restore_step["run"])


def test_both_downstream_suites_execute_not_skip() -> None:
    """Tools #6557: both consumers keep a required pytest contracts suite."""
    workflow = _workflow()
    downstreams = workflow["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]
    assert {item["repo"] for item in downstreams} == CONSUMER_REPOS
    for item in downstreams:
        assert "pytest" in item["test_command"]
        assert "tests/shared_contracts" in item["test_command"]


def test_gasification_test_command_disables_nested_xvfb() -> None:
    downstreams = _consumer_matrix()
    gasification = next(
        item
        for item in downstreams
        if item["repo"] == "D-sorganization/Gasification_Model"
    )
    cmd = gasification["test_command"]
    assert "-p no:xvfb" in cmd
    assert cmd.startswith("xvfb-run")


def test_every_xvfb_wrapped_consumer_command_disables_nested_xvfb() -> None:
    """Tools #6539: no consumer leg may start a second X server inside xvfb-run.

    ``xvfb-run`` already exports ``DISPLAY`` for the leg, but pytest-xvfb is
    pulled in by the downstream dev extra and, unless disabled, its
    ``pytest_configure`` hook launches *another* Xvfb child. On the fleet that
    nested server never answers on its display fd, so the leg dies during
    configuration before a single contract test runs (INTERNALERROR
    ``pyvirtualdisplay.abstractdisplay.XStartTimeoutError``, run 51804170418 /
    job 160162709583 on main). Gasification_Model was protected in #5305; the
    invariant belongs on every leg, so a new downstream inherits it.
    """
    downstreams = _consumer_matrix()
    commands = {item["repo"]: item["test_command"] for item in downstreams}

    assert set(commands) == CONSUMER_REPOS
    for repo, cmd in commands.items():
        wrapper, _, invocation = cmd.partition("pytest")
        assert invocation, repo
        if "xvfb-run" not in wrapper:
            continue
        assert "-p no:xvfb" in invocation, f"{repo} starts a nested X server"

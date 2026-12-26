"""Guards the cross-repo consumer lane against shadowed injected modules.

Refs Tools #6539: the ``downstream-consumer-contracts`` job injects Tools
source into a downstream checkout. When preparation created an empty
``src/shared/python/contracts.py`` there, Python bound that empty module
(downstream ``src`` precedes Tools on ``sys.path``) and every
``from shared.python.contracts import StateError`` failed. The injection helper
is the single mechanism the job may use, and the verification step must
recompute the resolution rather than trust the preparation step.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci.inject_downstream_module import (
    COPIED,
    EMPTY_SOURCE,
    LINKED,
    MECHANISM_FAILED,
    MISSING_SOURCE,
    MODULE_NOT_FOUND,
    PARENT_MISSING,
    PRESERVED,
    SHADOW_CONTENT_MISMATCH,
    SHADOW_DANGLING,
    SHADOW_EMPTY,
    SHADOW_MISSING_NAME,
    SHADOW_WRONG_TARGET,
    SOURCE_MISSING_NAME,
    InjectionError,
    inject_module,
    main,
    verify_resolution,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = (
    REPO_ROOT / ".github" / "workflows" / "cross-repo-python-integration.yml"
)
CONTRACTS_RELATIVE = "shared/python/contracts.py"
STATE_ERROR_SOURCE = "class StateError(RuntimeError):\n    pass\n"
REQUIRES = ("StateError",)


def _workflow() -> dict[str, Any]:
    loaded = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("workflow YAML must be a mapping")
    return loaded


def _steps() -> list[dict[str, Any]]:
    jobs = _workflow()["jobs"]
    if not isinstance(jobs, dict):
        raise TypeError("workflow jobs must be a mapping")
    job = jobs["downstream-consumer-contracts"]
    if not isinstance(job, dict):
        raise TypeError("downstream-consumer-contracts must be a mapping")
    steps = job["steps"]
    if not isinstance(steps, list):
        raise TypeError("downstream-consumer-contracts steps must be a list")
    return steps


def _step(name: str) -> dict[str, Any]:
    return next(step for step in _steps() if step.get("name") == name)


def _index(name: str) -> int:
    return [step.get("name") for step in _steps()].index(name)


def _refuses(code: str, call: Callable[[], object]) -> None:
    with pytest.raises(InjectionError) as caught:
        call()
    assert caught.value.code == code


@pytest.fixture
def tools_root(tmp_path: Path) -> Path:
    root = tmp_path / "Tools"
    (root / "src" / Path(CONTRACTS_RELATIVE).parent).mkdir(parents=True)
    module = root / "src" / CONTRACTS_RELATIVE
    module.write_text(STATE_ERROR_SOURCE, encoding="utf-8")
    return root


@pytest.fixture
def downstream(tmp_path: Path) -> Path:
    root = tmp_path / "_downstream"
    (root / "src" / Path(CONTRACTS_RELATIVE).parent).mkdir(parents=True)
    return root


def _source(tools_root: Path) -> Path:
    return tools_root / "src" / CONTRACTS_RELATIVE


def _stub(downstream: Path, text: str) -> Path:
    destination = downstream / "src" / CONTRACTS_RELATIVE
    destination.write_text(text, encoding="utf-8")
    return destination


def _inject(tools_root: Path, destination: Path) -> Any:
    return inject_module(_source(tools_root), destination, requires=REQUIRES)


def _verify(tools_root: Path, *roots: Path) -> Any:
    return verify_resolution(
        _source(tools_root),
        roots=roots,
        relative=CONTRACTS_RELATIVE,
        requires=REQUIRES,
    )


def test_injection_binds_the_real_module_content(
    tools_root: Path, downstream: Path
) -> None:
    destination = _stub(downstream, "")
    record = _inject(tools_root, destination)
    assert record.mode in (LINKED, COPIED)
    assert destination.read_text(encoding="utf-8") == STATE_ERROR_SOURCE
    assert record.source_sha256 == record.destination_sha256


def test_nonempty_downstream_module_is_never_overwritten(
    tools_root: Path, downstream: Path
) -> None:
    destination = _stub(downstream, f"{STATE_ERROR_SOURCE}# downstream's own\n")
    record = _inject(tools_root, destination)
    assert record.mode == PRESERVED
    assert "downstream's own" in destination.read_text(encoding="utf-8")


def test_empty_source_keeps_the_destination_untouched(
    tools_root: Path, downstream: Path
) -> None:
    source = _source(tools_root)
    source.write_text("", encoding="utf-8")
    destination = _stub(downstream, "original\n")
    _refuses(EMPTY_SOURCE, lambda: _inject(tools_root, destination))
    assert destination.read_text(encoding="utf-8") == "original\n"


def test_source_without_required_name_raises_before_any_write(
    tools_root: Path, downstream: Path
) -> None:
    source = _source(tools_root)
    source.write_text("OTHER = 1\n", encoding="utf-8")
    destination = downstream / "src" / CONTRACTS_RELATIVE
    _refuses(SOURCE_MISSING_NAME, lambda: _inject(tools_root, destination))
    assert not destination.exists()


def test_missing_source_raises_named_error(tools_root: Path, downstream: Path) -> None:
    destination = downstream / "src" / CONTRACTS_RELATIVE
    absent = tools_root / "src" / "nowhere.py"
    _refuses(MISSING_SOURCE, lambda: inject_module(absent, destination, REQUIRES))


def test_missing_destination_parent_raises_instead_of_mkdir(
    tools_root: Path, downstream: Path
) -> None:
    vendor = downstream / "vendor" / CONTRACTS_RELATIVE
    _refuses(PARENT_MISSING, lambda: _inject(tools_root, vendor))
    assert not (downstream / "vendor").exists()


def test_link_failure_falls_back_to_verified_copy(
    tools_root: Path, downstream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse_symlink(*args: object, **kwargs: object) -> None:
        raise OSError(17, "Symlink creation unsupported on this host")

    monkeypatch.setattr("os.symlink", refuse_symlink)
    destination = _stub(downstream, "")
    record = _inject(tools_root, destination)
    assert record.mode == COPIED
    assert destination.read_text(encoding="utf-8") == STATE_ERROR_SOURCE
    assert not destination.is_symlink()


def test_both_mechanisms_fail_leaves_no_empty_placeholder(
    tools_root: Path, downstream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError(13, "host policy refuses writes")

    monkeypatch.setattr("os.symlink", refuse)
    monkeypatch.setattr("shutil.copyfile", refuse)
    destination = downstream / "src" / CONTRACTS_RELATIVE
    _refuses(MECHANISM_FAILED, lambda: _inject(tools_root, destination))
    assert not destination.exists()
    assert not list(destination.parent.glob("*.inject-*"))


def test_resolution_reports_the_empty_shadow_that_broke_the_lane(
    tools_root: Path, downstream: Path
) -> None:
    _stub(downstream, "")
    _refuses(SHADOW_EMPTY, lambda: _verify(tools_root, downstream / "src"))


def test_verified_injection_resolves_under_downstream_first_path(
    tools_root: Path, downstream: Path
) -> None:
    destination = _stub(downstream, "")
    _inject(tools_root, destination)
    record = _verify(tools_root, downstream / "src", tools_root / "src")
    assert record.resolved_sha256 == record.source_sha256
    assert Path(record.resolved_path) == destination
    assert record.defines == REQUIRES


def test_stale_shadow_without_the_name_is_a_named_failure(
    tools_root: Path, downstream: Path
) -> None:
    _stub(downstream, "class OlderError(RuntimeError):\n    pass\n")
    _refuses(SHADOW_MISSING_NAME, lambda: _verify(tools_root, downstream / "src"))


def _link(target: Path, destination: Path) -> Path:
    try:
        destination.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable on this host: {exc}")
    return destination


def test_wrong_module_defining_required_name_fails_closed(
    tools_root: Path, downstream: Path
) -> None:
    """A different module that merely binds StateError is not the Tools source."""
    _stub(downstream, "StateError = None\n")
    _refuses(
        SHADOW_CONTENT_MISMATCH,
        lambda: _verify(tools_root, downstream / "src", tools_root / "src"),
    )


def test_stale_link_defining_required_name_fails_closed(
    tools_root: Path, downstream: Path, tmp_path: Path
) -> None:
    stale = tmp_path / "stale_contracts.py"
    stale.write_text(f"{STATE_ERROR_SOURCE}# stale\n", encoding="utf-8")
    _link(stale, downstream / "src" / CONTRACTS_RELATIVE)
    _refuses(
        SHADOW_WRONG_TARGET,
        lambda: _verify(tools_root, downstream / "src", tools_root / "src"),
    )


def test_different_checkout_link_fails_closed(
    tools_root: Path, downstream: Path, tmp_path: Path
) -> None:
    other = tmp_path / "OtherCheckout" / "src" / CONTRACTS_RELATIVE
    other.parent.mkdir(parents=True)
    other.write_text(STATE_ERROR_SOURCE, encoding="utf-8")
    _link(other, downstream / "src" / CONTRACTS_RELATIVE)
    _refuses(
        SHADOW_WRONG_TARGET,
        lambda: _verify(tools_root, downstream / "src", tools_root / "src"),
    )


def test_dangling_link_fails_closed_instead_of_falling_through(
    tools_root: Path, downstream: Path, tmp_path: Path
) -> None:
    _link(tmp_path / "missing_contracts.py", downstream / "src" / CONTRACTS_RELATIVE)
    _refuses(
        SHADOW_DANGLING,
        lambda: _verify(tools_root, downstream / "src", tools_root / "src"),
    )


def test_unfindable_module_is_reported(tools_root: Path, downstream: Path) -> None:
    _refuses(MODULE_NOT_FOUND, lambda: _verify(tools_root, downstream / "nope"))


def test_cli_inject_then_verify_exit_zero(
    tools_root: Path, downstream: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = downstream / "src" / CONTRACTS_RELATIVE
    inject_args = [
        "inject",
        "--source",
        str(_source(tools_root)),
        "--destination",
        str(destination),
        "--requires",
        "StateError",
    ]
    verify_args = [
        "verify",
        "--source",
        str(_source(tools_root)),
        "--root",
        str(downstream / "src"),
        "--root",
        str(tools_root / "src"),
        "--relative",
        CONTRACTS_RELATIVE,
        "--requires",
        "StateError",
    ]
    assert main(inject_args) == 0
    assert main(verify_args) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["passed"] is True


def test_cli_reports_a_finding_and_exits_nonzero(
    tools_root: Path, downstream: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub(downstream, "")
    code = main(
        [
            "verify",
            "--source",
            str(_source(tools_root)),
            "--root",
            str(downstream / "src"),
            "--relative",
            CONTRACTS_RELATIVE,
            "--requires",
            "StateError",
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    assert code == 1
    assert printed["code"] == SHADOW_EMPTY
    assert printed["passed"] is False


def _verify_override(tools_root: Path, *roots: Path) -> Any:
    return verify_resolution(
        _source(tools_root),
        roots=roots,
        relative=CONTRACTS_RELATIVE,
        requires=REQUIRES,
        allow_downstream_override=True,
    )


def test_replace_binds_stale_vendor_pin_to_the_pr_source(
    tools_root: Path, downstream: Path
) -> None:
    """A pinned submodule copy at the vendor destination must be replaced."""
    vendor_root = downstream / "vendor" / "ud-tools" / "src"
    destination = vendor_root / CONTRACTS_RELATIVE
    destination.parent.mkdir(parents=True)
    destination.write_text(
        f"{STATE_ERROR_SOURCE}# pinned stale copy\n", encoding="utf-8"
    )
    record = inject_module(
        _source(tools_root), destination, requires=REQUIRES, replace=True
    )
    assert record.mode in (LINKED, COPIED)
    assert destination.read_text(encoding="utf-8") == STATE_ERROR_SOURCE
    resolved = _verify(tools_root, vendor_root)
    assert resolved.matches_source is True


def test_without_replace_stale_vendor_pin_stays_preserved(
    tools_root: Path, downstream: Path
) -> None:
    vendor_root = downstream / "vendor" / "ud-tools" / "src"
    destination = vendor_root / CONTRACTS_RELATIVE
    destination.parent.mkdir(parents=True)
    destination.write_text(
        f"{STATE_ERROR_SOURCE}# pinned stale copy\n", encoding="utf-8"
    )
    record = _inject(tools_root, destination)
    assert record.mode == PRESERVED
    assert "pinned stale" in destination.read_text(encoding="utf-8")


def test_override_admits_differing_file_defining_required_name(
    tools_root: Path, downstream: Path
) -> None:
    _stub(downstream, f"{STATE_ERROR_SOURCE}# downstream override\n")
    record = _verify_override(tools_root, downstream / "src")
    assert record.matches_source is False
    assert record.defines == REQUIRES


def test_override_still_rejects_file_missing_required_name(
    tools_root: Path, downstream: Path
) -> None:
    _stub(downstream, "class OlderError(RuntimeError):\n    pass\n")
    _refuses(
        SHADOW_MISSING_NAME, lambda: _verify_override(tools_root, downstream / "src")
    )


def test_override_still_rejects_empty_file(tools_root: Path, downstream: Path) -> None:
    _stub(downstream, "")
    _refuses(SHADOW_EMPTY, lambda: _verify_override(tools_root, downstream / "src"))


def test_override_still_rejects_wrong_target_link(
    tools_root: Path, downstream: Path, tmp_path: Path
) -> None:
    stale = tmp_path / "stale_contracts.py"
    stale.write_text(STATE_ERROR_SOURCE, encoding="utf-8")
    _link(stale, downstream / "src" / CONTRACTS_RELATIVE)
    _refuses(
        SHADOW_WRONG_TARGET,
        lambda: _verify_override(tools_root, downstream / "src", tools_root / "src"),
    )


def test_override_still_rejects_dangling_link(
    tools_root: Path, downstream: Path, tmp_path: Path
) -> None:
    _link(tmp_path / "missing_contracts.py", downstream / "src" / CONTRACTS_RELATIVE)
    _refuses(
        SHADOW_DANGLING,
        lambda: _verify_override(tools_root, downstream / "src", tools_root / "src"),
    )


def test_cli_override_flag_admits_differing_downstream_file(
    tools_root: Path, downstream: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub(downstream, f"{STATE_ERROR_SOURCE}# downstream override\n")
    code = main(
        [
            "verify",
            "--source",
            str(_source(tools_root)),
            "--root",
            str(downstream / "src"),
            "--relative",
            CONTRACTS_RELATIVE,
            "--requires",
            "StateError",
            "--allow-downstream-override",
        ]
    )
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["passed"] is True
    assert printed["matches_source"] is False


def test_cli_replace_flag_binds_vendor_destination(
    tools_root: Path, downstream: Path
) -> None:
    vendor_root = downstream / "vendor" / "ud-tools" / "src"
    destination = vendor_root / CONTRACTS_RELATIVE
    destination.parent.mkdir(parents=True)
    destination.write_text(
        f"{STATE_ERROR_SOURCE}# pinned stale copy\n", encoding="utf-8"
    )
    code = main(
        [
            "inject",
            "--source",
            str(_source(tools_root)),
            "--destination",
            str(destination),
            "--requires",
            "StateError",
            "--replace",
        ]
    )
    assert code == 0
    assert destination.read_text(encoding="utf-8") == STATE_ERROR_SOURCE


def test_prepare_step_uses_the_shared_injection_helper() -> None:
    run = _step("Prepare Tools workspace for downstream tests")["run"]
    assert "touch src/shared/python/contracts.py" not in run
    assert "scripts/ci/inject_downstream_module.py" in run
    assert run.count("--destination") == 1
    assert "src/shared/python/contracts.py" in run
    # Tools #6557: the pinned vendor tree must stay pristine through the
    # downstream's editable install, so the candidate reaches it only in the
    # post-install overlay step.
    assert "--destination vendor/ud-tools/src/shared/python/contracts.py" not in run
    # DRY: the job must not open-code a linking mechanism for the stubs; the one
    # remaining `ln -sfn` is the Tools repository symlink itself.
    assert run.count("ln -sfn") == 1


def test_verification_step_is_required_and_precedes_the_install() -> None:
    verify = _step("Verify injected Tools modules resolve to the real source")
    assert "continue-on-error" not in verify
    assert verify["id"] == "injection"
    prepare = _index("Prepare Tools workspace for downstream tests")
    install = _index("Install downstream dependencies")
    assert prepare < _index(verify["name"]) < install
    run = verify["run"]
    assert "scripts/ci/inject_downstream_module.py" in run
    assert "--requires StateError" in run
    assert '--root "$injected_root"' in run
    assert "|| true" not in run
    assert "[ -d " not in run
    assert "[ -e " not in run
    assert '--root "${{ github.workspace }}/src"' not in run
    assert "if [ ! -d " in run


def test_workflow_override_and_replace_are_scoped() -> None:
    """Override only for UpstreamDrift ``src``; replace only for the vendor pin."""
    verify_run = _step("Verify injected Tools modules resolve to the real source")[
        "run"
    ]
    assert verify_run.count("--allow-downstream-override") == 1
    assert "D-sorganization/UpstreamDrift" in verify_run
    assert '"$injected_root" = "src"' in verify_run
    prepare_run = _step("Prepare Tools workspace for downstream tests")["run"]
    assert "--replace" not in prepare_run
    overlay_run = _step("Overlay the candidate Tools code on the pin")["run"]
    assert overlay_run.count("--replace") == 1
    after_vendor = overlay_run.split("vendor/ud-tools/src/shared/python/contracts.py")[
        1
    ]
    assert "--replace" in after_vendor


def test_consumer_run_step_cannot_pass_vacuously() -> None:
    run_step = _step("Run downstream consumer contracts")
    assert "continue-on-error" not in run_step
    assert "|| true" not in run_step["run"]
    assert "steps.injection.outcome == 'success'" in run_step["if"]


def test_each_consumer_command_keeps_the_suite_required() -> None:
    """Tools #6539: no downstream may skip its way to a green consumer lane.

    A matrix ``test_command`` that swallows pytest's exit status (``|| true``)
    or suppresses the zero-collection status (xdist's
    ``--suppress-no-test-exit-code``) turns an uncollected or skipped-away suite
    into a pass, which is the vacuous green #4920 removed for a missing suite.
    """
    downstreams = _workflow()["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]
    commands = {item["name"]: item["test_command"] for item in downstreams}

    assert set(commands) == {"Gasification_Model", "UpstreamDrift"}
    for name, command in commands.items():
        assert "|| true" not in command, name
        assert "suppress-no-test-exit-code" not in command, name
        assert not command.rstrip().endswith("; true"), name


def test_consumer_job_has_no_continue_on_error_anywhere() -> None:
    """Tools #6539: the consumer suite is required from checkout to report.

    A missing suite already fails the lane (#4920) and no command may swallow
    pytest's status, but one ``continue-on-error`` on any step (or on the job)
    would let a red contract run report green, which is the same vacuous pass
    the issue forbids.
    """
    job: dict[str, Any] = _workflow()["jobs"]["downstream-consumer-contracts"]

    assert "continue-on-error" not in job
    for step in _steps():
        assert "continue-on-error" not in step, step.get("name")

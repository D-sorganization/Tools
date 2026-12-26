"""Guards the pristine vendor install and candidate proof of Tools #6557.

The ``downstream-consumer-contracts`` UpstreamDrift leg dirtied its tracked
pinned ``vendor/ud-tools`` tree in the preparation step and only then ran
``pip install -e ".[dev,gui-test]"``. UpstreamDrift's build hook refuses a dirty
pin while it generates editable metadata, so the install died and the required
suite was skipped. The lane must install against the untouched pin, overlay the
candidate for the test stage alone, prove the candidate is what the interpreter
binds, and put the pin back in an ``always()`` step.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci.inject_downstream_module import (
    IMPORT_FAILED,
    ORIGIN_OUTSIDE_ROOT,
    PROVEN_MISSING_NAME,
    STALE_MODULE_RESOLVED,
    InjectionError,
    main,
    prove_import,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = (
    REPO_ROOT / ".github" / "workflows" / "cross-repo-python-integration.yml"
)
INJECTOR = "scripts/ci/inject_downstream_module.py"
CONTRACTS_RELATIVE = "shared/python/contracts.py"
VENDOR_DESTINATION = f"vendor/ud-tools/src/{CONTRACTS_RELATIVE}"
VENDOR_SCOPE = "vendor/ud-tools"
CANDIDATE_SOURCE = "class StateError(RuntimeError):\n    pass\n"
STALE_PIN_SOURCE = "class OlderError(RuntimeError):\n    pass\n"
OVERLAY_STEP = "Overlay the candidate Tools code on the pin"
PROVE_STEP = "Prove the candidate Tools module imports under the test path"


def _workflow() -> dict[str, Any]:
    loaded = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("workflow YAML must be a mapping")
    return loaded


def _steps() -> list[dict[str, Any]]:
    job = _workflow()["jobs"]["downstream-consumer-contracts"]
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


def _package_root(root: Path, text: str | None = CANDIDATE_SOURCE) -> Path:
    """Return an importable ``shared.python.contracts`` sys.path root."""
    module = root / CONTRACTS_RELATIVE
    module.parent.mkdir(parents=True, exist_ok=True)
    (root / "shared" / "__init__.py").write_text("", encoding="utf-8")
    (module.parent / "__init__.py").write_text("", encoding="utf-8")
    if text is not None:
        module.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def candidate(tmp_path: Path) -> Path:
    return _package_root(tmp_path / "Tools" / "src") / CONTRACTS_RELATIVE


@pytest.fixture
def pinned_pin(tmp_path: Path) -> Path:
    """A vendor pin root holding a stale copy of the module."""
    return _package_root(
        tmp_path / "_downstream" / VENDOR_SCOPE / "src", STALE_PIN_SOURCE
    )


# --------------------------------------------------------------------------
# prove: the candidate must be the module the interpreter actually binds
# --------------------------------------------------------------------------


def test_prove_binds_the_candidate_inside_the_root(candidate: Path) -> None:
    root = candidate.parents[2]

    record = prove_import(candidate, root, "shared.python.contracts", ("StateError",))

    assert Path(record.origin) == root / CONTRACTS_RELATIVE
    assert record.matches_candidate is True
    assert record.defines == ("StateError",)
    # Byte-code must not be written: a __pycache__ under the pin re-dirties the
    # tree the editable install has just validated.
    assert not (root / "shared" / "__pycache__").exists()


def test_prove_rejects_a_stale_pinned_copy(pinned_pin: Path, candidate: Path) -> None:
    _refuses(
        STALE_MODULE_RESOLVED,
        lambda: prove_import(
            candidate, pinned_pin, "shared.python.contracts", ("StateError",)
        ),
    )


def test_prove_admits_a_declared_downstream_override(
    tmp_path: Path, candidate: Path
) -> None:
    root = _package_root(tmp_path / "downstream_src", f"{CANDIDATE_SOURCE}# theirs\n")

    record = prove_import(
        candidate,
        root,
        "shared.python.contracts",
        ("StateError",),
        allow_downstream_override=True,
    )

    assert record.matches_candidate is False


def test_prove_rejects_an_override_that_lacks_the_required_name(
    tmp_path: Path, candidate: Path
) -> None:
    root = _package_root(tmp_path / "downstream_src", STALE_PIN_SOURCE)

    _refuses(
        PROVEN_MISSING_NAME,
        lambda: prove_import(
            candidate,
            root,
            "shared.python.contracts",
            ("StateError",),
            allow_downstream_override=True,
        ),
    )


def test_prove_rejects_a_module_bound_outside_the_root(
    tmp_path: Path, candidate: Path
) -> None:
    elsewhere = _package_root(tmp_path / "site_packages")
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    env: Mapping[str, str] = {"PYTHONPATH": str(elsewhere)}

    _refuses(
        ORIGIN_OUTSIDE_ROOT,
        lambda: prove_import(
            candidate,
            empty_root,
            "shared.python.contracts",
            ("StateError",),
            env=env,
        ),
    )


def test_prove_rejects_a_module_that_cannot_be_imported(
    tmp_path: Path, candidate: Path
) -> None:
    root = _package_root(tmp_path / "broken_src", "def broken(:\n    pass\n")

    _refuses(
        IMPORT_FAILED,
        lambda: prove_import(
            candidate, root, "shared.python.contracts", ("StateError",)
        ),
    )


def test_prove_accepts_a_symlink_bound_candidate(
    tmp_path: Path, candidate: Path
) -> None:
    """The injector links a pin destination to the candidate outside the root.

    Measured on the fleet (dispatch run 51876009294): resolving symlinks for the
    containment test rejected the Gasification_Model and vendor roots, because the
    link's target lives in the Tools workspace. Containment is lexical; the digest
    comparison is what proves the candidate.
    """
    root = _package_root(tmp_path / "_downstream" / VENDOR_SCOPE / "src", None)
    destination = root / CONTRACTS_RELATIVE
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.symlink_to(candidate)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable on this host: {exc}")

    record = prove_import(candidate, root, "shared.python.contracts", ("StateError",))

    assert record.matches_candidate is True
    assert Path(record.origin) == destination


def test_prove_accepts_a_relative_root(
    tmp_path: Path, candidate: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workflow passes "$proven_root" relative to the step's working directory."""
    root = _package_root(tmp_path / "_downstream" / "src")
    monkeypatch.chdir(tmp_path)

    record = prove_import(
        candidate,
        Path("_downstream") / "src",
        "shared.python.contracts",
        ("StateError",),
    )

    assert Path(record.origin) == root / CONTRACTS_RELATIVE
    assert record.matches_candidate is True


def test_cli_prove_reports_one_json_document(
    candidate: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "prove",
            "--candidate",
            str(candidate),
            "--root",
            str(candidate.parents[2]),
            "--module",
            "shared.python.contracts",
            "--requires",
            "StateError",
        ]
    )

    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["kind"] == "candidate_import"
    assert printed["passed"] is True
    assert printed["matches_candidate"] is True


def test_cli_prove_fails_closed_on_a_stale_pin(
    pinned_pin: Path, candidate: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "prove",
            "--candidate",
            str(candidate),
            "--root",
            str(pinned_pin),
            "--module",
            "shared.python.contracts",
            "--requires",
            "StateError",
        ]
    )

    assert code == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["passed"] is False
    assert printed["code"] == STALE_MODULE_RESOLVED


# --------------------------------------------------------------------------
# workflow shape: install the pin first, overlay only for the test stage
# --------------------------------------------------------------------------


def test_no_vendor_mutation_before_the_pristine_editable_install() -> None:
    install = _index("Install downstream dependencies")
    mutating = [
        step.get("name")
        for step in _steps()[:install]
        if step.get("run") and VENDOR_DESTINATION in step["run"]
    ]

    assert mutating == []
    assert VENDOR_DESTINATION in _step(OVERLAY_STEP)["run"]


def test_pristine_pin_assertion_proves_head_and_scoped_cleanliness() -> None:
    step = _step("Assert pristine pinned Tools vendor pin")

    assert step["id"] == "pristine_pin"
    assert "continue-on-error" not in step
    assert _index(step["name"]) < _index("Install downstream dependencies")
    run = step["run"]
    assert f"git ls-tree HEAD -- {VENDOR_SCOPE}" in run
    assert f"git -C {VENDOR_SCOPE} rev-parse HEAD" in run
    assert "--untracked-files=all" in run
    assert "exit 1" in run


def test_candidate_overlay_follows_the_install_and_is_restored() -> None:
    overlay = _step(OVERLAY_STEP)
    restore = _step("Restore the pinned Tools vendor tree")

    assert overlay["id"] == "candidate_overlay"
    assert _index("Install downstream dependencies") < _index(overlay["name"])
    assert INJECTOR in overlay["run"]
    assert "--replace" in overlay["run"]
    assert "always()" in restore["if"]
    assert "steps.candidate_overlay.outcome == 'success'" in restore["if"]
    assert f"git -C {VENDOR_SCOPE} checkout" in restore["run"]
    assert "--untracked-files=all" in restore["run"]
    assert "exit 1" in restore["run"]


def test_candidate_import_is_proved_before_the_suite_runs() -> None:
    prove = _step(PROVE_STEP)

    assert prove["id"] == "candidate_import"
    assert _index(prove["name"]) < _index("Run downstream consumer contracts")
    assert INJECTOR in prove["run"]
    assert "--module shared.python.contracts" in prove["run"]
    assert "--requires StateError" in prove["run"]
    assert "|| true" not in prove["run"]
    assert (
        "steps.candidate_import.outcome == 'success'"
        in _step("Run downstream consumer contracts")["if"]
    )


def test_proved_roots_cannot_pass_vacuously() -> None:
    """At least one root must be proven, and the UD leg must prove the pin root."""
    run = _step(PROVE_STEP)["run"]

    assert "proven=" in run
    assert "No candidate root was proven" in run
    assert (
        "declared candidate root $proven_root carries no shared/python package" in run
    )
    assert "matrix.downstream.repo" in run
    assert "D-sorganization/UpstreamDrift" in run
    assert "exit 1" in run


def test_vendor_pin_work_is_scoped_to_a_real_pin() -> None:
    """Gasification_Model has no pinned vendor tree, so it must not be given one.

    Measured on dispatch run 51878459599: creating ``vendor/ud-tools/src`` inside a
    consumer that has no pin yielded a *namespace* ``shared`` package, so the proof
    bound Tools' own module instead of the root it was told to prove, and the leg
    failed. Both the overlay and the proven-root list are gated on the pin checkout
    existing, the same predicate the pristine assertion uses.
    """
    overlay = _step(OVERLAY_STEP)["run"]
    prove = _step(PROVE_STEP)["run"]

    assert "if [ ! -e vendor/ud-tools/.git ]; then" in overlay
    assert "if [ -e vendor/ud-tools/.git ]; then" in prove
    assert 'candidate_roots="src"' in prove
    assert "for proven_root in $candidate_roots" in prove


def test_both_downstream_suites_stay_required_and_never_skip_green() -> None:
    downstreams = _workflow()["jobs"]["downstream-consumer-contracts"]["strategy"][
        "matrix"
    ]["downstream"]
    names = {item["name"] for item in downstreams}
    gate = _step("Require the downstream suite to have executed")

    assert names == {"Gasification_Model", "UpstreamDrift"}
    assert gate["id"] == "suite_executed"
    assert "steps.consumer_run.outcome != 'success'" in gate["if"]
    assert "always()" in gate["if"]
    assert "exit 1" in gate["run"]
    assert _step("Run downstream consumer contracts")["id"] == "consumer_run"


def test_pristine_install_keeps_the_existing_negative_controls() -> None:
    """Tools #6539 controls survive the reordering: verify before install, strict if."""
    verify = _step("Verify injected Tools modules resolve to the real source")

    assert verify["id"] == "injection"
    assert _index(verify["name"]) < _index("Install downstream dependencies")
    assert "--requires StateError" in verify["run"]
    assert "|| true" not in verify["run"]

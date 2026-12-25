"""Pre-push hook contracts for changed-file mypy checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import yaml

_DEFERRED_PHYSICS_TEST = (
    "src/shared/python/model_generation/tests/test_physics_validation.py"
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _pre_commit_config() -> dict[str, Any]:
    return cast(
        dict[str, Any],
        yaml.safe_load(
            (_REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
        ),
    )


def _mypy_hook() -> dict[str, Any]:
    for repo in _pre_commit_config()["repos"]:
        for hook in repo.get("hooks", []):
            if hook.get("id") == "mypy":
                return cast(dict[str, Any], hook)
    raise AssertionError("mypy pre-push hook is missing")


def _mypy_repo() -> dict[str, Any]:
    """Retrieve the pre-commit repo entry configuring the mypy hook.

    Preconditions:
        The repository root contains a valid `.pre-commit-config.yaml`.

    Postconditions:
        Returns the repository mapping containing the mypy hook.

    Raises:
        AssertionError: If no repo entry contains the mypy hook.
    """
    for repo in _pre_commit_config()["repos"]:
        for hook in repo.get("hooks", []):
            if hook.get("id") == "mypy":
                return cast(dict[str, Any], repo)
    raise AssertionError("mypy pre-push hook repository is missing")


def test_pre_push_mypy_is_changed_file_delta_scoped() -> None:
    """Pre-push mypy must scope to the merge-base diff, not the push range."""
    hook = _mypy_hook()

    assert hook["stages"] == ["pre-push"]
    assert "scripts.pre_pr" in hook["entry"]
    assert "--mypy-only" in hook["entry"]
    assert hook.get("pass_filenames") is False
    # The runner owns the flags; the hook must not reintroduce skip-mode.
    assert "--follow-imports=skip" not in hook["entry"]
    assert "--follow-imports=skip" not in hook.get("args", [])


def test_pre_push_mypy_runner_matches_ci_flags() -> None:
    """The shared runner invocation equals ci-standard.yml's Type Check step."""
    from scripts import pre_pr

    cmd = pre_pr._mypy_command(["src/example.py"], Path("."))
    joined = " ".join(cmd)
    assert "--follow-imports=silent" in joined
    assert f"--platform={pre_pr.CI_PLATFORM}" in joined
    assert "--ignore-missing-imports" in joined
    assert "--follow-imports=skip" not in joined


def test_pre_push_mypy_skips_deferred_model_generation_physics_test() -> None:
    """Skip the deferred model_generation physics test in pre-push mypy.

    That package's ledger ruling is deferred, so a mypy-only edit fails
    divergence-ledger-gate. The runner drops every /tests/ path from the delta
    scope (end to end in tests/scripts/test_pre_pr_mypy_delta.py), so main's
    grandfathered file is left alone.
    """
    from scripts import pre_pr

    assert pre_pr._is_test_path(_DEFERRED_PHYSICS_TEST)
    assert not pre_pr._is_test_path("src/shared/python/keepme.py")


def test_pre_push_mypy_version_meets_numpy_compat_floor() -> None:
    """Ensure the hook mypy is >=1.14.0 to support numpy 2.2+ stubs (#5223)."""
    repo = _mypy_repo()
    hook = _mypy_hook()
    assert repo.get("repo") == "local", "hook must use the repo's CI-parity runner"
    pins = [
        dep
        for dep in hook.get("additional_dependencies", [])
        if str(dep).startswith("mypy==")
    ]
    assert len(pins) == 1, f"exactly one mypy pin expected, got {pins}"
    version = tuple(int(part) for part in pins[0].split("==", 1)[1].split("."))
    assert version >= (1, 14), f"hook mypy must be >=1.14, got {pins[0]}"

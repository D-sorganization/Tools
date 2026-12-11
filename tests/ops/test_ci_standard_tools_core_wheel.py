from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
import yaml

from tests.rust_bindings import _tools_core_import as tools_core_import

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_STANDARD = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"
RUST_BINDING_CONTRACT = REPO_ROOT / "tests" / "rust_bindings" / "test_rust_bindings.py"


def _ci_standard_workflow() -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(CI_STANDARD.read_text(encoding="utf-8")))


def _step_by_name(steps: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(step for step in steps if step.get("name") == name)


def test_ci_tests_job_caches_builds_and_verifies_tools_core_required_lane() -> None:
    workflow = _ci_standard_workflow()
    tests_job = workflow["jobs"]["tests"]
    steps = tests_job["steps"]

    assert "3.11" in tests_job["strategy"]["matrix"]["python-version"]

    restore_step = _step_by_name(steps, "Restore cached tools_core wheel")
    decide_step = _step_by_name(
        steps, "Decide whether the tools_core wheel must be built"
    )
    build_step = _step_by_name(steps, "Build tools_core Rust wheel")
    save_step = _step_by_name(steps, "Save tools_core wheel to cache")
    verify_step = _step_by_name(steps, "Install and verify tools_core wheel")

    assert "matrix.python-version == '3.11'" in restore_step["if"]
    assert restore_step["uses"] == "actions/cache/restore@v6"
    assert restore_step["with"]["path"] == "dist/tools-core-wheels"
    assert "hashFiles(" in restore_step["with"]["key"]
    assert "need_build=true" in decide_step["run"]
    assert "need_build == 'true'" in build_step["if"]
    assert "python -m pip install maturin" in build_step["run"]
    assert "--no-cache-dir maturin" not in build_step["run"]
    assert "maturin build" in build_step["run"]
    assert "rust_core/tools-core/Cargo.toml" in build_step["run"]
    assert save_step["uses"] == "actions/cache/save@v6"
    assert save_step["continue-on-error"] is True
    assert save_step["with"]["key"] == restore_step["with"]["key"]
    assert "matrix.python-version == '3.11'" in verify_step["if"]
    assert "python -m pip install dist/tools-core-wheels/*.whl" in verify_step["run"]
    assert "import tools_core" in verify_step["run"]


def _hash_files_patterns(key: str) -> list[str]:
    """The quoted patterns inside the key's ``hashFiles(...)`` call."""
    inside = key.split("hashFiles(", 1)[1].split(")", 1)[0]
    return [part.strip().strip("'") for part in inside.split(",") if part.strip()]


def _tracked(pattern: str) -> list[str]:
    import shutil
    import subprocess

    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not available")
    listing = subprocess.run(
        [git, "ls-files", "--", f":(glob){pattern}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return [line for line in listing.stdout.splitlines() if line]


def _local_path_dependencies() -> list[Path]:
    """Crate directories that ``tools-core`` compiles into its wheel via ``path``."""
    import tomllib

    crate_dir = REPO_ROOT / "rust_core" / "tools-core"
    manifest = tomllib.loads((crate_dir / "Cargo.toml").read_text(encoding="utf-8"))
    dependencies: dict[str, Any] = dict(manifest.get("dependencies", {}))
    for target in manifest.get("target", {}).values():
        dependencies.update(target.get("dependencies", {}))
    return [
        (crate_dir / spec["path"]).resolve()
        for spec in dependencies.values()
        if isinstance(spec, dict) and "path" in spec
    ]


def test_tools_core_wheel_cache_key_hashes_every_local_path_dependency() -> None:
    """A math-primitives edit must force a cache miss.

    ``math-primitives`` is compiled into the tools_core wheel through a path
    dependency, so its manifest and sources are wheel inputs. Hashing only
    ``rust_core/tools-core`` kept the old key after a math-primitives edit and
    the required lane ran against a stale wheel.
    """
    steps = _ci_standard_workflow()["jobs"]["tests"]["steps"]
    patterns = _hash_files_patterns(
        _step_by_name(steps, "Restore cached tools_core wheel")["with"]["key"]
    )

    crates = _local_path_dependencies()
    assert crates
    for crate in crates:
        relative = crate.relative_to(REPO_ROOT).as_posix()
        assert f"{relative}/Cargo.toml" in patterns
        assert f"{relative}/src/**/*.rs" in patterns


def test_tools_core_wheel_cache_key_is_platform_abi_and_toolchain_specific() -> None:
    steps = _ci_standard_workflow()["jobs"]["tests"]["steps"]
    key = _step_by_name(steps, "Restore cached tools_core wheel")["with"]["key"]

    assert "${{ runner.os }}" in key
    assert "${{ runner.arch }}" in key
    assert "${{ matrix.python-version }}" in key
    assert "${{ steps.setup_python.outputs.python-version }}" in key
    assert "rust-toolchain.toml" in _hash_files_patterns(key)
    setup_python = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    )
    assert setup_python.get("id") == "setup_python"


def test_wheel_cache_fingerprint_pathspecs_cover_every_hashed_input() -> None:
    """The reuse check and the cache key must agree on what the wheel depends on."""
    from scripts import tools_core_wheel_cache

    steps = _ci_standard_workflow()["jobs"]["tests"]["steps"]
    patterns = _hash_files_patterns(
        _step_by_name(steps, "Restore cached tools_core wheel")["with"]["key"]
    )

    for pattern in patterns:
        prefix = pattern.split("*", 1)[0].rstrip("/")
        assert any(
            prefix == pathspec or prefix.startswith(f"{pathspec}/")
            for pathspec in tools_core_wheel_cache.INPUT_PATHSPECS
        ), pattern


def test_tools_core_wheel_cache_key_hashes_only_tracked_files() -> None:
    """A key input the build creates makes the save key differ from the restore key.

    Repository_Management#2894 measured 0 hits in 22 restores. The key hashed
    the root ``Cargo.lock``, which is git-ignored: it is absent when the cache
    is restored and written by the build before the cache is saved, so the two
    steps computed different keys and no restore could ever match a save.
    """
    steps = _ci_standard_workflow()["jobs"]["tests"]["steps"]
    key = _step_by_name(steps, "Restore cached tools_core wheel")["with"]["key"]

    patterns = _hash_files_patterns(key)
    untracked = [pattern for pattern in patterns if not _tracked(pattern)]

    assert patterns
    assert untracked == []


def test_ci_tests_job_runs_non_skippable_tools_core_contract_in_required_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workflow = _ci_standard_workflow()
    run_tests = _step_by_name(
        workflow["jobs"]["tests"]["steps"],
        "Run Tests with Coverage (Python ${{ matrix.python-version }})",
    )

    test_script = run_tests["run"]
    assert "TOOLS_CORE_REQUIRED=1" in test_script
    # The lane runs the whole tree as shards (Tools #4913); the contract file
    # must be claimed by a shard rather than named in the workflow.
    import importlib.util

    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "ci_test_shards", REPO_ROOT / "scripts" / "ci_test_shards.py"
    )
    assert spec is not None and spec.loader is not None
    shards = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = shards
    spec.loader.exec_module(shards)
    assert any(
        shard.claims("tests/rust_bindings/test_rust_bindings.py")
        for shard in shards.SHARDS
    )


def test_rust_binding_contract_can_hard_fail_when_tools_core_is_required() -> None:
    source = RUST_BINDING_CONTRACT.read_text(encoding="utf-8")

    assert "import_required_tools_core" in source


def test_tools_core_import_helper_hard_imports_when_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("tools_core")

    def fake_import_module(name: str) -> ModuleType:
        assert name == "tools_core"
        return module

    monkeypatch.setenv(tools_core_import.TOOLS_CORE_REQUIRED_ENV, "1")
    monkeypatch.setattr(
        tools_core_import.importlib, "import_module", fake_import_module
    )

    assert tools_core_import.import_required_tools_core() is module


def test_tools_core_import_helper_importorskips_when_optional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("tools_core")

    def fake_importorskip(name: str, *, reason: str) -> ModuleType:
        assert name == "tools_core"
        assert reason == tools_core_import.TOOLS_CORE_MISSING_REASON
        return module

    monkeypatch.delenv(tools_core_import.TOOLS_CORE_REQUIRED_ENV, raising=False)
    monkeypatch.setattr(tools_core_import.pytest, "importorskip", fake_importorskip)

    assert tools_core_import.import_required_tools_core() is module

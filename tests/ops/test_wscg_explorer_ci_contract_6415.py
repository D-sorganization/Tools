"""Contract tests for the WSCG Explorer CI contract validator (Tools#6415).

The validator checks, without running Node, that the repository can run the
WSCG Explorer Vitest suite: a ``*.test.ts`` file exists, the package that CI
installs pins ``vitest`` and ``typescript``, and a ``tsc --noEmit`` script is
declared. Every failure must raise ``WscgCiContractError`` even under
``python -O``, so no check may rely on ``assert``.

Refs #6415
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "check_wscg_explorer_ci_contract.py"
PACKAGE_JSON = "src/rate_of_closure/web/package.json"

pytestmark = pytest.mark.unit


def _load() -> ModuleType:
    if not SCRIPT.is_file():
        raise FileNotFoundError(f"validator missing: {SCRIPT}")
    spec = importlib.util.spec_from_file_location("check_wscg_ci_contract", SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _package(**overrides: Any) -> dict[str, Any]:
    package: dict[str, Any] = {
        "scripts": {"type-check": "tsc --noEmit", "test": "vitest run"},
        "devDependencies": {"vitest": "^3.2.4", "typescript": "^5.3.0"},
    }
    package.update(overrides)
    return package


def _repo(
    tmp_path: Path, package: dict[str, Any] | None, *, test_file: bool = True
) -> Path:
    if package is not None:
        path = tmp_path / PACKAGE_JSON
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(package), encoding="utf-8")
    tests = tmp_path / "tests" / "web" / "wscg_explorer"
    tests.mkdir(parents=True)
    if test_file:
        (tests / "a.test.ts").write_text("export {};\n", encoding="utf-8")
    return tmp_path


def test_committed_repository_satisfies_the_contract() -> None:
    module = _load()
    report = module.validate_wscg_ci_contract(REPO_ROOT)
    assert {f.name for f in dataclasses.fields(report)} == {
        "vitest_spec",
        "ts_spec",
        "test_files",
        "has_typecheck_script",
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.vitest_spec = "*"
    assert report.test_files
    assert "tests/web/wscg_explorer/wscg_ci_smoke_6415.test.ts" in report.test_files
    assert report.vitest_spec and report.ts_spec
    assert report.has_typecheck_script is True


def test_valid_tree_reports_specs_and_files(tmp_path: Path) -> None:
    report = _load().validate_wscg_ci_contract(_repo(tmp_path, _package()))
    assert report.vitest_spec == "^3.2.4"
    assert report.ts_spec == "^5.3.0"
    assert report.test_files == ("tests/web/wscg_explorer/a.test.ts",)
    assert report.has_typecheck_script is True


def test_missing_repo_root_is_rejected(tmp_path: Path) -> None:
    module = _load()
    with pytest.raises(module.WscgCiContractError, match="not a directory"):
        module.validate_wscg_ci_contract(tmp_path / "absent")


def test_missing_package_json_is_rejected(tmp_path: Path) -> None:
    module = _load()
    with pytest.raises(module.WscgCiContractError, match="package.json"):
        module.validate_wscg_ci_contract(_repo(tmp_path, None))


def test_missing_test_files_are_rejected(tmp_path: Path) -> None:
    module = _load()
    with pytest.raises(module.WscgCiContractError, match=r"\*\.test\.ts"):
        module.validate_wscg_ci_contract(_repo(tmp_path, _package(), test_file=False))


@pytest.mark.parametrize("spec", [None, "*", "latest", "", " x "])
def test_missing_or_unpinned_vitest_is_rejected(
    tmp_path: Path, spec: str | None
) -> None:
    module = _load()
    deps = (
        {"typescript": "^5.3.0"}
        if spec is None
        else {"typescript": "^5.3.0", "vitest": spec}
    )
    with pytest.raises(module.WscgCiContractError, match="vitest"):
        module.validate_wscg_ci_contract(
            _repo(tmp_path, _package(devDependencies=deps))
        )


@pytest.mark.parametrize("spec", [None, "latest"])
def test_missing_or_unpinned_typescript_is_rejected(
    tmp_path: Path, spec: str | None
) -> None:
    module = _load()
    deps = (
        {"vitest": "^3.2.4"}
        if spec is None
        else {"vitest": "^3.2.4", "typescript": spec}
    )
    with pytest.raises(module.WscgCiContractError, match="typescript"):
        module.validate_wscg_ci_contract(
            _repo(tmp_path, _package(devDependencies=deps))
        )


def test_missing_tsc_noemit_script_is_rejected(tmp_path: Path) -> None:
    module = _load()
    package = _package(scripts={"build": "tsc", "test": "vitest run"})
    with pytest.raises(module.WscgCiContractError, match="tsc --noEmit"):
        module.validate_wscg_ci_contract(_repo(tmp_path, package))


def test_validator_fails_closed_under_python_dash_o(tmp_path: Path) -> None:
    """Running optimized (asserts stripped) must still reject a bad tree."""
    _load()
    repo = _repo(
        tmp_path, _package(devDependencies={"vitest": "*", "typescript": "^5"})
    )
    proc = subprocess.run(
        [sys.executable, "-O", str(SCRIPT), "--repo-root", str(repo)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1
    assert "vitest" in proc.stderr


def test_cli_passes_on_the_committed_repository() -> None:
    _load()
    proc = subprocess.run(
        [sys.executable, "-O", str(SCRIPT), "--repo-root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "wscg_ci_smoke_6415.test.ts" in proc.stdout


def test_validator_holds_no_assert_statements() -> None:
    import ast

    _load()
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))


@pytest.mark.parametrize("raw", [None, True, 123, {}, ["^3.2.4"]])
def test_non_string_vitest_spec_is_rejected(tmp_path: Path, raw: object) -> None:
    """A non-string specifier is rejected, not coerced to text like 'None'."""
    module = _load()
    deps = {"typescript": "^5.3.0", "vitest": raw}
    with pytest.raises(module.WscgCiContractError, match="vitest.*string"):
        module.validate_wscg_ci_contract(
            _repo(tmp_path, _package(devDependencies=deps))
        )


def test_cli_runs_without_docstrings_under_python_dash_oo(tmp_path: Path) -> None:
    """``python -OO`` strips ``__doc__``; main() must still parse and report."""
    _load()
    repo = _repo(
        tmp_path, _package(devDependencies={"vitest": "*", "typescript": "^5"})
    )
    proc = subprocess.run(
        [sys.executable, "-OO", str(SCRIPT), "--repo-root", str(repo)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    assert "vitest" in proc.stderr
    assert "AttributeError" not in proc.stderr

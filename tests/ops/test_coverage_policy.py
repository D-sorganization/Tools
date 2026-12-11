"""Coverage-floor contracts for ``scripts/check_coverage_policy.py`` (Tools #6320).

The repo-wide floor lives only in ``pyproject.toml``
``[tool.coverage.report] fail_under`` (#4913). These tests pin the fail-closed
validation around it: a missing/invalid floor, a baseline below the floor, or
an out-of-range per-package ratchet must fail the gate instead of silently
disabling or lowering it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_coverage_policy.py"
PYPROJECT = REPO_ROOT / "pyproject.toml"
POLICY = REPO_ROOT / "config" / "coverage_policy.json"
BASELINE = REPO_ROOT / "config" / "coverage_baseline.json"

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _load_module() -> Any:
    scripts_dir = str(SCRIPT.parent)
    inserted = scripts_dir not in sys.path
    if inserted:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location("check_coverage_policy", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if inserted:
        sys.path.remove(scripts_dir)
    return module


def _write_coverage_xml(path: Path, *, line_rate: float) -> Path:
    path.write_text(
        f'<coverage line-rate="{line_rate}"><packages><package>'
        '<classes><class filename="src/pkg/mod.py"><lines>'
        '<line number="1" hits="1"/><line number="2" hits="0"/>'
        "</lines></class></classes></package></packages></coverage>",
        encoding="utf-8",
    )
    return path


def _run_main(
    module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    policy: dict[str, Any],
    baseline: dict[str, Any],
    line_rate: float,
    fail_under: int = 20,
) -> int:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        f"[tool.coverage.report]\nfail_under = {fail_under}\n", encoding="utf-8"
    )
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(json.dumps(policy), encoding="utf-8")
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_text(json.dumps(baseline), encoding="utf-8")
    coverage_file = _write_coverage_xml(tmp_path / "coverage.xml", line_rate=line_rate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_coverage_policy.py",
            "--coverage-file",
            str(coverage_file),
            "--policy-file",
            str(policy_file),
            "--baseline-file",
            str(baseline_file),
            "--pyproject",
            str(pyproject),
            "--output-json",
            str(tmp_path / "trend.json"),
        ],
    )
    return int(module.main())


def test_effective_floor_never_lowered_by_baseline() -> None:
    module = _load_module()
    assert module._effective_total_floor(20.0, 5.0) == 20.0
    assert module._effective_total_floor(20.0, 50.0) == 20.0


def test_missing_floor_fails_closed(tmp_path: Path) -> None:
    module = _load_module()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text("[tool.coverage.report]\nprecision = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fail_under"):
        module.coverage_floor(pyproject)


@pytest.mark.parametrize("raw", ["true", "'x'", "0", "-1", "101"])
def test_invalid_floor_fails_closed(tmp_path: Path, raw: str) -> None:
    module = _load_module()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        f"[tool.coverage.report]\nfail_under = {raw}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="fail_under"):
        module.coverage_floor(pyproject)


def test_repo_floor_is_declared_and_sane() -> None:
    module = _load_module()
    floor = module.coverage_floor(PYPROJECT)
    assert 0.0 < floor <= 100.0


def test_repo_config_floors_are_consistent() -> None:
    module = _load_module()
    floor = module.coverage_floor(PYPROJECT)
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    failures = module.validate_policy(policy, baseline, floor)
    assert failures == []
    for tracked in policy["tracked_packages"]:
        assert (REPO_ROOT / tracked).exists(), tracked


def test_baseline_below_floor_fails_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    code = _run_main(
        module,
        tmp_path,
        monkeypatch,
        policy={"max_total_drop_percent": 2.0, "tracked_packages": {}},
        baseline={"total_percent": 5.0},
        line_rate=0.99,
    )
    assert code == 1


def test_out_of_range_package_threshold_fails_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    code = _run_main(
        module,
        tmp_path,
        monkeypatch,
        policy={
            "max_total_drop_percent": 2.0,
            "tracked_packages": {"src/pkg": 150.0},
        },
        baseline={"total_percent": 20.0},
        line_rate=0.99,
    )
    assert code == 1


def test_negative_max_drop_fails_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    code = _run_main(
        module,
        tmp_path,
        monkeypatch,
        policy={"max_total_drop_percent": -1.0, "tracked_packages": {}},
        baseline={"total_percent": 20.0},
        line_rate=0.99,
    )
    assert code == 1


def test_valid_config_passes_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    code = _run_main(
        module,
        tmp_path,
        monkeypatch,
        policy={"max_total_drop_percent": 2.0, "tracked_packages": {}},
        baseline={"total_percent": 20.0},
        line_rate=0.99,
    )
    assert code == 0


def test_below_floor_coverage_fails_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_module()
    code = _run_main(
        module,
        tmp_path,
        monkeypatch,
        policy={"max_total_drop_percent": 2.0, "tracked_packages": {}},
        baseline={"total_percent": 20.0},
        line_rate=0.10,
    )
    assert code == 1

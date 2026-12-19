"""Changed-only budget scan must not fall back to a full scan on shallow clones.

In CI the checkout is shallow, so the merge base may be absent and the
three-dot diff (``base...HEAD``) fails. Falling back to scanning every file
then fails the gate on pre-existing over-budget files the PR never touched.
The two-dot diff only needs both trees, which a shallow fetch provides.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_file_size_budget.py"

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("check_file_size_budget", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fake_run_factory(script: dict[str, Any], calls: list[str]) -> Any:
    """Return a subprocess.run stand-in keyed by the diff range spec."""

    def fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        range_spec = argv[3]
        calls.append(range_spec)
        outcome = script[range_spec]
        if isinstance(outcome, subprocess.CalledProcessError):
            raise outcome
        return subprocess.CompletedProcess(argv, 0, stdout=outcome, stderr="")

    return fake_run


def _layout(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    (src / "changed.py").write_text("x = 1\n", encoding="utf-8")
    (src / "untouched.py").write_text("y = 2\n", encoding="utf-8")
    return src


def test_changed_files_falls_back_to_two_dot_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed three-dot diff (no merge base) retries with the two-dot diff."""
    module = _load_module()
    _layout(tmp_path)
    calls: list[str] = []
    script = {
        "origin/main...HEAD": subprocess.CalledProcessError(1, ["git", "diff"]),
        "origin/main..HEAD": "src/changed.py\n",
    }
    monkeypatch.setattr(module.subprocess, "run", _fake_run_factory(script, calls))
    monkeypatch.chdir(tmp_path)

    result = module.changed_files("origin/main", Path("src"))

    assert result == [Path("src/changed.py")]
    assert calls == ["origin/main...HEAD", "origin/main..HEAD"]


def test_changed_files_falls_back_to_full_scan_only_when_both_diffs_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The full scan is the last resort, preserved for non-git contexts."""
    module = _load_module()
    _layout(tmp_path)
    calls: list[str] = []
    error = subprocess.CalledProcessError(1, ["git", "diff"])
    script = {"origin/main...HEAD": error, "origin/main..HEAD": error}
    monkeypatch.setattr(module.subprocess, "run", _fake_run_factory(script, calls))
    monkeypatch.chdir(tmp_path)

    result = module.changed_files("origin/main", Path("src"))

    assert result == [Path("src/changed.py"), Path("src/untouched.py")]
    assert calls == ["origin/main...HEAD", "origin/main..HEAD"]

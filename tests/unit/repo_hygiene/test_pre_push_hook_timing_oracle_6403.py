"""The pre-push unit hook must not gate unrelated pushes on a wall-clock oracle (#6403).

``test_oracle_02_cancel_live_cli_kills_tree_within_2s`` asserts a 2.0 s budget that a
loaded Windows host measures at about 2.57 s alone (3.2-3.3 s inside the full hook run).
The budget stays at 2.0 s; the oracle is marked ``timing_sensitive`` so the local
``pytest-unit`` hook skips it, and a dedicated manual hook (plus the default CI
selection) still runs it.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
ORACLE_FILE = "tests/unit/ai/adapters/test_cli_turn_lifecycle_oracles.py"
ORACLE_NAME = "test_oracle_02_cancel_live_cli_kills_tree_within_2s"
MANUAL_HOOK_ID = "pytest-timing-oracles"


def _hooks() -> dict[str, dict[str, object]]:
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    return {h["id"]: h for repo in config["repos"] for h in repo["hooks"]}


def _marker_expression(entry: str) -> str:
    tokens = shlex.split(entry)
    tail = tokens[tokens.index("pytest") + 1 :]
    return tail[tail.index("-m") + 1]


def _selected(marker_expr: str) -> set[str]:
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest", ORACLE_FILE, "--collect-only", "-qq",
            "--color=no", "-n0", "-p", "no:cacheprovider", "-m", marker_expr,
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    return {line.split("::")[-1] for line in result.stdout.splitlines() if "::" in line}


def test_pre_push_unit_hook_does_not_select_the_timing_oracle() -> None:
    expr = _marker_expression(str(_hooks()["pytest-unit"]["entry"]))
    assert ORACLE_NAME not in _selected(expr)


def test_other_cli_lifecycle_oracles_still_gate_the_hook() -> None:
    expr = _marker_expression(str(_hooks()["pytest-unit"]["entry"]))
    assert any(name.startswith("test_oracle_") for name in _selected(expr))


def test_dedicated_manual_hook_still_runs_the_timing_oracle() -> None:
    hook = _hooks()[MANUAL_HOOK_ID]
    assert hook["stages"] == ["manual"]
    assert ORACLE_NAME in _selected(_marker_expression(str(hook["entry"])))
    # pre-commit skips a hook with no matching files unless always_run is set, so
    # the documented on-demand command must not depend on staged Python files.
    assert hook.get("always_run") is True
    assert "types" not in hook


def test_oracle_budget_is_not_widened() -> None:
    source = (ROOT / ORACLE_FILE).read_text(encoding="utf-8")
    assert "< 2.0" in source
